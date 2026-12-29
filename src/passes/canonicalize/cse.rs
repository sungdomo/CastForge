use crate::ir::{
    Attribute, BlockId, DType, Dim, Module, OpId, Operation, RegionId, TensorType, Type, ValueId,
};
use crate::passes::{Pass, PassResult};
use anyhow::Result;
use castforge_ir::hash::{FNV_OFFSET_BASIS, FNV_PRIME, fnv1a_bytes, fnv1a_u64};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type GvnEnv = HashMap<u64, SmallVec<[(OpId, ValueId); 1]>>;

/// Unified Common Subexpression Elimination, Dominator GVN, LICM & Constant Hoisting (`cse`),
/// executed in a single top-down region/block traversal.
pub struct CsePass {
    pub gvn: bool,
    pub hoist_constants: bool,
    pub licm: bool,
}

impl Default for CsePass {
    fn default() -> Self {
        Self {
            gvn: true,
            hoist_constants: false,
            licm: true,
        }
    }
}

impl Pass for CsePass {
    fn name(&self) -> &'static str {
        "cse"
    }

    fn description(&self) -> &'static str {
        "Unified CSE, cross-region Dominator GVN, LICM, and constant hoisting/deduplication"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &["hoist-loop-invariants", "hoist-constants"]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let (res, _) = self.run_for_canonicalize(module);
        Ok(res)
    }
}

impl CsePass {
    /// Runs CSE/GVN/LICM and reports whether a follow-up canonicalization iteration is needed
    /// because LICM modified ops, inner `while` CSE removed ops that may unlock hoisting, or
    /// multi-block non-RPO CSE removed ops.
    pub(crate) fn run_for_canonicalize(&mut self, module: &mut Module) -> (PassResult, bool) {
        let mut removed = 0usize;
        let mut modified = 0usize;
        let mut needs_rerun = false;
        let mut value_leader: HashMap<ValueId, ValueId> = HashMap::new();

        for fn_id in module.functions() {
            let regions: Vec<RegionId> = module.ops[fn_id].regions.clone();
            let mut env: GvnEnv = HashMap::new();
            for reg_id in regions {
                let (rem, modif, rerun) =
                    self.process_region(module, reg_id, &mut env, &mut value_leader);
                removed += rem;
                modified += modif;
                needs_rerun |= rerun;
            }
        }

        let res = PassResult {
            pass_name: self.name().to_string(),
            changed: removed > 0 || modified > 0,
            ops_removed: removed,
            ops_modified: modified,
            ops_created: 0,
        };
        (res, modified > 0 || needs_rerun)
    }

    fn process_region(
        &self,
        module: &mut Module,
        region_id: RegionId,
        outer_env: &mut GvnEnv,
        value_leader: &mut HashMap<ValueId, ValueId>,
    ) -> (usize, usize, bool) {
        let mut removed = 0usize;
        let mut modified = 0usize;
        let mut needs_rerun = false;
        let Some(reg) = module.regions.get(region_id) else {
            return (0, 0, false);
        };
        let blocks: Vec<BlockId> = reg.blocks.clone();

        let multi_block = blocks.len() > 1;
        for block_id in blocks {
            let ops = module.block_ops(block_id);
            let mut const_ops: Vec<OpId> = Vec::new();
            let mut non_const_ops: Vec<OpId> = Vec::with_capacity(ops.len());
            let mut block_removed = 0usize;
            let mut gvn = GvnBlockState {
                block_env: if self.gvn {
                    outer_env.clone()
                } else {
                    HashMap::new()
                },
                value_leader,
                rewrites: HashMap::new(),
                dead_ops: Vec::new(),
            };

            for op_id in ops {
                let (is_while, is_isolated, nested_regions) = {
                    let Some(op) = module.ops.get(op_id) else {
                        continue;
                    };
                    let regions = if op.regions.is_empty() {
                        Vec::new()
                    } else {
                        op.regions.clone()
                    };
                    (
                        op.is_op("stablehlo", "while"),
                        op.is_isolated_from_above(),
                        regions,
                    )
                };

                if self.licm && is_while && !nested_regions.is_empty() {
                    let hoisted = extract_region_invariant_ops(module, &nested_regions);
                    for hoisted_op_id in hoisted {
                        modified += 1;
                        let Some(h_op) = module.ops.get(hoisted_op_id) else {
                            continue;
                        };
                        if self.try_gvn_dedup(module, hoisted_op_id, h_op, &mut gvn) {
                            removed += 1;
                            block_removed += 1;
                            continue;
                        }
                        if self.hoist_constants && h_op.is_op("stablehlo", "constant") {
                            const_ops.push(hoisted_op_id);
                        } else {
                            non_const_ops.push(hoisted_op_id);
                        }
                    }
                }

                for &nested_reg in &nested_regions {
                    let mut child_env = if is_isolated {
                        HashMap::new()
                    } else {
                        gvn.block_env.clone()
                    };
                    let (inner_rem, modif, inner_rerun) =
                        self.process_region(module, nested_reg, &mut child_env, gvn.value_leader);
                    removed += inner_rem;
                    modified += modif;
                    needs_rerun |= inner_rerun || (is_while && inner_rem > 0);
                }

                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                if self.try_gvn_dedup(module, op_id, op, &mut gvn) {
                    removed += 1;
                    block_removed += 1;
                    continue;
                }

                if self.hoist_constants && op.is_op("stablehlo", "constant") {
                    const_ops.push(op_id);
                } else {
                    non_const_ops.push(op_id);
                }
            }

            if multi_block && block_removed > 0 {
                needs_rerun = true;
            }

            let mut new_order = Vec::with_capacity(const_ops.len() + non_const_ops.len());
            new_order.extend(const_ops);
            new_order.extend(non_const_ops);

            if !gvn.dead_ops.is_empty() || module.blocks[block_id].ops != new_order {
                if gvn.dead_ops.is_empty() && module.blocks[block_id].ops != new_order {
                    modified += 1;
                }
                if !gvn.rewrites.is_empty() {
                    module.batch_replace_uses(&gvn.rewrites);
                }
                module.set_block_ops(block_id, new_order);
                for dead_id in gvn.dead_ops {
                    module.remove_op_unlinked(dead_id);
                }
            }

            if self.gvn && !multi_block {
                *outer_env = gvn.block_env;
            }
        }

        (removed, modified, needs_rerun)
    }

    fn try_gvn_dedup(
        &self,
        module: &Module,
        op_id: OpId,
        op: &Operation,
        gvn: &mut GvnBlockState<'_>,
    ) -> bool {
        if !(self.gvn || (self.hoist_constants && op.is_op("stablehlo", "constant"))) {
            return false;
        }
        if module.is_op_pure(op_id) && op.results.len() == 1 && op.regions.is_empty() {
            let res_val = op.results[0];
            let Some(res_val_obj) = module.values.get(res_val) else {
                return false;
            };
            let res_ty = &res_val_obj.ty;
            let sig_hash = gvn_hash_op(op, res_ty, gvn.value_leader);
            if let Some(bucket) = gvn.block_env.get(&sig_hash) {
                for &(leader_op_id, leader_val) in bucket {
                    if leader_val == res_val {
                        continue;
                    }
                    if let (Some(leader_op), Some(leader_val_obj)) =
                        (module.ops.get(leader_op_id), module.values.get(leader_val))
                        && gvn_ops_equal(
                            op,
                            res_ty,
                            leader_op,
                            &leader_val_obj.ty,
                            gvn.value_leader,
                        )
                    {
                        gvn.value_leader.insert(res_val, leader_val);
                        gvn.rewrites.insert(res_val, leader_val);
                        gvn.dead_ops.push(op_id);
                        return true;
                    }
                }
            }
            gvn.value_leader.insert(res_val, res_val);
            gvn.block_env
                .entry(sig_hash)
                .or_default()
                .push((op_id, res_val));
        }
        false
    }
}

struct GvnBlockState<'a> {
    block_env: GvnEnv,
    value_leader: &'a mut HashMap<ValueId, ValueId>,
    rewrites: HashMap<ValueId, ValueId>,
    dead_ops: Vec<OpId>,
}

fn extract_region_invariant_ops(module: &mut Module, regions: &[RegionId]) -> Vec<OpId> {
    let mut inner_blocks = Vec::new();
    for &reg_id in regions {
        if let Some(reg) = module.regions.get(reg_id) {
            inner_blocks.extend(reg.blocks.iter().copied());
        }
    }

    let mut region_defined_values: HashSet<ValueId> = HashSet::new();
    for &blk_id in &inner_blocks {
        for &arg_val in &module.blocks[blk_id].arguments {
            region_defined_values.insert(arg_val);
        }
        for &inner_op_id in &module.blocks[blk_id].ops {
            if let Some(inner_op) = module.ops.get(inner_op_id) {
                for &res_val in &inner_op.results {
                    region_defined_values.insert(res_val);
                }
            }
        }
    }

    let mut hoisted_ops: Vec<(BlockId, OpId)> = Vec::new();
    for &blk_id in &inner_blocks {
        let inner_ops = module.block_ops(blk_id);
        for inner_op_id in inner_ops {
            let Some(inner_op) = module.ops.get(inner_op_id) else {
                continue;
            };
            if !module.is_op_pure(inner_op_id)
                || inner_op.is_terminator()
                || inner_op.results.is_empty()
                || !inner_op.regions.is_empty()
                || is_potentially_trapping_op(inner_op)
            {
                continue;
            };
            let is_invariant = inner_op
                .operands
                .iter()
                .all(|v| !region_defined_values.contains(v));
            if is_invariant {
                for &res_val in &inner_op.results {
                    region_defined_values.remove(&res_val);
                }
                hoisted_ops.push((blk_id, inner_op_id));
            }
        }
    }

    let mut hoisted_by_block: HashMap<BlockId, HashSet<OpId>> = HashMap::new();
    let mut out = Vec::with_capacity(hoisted_ops.len());
    for (from_blk, hoisted_op_id) in hoisted_ops {
        hoisted_by_block
            .entry(from_blk)
            .or_default()
            .insert(hoisted_op_id);
        out.push(hoisted_op_id);
    }
    for (from_blk, hoisted_set) in hoisted_by_block {
        module.retain_block_ops(from_blk, |id| !hoisted_set.contains(&id));
    }
    out
}

fn is_potentially_trapping_op(op: &Operation) -> bool {
    op.name.dialect == "stablehlo"
        && matches!(
            op.name.name.as_str(),
            "divide" | "remainder" | "log" | "sqrt" | "rsqrt"
        )
}

fn is_commutative_binary_op(op: &Operation) -> bool {
    op.name.dialect == "stablehlo"
        && op.operands.len() == 2
        && matches!(
            op.name.name.as_str(),
            "add" | "multiply" | "maximum" | "minimum" | "and" | "or" | "xor"
        )
}

#[inline]
fn is_ignored_gvn_attr(key: &str) -> bool {
    key.starts_with("castforge.") || key == "inplace_operand"
}

#[inline]
fn canonical_value(v: ValueId, value_leader: &HashMap<ValueId, ValueId>) -> ValueId {
    value_leader.get(&v).copied().unwrap_or(v)
}

#[inline]
fn mix_u64(hash: u64, word: u64) -> u64 {
    (hash ^ word).wrapping_mul(FNV_PRIME)
}

#[inline]
fn hash_bytes_fast(mut hash: u64, bytes: &[u8]) -> u64 {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        hash = mix_u64(hash, u64::from_le_bytes(*chunk));
    }
    fnv1a_bytes(hash, remainder)
}

const DENSE_LITERAL_FULL_HASH_THRESHOLD: usize = 256;
const DENSE_LITERAL_SAMPLE_LEN: usize = 64;

#[inline]
fn gvn_hash_str(hash: u64, s: &str) -> u64 {
    let hash = mix_u64(hash, s.len() as u64);
    hash_bytes_fast(hash, s.as_bytes())
}

#[inline]
fn gvn_hash_dense_literal(hash: u64, raw_literal: &str) -> u64 {
    let bytes = raw_literal.as_bytes();
    if bytes.len() <= DENSE_LITERAL_FULL_HASH_THRESHOLD {
        return gvn_hash_str(hash, raw_literal);
    }
    let mid = (bytes.len() - DENSE_LITERAL_SAMPLE_LEN) / 2;
    let mut h = mix_u64(hash, bytes.len() as u64);
    h = hash_bytes_fast(h, &bytes[..DENSE_LITERAL_SAMPLE_LEN]);
    h = hash_bytes_fast(h, &bytes[mid..mid + DENSE_LITERAL_SAMPLE_LEN]);
    hash_bytes_fast(h, &bytes[bytes.len() - DENSE_LITERAL_SAMPLE_LEN..])
}

fn gvn_hash_dtype(hash: u64, dtype: &DType) -> u64 {
    match dtype {
        DType::I1 => mix_u64(hash, 1),
        DType::I4 => mix_u64(hash, 2),
        DType::I8 => mix_u64(hash, 3),
        DType::I16 => mix_u64(hash, 4),
        DType::I32 => mix_u64(hash, 5),
        DType::I64 => mix_u64(hash, 6),
        DType::U4 => mix_u64(hash, 19),
        DType::U8 => mix_u64(hash, 7),
        DType::U16 => mix_u64(hash, 8),
        DType::U32 => mix_u64(hash, 9),
        DType::U64 => mix_u64(hash, 10),
        DType::F8E4M3FN => mix_u64(hash, 11),
        DType::F8E5M2 => mix_u64(hash, 12),
        DType::F16 => mix_u64(hash, 13),
        DType::BF16 => mix_u64(hash, 14),
        DType::F32 => mix_u64(hash, 15),
        DType::F64 => mix_u64(hash, 16),
        DType::Index => mix_u64(hash, 17),
        DType::QuantUniform {
            storage_type,
            expressed_type,
            scale,
            zero_point,
        } => {
            let mut h = mix_u64(hash, 18);
            h = gvn_hash_dtype(h, storage_type);
            h = gvn_hash_dtype(h, expressed_type);
            h = gvn_hash_str(h, scale);
            mix_u64(h, *zero_point as u64)
        }
    }
}

fn gvn_hash_tensor_type(mut hash: u64, ty: &TensorType) -> u64 {
    hash = mix_u64(hash, ty.shape.len() as u64);
    for dim in &ty.shape {
        hash = match dim {
            Dim::Static(n) => mix_u64(mix_u64(hash, 1), *n as u64),
            Dim::Dynamic => mix_u64(hash, 2),
            Dim::Symbolic(s) => gvn_hash_str(mix_u64(hash, 3), s),
        };
    }
    hash = gvn_hash_dtype(hash, &ty.dtype);
    match &ty.encoding {
        None => mix_u64(hash, 0),
        Some(enc) => gvn_hash_str(mix_u64(hash, 1), enc),
    }
}

fn gvn_hash_type(hash: u64, ty: &Type) -> u64 {
    match ty {
        Type::Tensor(t) => gvn_hash_tensor_type(mix_u64(hash, 1), t),
        Type::Scalar(d) => gvn_hash_dtype(mix_u64(hash, 2), d),
        Type::Tuple(items) => {
            let mut h = mix_u64(mix_u64(hash, 3), items.len() as u64);
            for item in items {
                h = gvn_hash_type(h, item);
            }
            h
        }
        Type::Function { inputs, results } => {
            let mut h = mix_u64(mix_u64(hash, 4), inputs.len() as u64);
            for inp in inputs {
                h = gvn_hash_type(h, inp);
            }
            h = mix_u64(h, results.len() as u64);
            for res in results {
                h = gvn_hash_type(h, res);
            }
            h
        }
        Type::Opaque(raw) => gvn_hash_str(mix_u64(hash, 5), raw),
    }
}

fn gvn_hash_attr(hash: u64, attr: &Attribute) -> u64 {
    match attr {
        Attribute::Bool(b) => mix_u64(mix_u64(hash, 1), u64::from(*b)),
        Attribute::Int(v) => mix_u64(mix_u64(hash, 2), *v as u64),
        Attribute::Float(v) => mix_u64(mix_u64(hash, 3), v.to_bits()),
        Attribute::String(s) => gvn_hash_str(mix_u64(hash, 4), s),
        Attribute::SymbolRef(s) => gvn_hash_str(mix_u64(hash, 5), s),
        Attribute::Type(ty) => gvn_hash_type(mix_u64(hash, 6), ty),
        Attribute::Array(items) => {
            let mut h = mix_u64(mix_u64(hash, 7), items.len() as u64);
            for item in items {
                h = gvn_hash_attr(h, item);
            }
            h
        }
        Attribute::DenseIntArray(vals) => {
            let mut h = mix_u64(mix_u64(hash, 8), vals.len() as u64);
            for &v in vals {
                h = mix_u64(h, v as u64);
            }
            h
        }
        Attribute::DenseF64Array(vals) => {
            let mut h = mix_u64(mix_u64(hash, 9), vals.len() as u64);
            for &v in vals {
                h = mix_u64(h, v.to_bits());
            }
            h
        }
        Attribute::DenseElements { ty, raw_literal } => {
            let h = gvn_hash_tensor_type(mix_u64(hash, 10), ty);
            gvn_hash_dense_literal(h, raw_literal)
        }
        Attribute::TensorRef { key, ty } => {
            let h = gvn_hash_str(mix_u64(hash, 11), key);
            gvn_hash_tensor_type(h, ty)
        }
        Attribute::Dictionary(map) => {
            let mut h = mix_u64(mix_u64(hash, 12), map.len() as u64);
            if map.len() <= 1 {
                for (k, v) in map {
                    h = gvn_hash_str(h, k);
                    h = gvn_hash_attr(h, v);
                }
            } else {
                let mut entries: SmallVec<[(&str, &Attribute); 8]> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                for (k, v) in entries {
                    h = gvn_hash_str(h, k);
                    h = gvn_hash_attr(h, v);
                }
            }
            h
        }
        Attribute::Opaque(s) => gvn_hash_str(mix_u64(hash, 13), s),
    }
}

fn gvn_hash_op(op: &Operation, res_ty: &Type, value_leader: &HashMap<ValueId, ValueId>) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    hash = gvn_hash_str(hash, &op.name.dialect);
    hash = gvn_hash_str(hash, &op.name.name);

    hash = fnv1a_u64(hash, op.operands.len() as u64);
    if is_commutative_binary_op(op) {
        let mut a = canonical_value(op.operands[0], value_leader).as_raw_u64();
        let mut b = canonical_value(op.operands[1], value_leader).as_raw_u64();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        hash = mix_u64(mix_u64(hash, a), b);
    } else {
        for &v in &op.operands {
            hash = mix_u64(hash, canonical_value(v, value_leader).as_raw_u64());
        }
    }

    if op.attributes.is_empty() {
        hash = mix_u64(hash, 0);
    } else if op.attributes.len() == 1 {
        let mut count = 0u64;
        for (k, v) in &op.attributes {
            if !is_ignored_gvn_attr(k) {
                count = 1;
                hash = mix_u64(hash, 1);
                hash = gvn_hash_str(hash, k);
                hash = gvn_hash_attr(hash, v);
            }
        }
        if count == 0 {
            hash = mix_u64(hash, 0);
        }
    } else {
        let mut attrs: SmallVec<[(&str, &Attribute); 8]> = op
            .attributes
            .iter()
            .filter(|(k, _)| !is_ignored_gvn_attr(k))
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        if attrs.len() > 1 {
            attrs.sort_unstable_by(|a, b| a.0.cmp(b.0));
        }
        hash = mix_u64(hash, attrs.len() as u64);
        for (k, v) in attrs {
            hash = gvn_hash_str(hash, k);
            hash = gvn_hash_attr(hash, v);
        }
    }

    gvn_hash_type(hash, res_ty)
}

fn gvn_attr_eq(a: &Attribute, b: &Attribute) -> bool {
    match (a, b) {
        (Attribute::Bool(x), Attribute::Bool(y)) => x == y,
        (Attribute::Int(x), Attribute::Int(y)) => x == y,
        (Attribute::Float(x), Attribute::Float(y)) => x.to_bits() == y.to_bits(),
        (Attribute::String(x), Attribute::String(y)) => x == y,
        (Attribute::SymbolRef(x), Attribute::SymbolRef(y)) => x == y,
        (Attribute::Type(x), Attribute::Type(y)) => x == y,
        (Attribute::Array(x), Attribute::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(xa, yb)| gvn_attr_eq(xa, yb))
        }
        (Attribute::DenseIntArray(x), Attribute::DenseIntArray(y)) => x == y,
        (Attribute::DenseF64Array(x), Attribute::DenseF64Array(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(xa, yb)| xa.to_bits() == yb.to_bits())
        }
        (
            Attribute::DenseElements {
                ty: ty_a,
                raw_literal: lit_a,
            },
            Attribute::DenseElements {
                ty: ty_b,
                raw_literal: lit_b,
            },
        ) => ty_a == ty_b && (Arc::ptr_eq(lit_a, lit_b) || lit_a.as_ref() == lit_b.as_ref()),
        (
            Attribute::TensorRef {
                key: key_a,
                ty: ty_a,
            },
            Attribute::TensorRef {
                key: key_b,
                ty: ty_b,
            },
        ) => key_a == key_b && ty_a == ty_b,
        (Attribute::Dictionary(x), Attribute::Dictionary(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, va)| y.get(k).is_some_and(|vb| gvn_attr_eq(va, vb)))
        }
        (Attribute::Opaque(x), Attribute::Opaque(y)) => x == y,
        _ => false,
    }
}

fn gvn_ops_equal(
    op_a: &Operation,
    ty_a: &Type,
    op_b: &Operation,
    ty_b: &Type,
    value_leader: &HashMap<ValueId, ValueId>,
) -> bool {
    if op_a.name != op_b.name || ty_a != ty_b || op_a.operands.len() != op_b.operands.len() {
        return false;
    }

    if is_commutative_binary_op(op_a) {
        let a0 = canonical_value(op_a.operands[0], value_leader);
        let a1 = canonical_value(op_a.operands[1], value_leader);
        let b0 = canonical_value(op_b.operands[0], value_leader);
        let b1 = canonical_value(op_b.operands[1], value_leader);
        if !((a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0)) {
            return false;
        }
    } else {
        for (&va, &vb) in op_a.operands.iter().zip(op_b.operands.iter()) {
            if canonical_value(va, value_leader) != canonical_value(vb, value_leader) {
                return false;
            }
        }
    }

    let count_a = op_a
        .attributes
        .keys()
        .filter(|k| !is_ignored_gvn_attr(k))
        .count();
    let count_b = op_b
        .attributes
        .keys()
        .filter(|k| !is_ignored_gvn_attr(k))
        .count();
    if count_a != count_b {
        return false;
    }
    for (k, va) in &op_a.attributes {
        if is_ignored_gvn_attr(k) {
            continue;
        }
        let Some(vb) = op_b.attributes.get(k) else {
            return false;
        };
        if !gvn_attr_eq(va, vb) {
            return false;
        }
    }
    true
}

/// Loop/Region-Invariant Code Motion Pass (`hoist-loop-invariants`).
#[derive(Debug, Clone, Default)]
pub struct HoistLoopInvariantsPass;

impl Pass for HoistLoopInvariantsPass {
    fn name(&self) -> &'static str {
        "hoist-loop-invariants"
    }

    fn description(&self) -> &'static str {
        "Hoists loop- and region-invariant pure operations out of nested regions (LICM)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        Ok(CsePass {
            gvn: false,
            hoist_constants: false,
            licm: true,
        }
        .run(module)?
        .with_name(self.name()))
    }
}

/// Entry-Block Constant Hoisting & Deduplication Pass (`hoist-constants`).
#[derive(Debug, Clone, Default)]
pub struct HoistConstantsPass;

impl Pass for HoistConstantsPass {
    fn name(&self) -> &'static str {
        "hoist-constants"
    }

    fn description(&self) -> &'static str {
        "Hoists stablehlo.constant operations to block entry and deduplicates identical constants"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        Ok(CsePass {
            gvn: false,
            hoist_constants: true,
            licm: false,
        }
        .run(module)?
        .with_name(self.name()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn test_cse_deduplicates_large_dense_elements_and_keeps_same_len_distinct() {
        let mut elems_a = Vec::with_capacity(64);
        for i in 0..64 {
            elems_a.push(format!("{:.3}", 1.0 + (i as f32) * 0.1));
        }
        let lit_a = format!("[{}]", elems_a.join(", "));
        assert!(lit_a.len() > 128);

        let mut elems_b = elems_a.clone();
        elems_b[63] = "9.900".to_string();
        let lit_b = format!("[{}]", elems_b.join(", "));
        assert_eq!(lit_a.len(), lit_b.len());
        assert_ne!(lit_a, lit_b);

        let mlir = format!(
            "module @large_const_cse {{\n\
               func.func @main() -> tensor<64xf32> {{\n\
                 %c1 = stablehlo.constant dense<{lit_a}> : tensor<64xf32>\n\
                 %c2 = stablehlo.constant dense<{lit_a}> : tensor<64xf32>\n\
                 %c3 = stablehlo.constant dense<{lit_b}> : tensor<64xf32>\n\
                 %s1 = stablehlo.add %c1, %c2 : tensor<64xf32>\n\
                 %s2 = stablehlo.add %s1, %c3 : tensor<64xf32>\n\
                 func.return %s2 : tensor<64xf32>\n\
               }}\n\
             }}\n"
        );

        let mut module = parse_mlir(&mlir).expect("parse large_const_cse");
        let res = CsePass::default()
            .run(&mut module)
            .expect("run CsePass on large_const_cse");

        assert!(res.changed);
        assert_eq!(res.ops_removed, 1);

        let const_count = module
            .live_ops()
            .into_iter()
            .filter(|&id| module.ops[id].is_op("stablehlo", "constant"))
            .count();
        assert_eq!(const_count, 2);
        assert!(module.verify().is_ok());
    }

    #[test]
    fn test_operation_clone_shares_dense_elements_arc() {
        let vals: Vec<String> = (0..64).map(|i| format!("{:.3}", i as f32)).collect();
        let lit = format!("[{}]", vals.join(", "));
        assert!(lit.len() > 128);

        let mlir = format!(
            "module @arc_clone {{\n\
               func.func @main() -> tensor<64xf32> {{\n\
                 %c = stablehlo.constant dense<{lit}> : tensor<64xf32>\n\
                 func.return %c : tensor<64xf32>\n\
               }}\n\
             }}\n"
        );

        let module = parse_mlir(&mlir).expect("parse arc_clone");
        let const_op_id = module
            .live_ops()
            .into_iter()
            .find(|&id| module.ops[id].is_op("stablehlo", "constant"))
            .expect("find constant op");
        let orig_op = &module.ops[const_op_id];
        let cloned_op = orig_op.clone();

        let (
            Some(Attribute::DenseElements {
                raw_literal: orig_lit,
                ..
            }),
            Some(Attribute::DenseElements {
                raw_literal: cloned_lit,
                ..
            }),
        ) = (
            orig_op.attributes.get("value"),
            cloned_op.attributes.get("value"),
        )
        else {
            panic!("expected DenseElements attribute on both operations");
        };

        assert!(Arc::ptr_eq(orig_lit, cloned_lit));
    }

    #[test]
    fn test_cse_large_dense_elements_sampled_hash_collision_never_merges() {
        let elems_a: Vec<String> = (0..128).map(|i| format!("{:06.2}", i as f32)).collect();
        let mut elems_b = elems_a.clone();
        // Mutate an element strictly between the 64-byte prefix and 64-byte middle samples.
        elems_b[20] = "999.99".to_string();

        let lit_a = format!("[{}]", elems_a.join(", "));
        let lit_b = format!("[{}]", elems_b.join(", "));
        assert!(lit_a.len() > DENSE_LITERAL_FULL_HASH_THRESHOLD);
        assert_eq!(lit_a.len(), lit_b.len());
        assert_ne!(lit_a, lit_b);

        // Verify the sampled hashes intentionally collide while full strings differ.
        let hash_a = gvn_hash_dense_literal(FNV_OFFSET_BASIS, &lit_a);
        let hash_b = gvn_hash_dense_literal(FNV_OFFSET_BASIS, &lit_b);
        assert_eq!(hash_a, hash_b, "expected sampled hashes to collide");

        let mlir = format!(
            "module @large_const_collision {{\n\
               func.func @main() -> tensor<128xf32> {{\n\
                 %c1 = stablehlo.constant dense<{lit_a}> : tensor<128xf32>\n\
                 %c2 = stablehlo.constant dense<{lit_b}> : tensor<128xf32>\n\
                 %c3 = stablehlo.constant dense<{lit_a}> : tensor<128xf32>\n\
                 %s1 = stablehlo.add %c1, %c2 : tensor<128xf32>\n\
                 %s2 = stablehlo.add %s1, %c3 : tensor<128xf32>\n\
                 func.return %s2 : tensor<128xf32>\n\
               }}\n\
             }}\n"
        );

        let mut module = parse_mlir(&mlir).expect("parse large_const_collision");
        let res = CsePass::default()
            .run(&mut module)
            .expect("run CsePass on large_const_collision");
        assert!(res.changed);
        assert_eq!(res.ops_removed, 1);

        let const_lits: Vec<String> = module
            .live_ops()
            .into_iter()
            .filter_map(|id| {
                let op = &module.ops[id];
                if !op.is_op("stablehlo", "constant") {
                    return None;
                }
                match op.attributes.get("value") {
                    Some(Attribute::DenseElements { raw_literal, .. }) => {
                        Some(raw_literal.to_string())
                    }
                    _ => None,
                }
            })
            .collect();
        assert_eq!(const_lits.len(), 2);
        assert!(const_lits.contains(&lit_a));
        assert!(const_lits.contains(&lit_b));
        assert!(module.verify().is_ok());

        // CsePass must be idempotent on its own output.
        let res2 = CsePass::default().run(&mut module).expect("re-run CsePass");
        assert!(!res2.changed);
    }

    #[test]
    fn test_extract_region_invariant_ops_batches_multiple_hoists_in_order() {
        let mlir = r#"
module @licm_batch {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %w = stablehlo.while %x : (tensor<4xf32>) -> tensor<4xf32> {
    ^bb0(%arg0: tensor<4xf32>):
      %inv1 = stablehlo.add %x, %y : tensor<4xf32>
      %inv2 = stablehlo.multiply %inv1, %y : tensor<4xf32>
      %inv3 = stablehlo.subtract %inv2, %x : tensor<4xf32>
      %body = stablehlo.add %arg0, %inv3 : tensor<4xf32>
      stablehlo.return %body : tensor<4xf32>
    }
    func.return %w : tensor<4xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse licm_batch");
        let res = CsePass::default()
            .run(&mut module)
            .expect("run CsePass LICM");
        assert!(res.changed);
        assert_eq!(res.ops_modified, 4);
        assert!(module.verify().is_ok());

        let fn_id = module.functions()[0];
        let entry_blk = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let outer_op_names: Vec<&str> = module.blocks[entry_blk]
            .ops
            .iter()
            .map(|&id| module.ops[id].name.name.as_str())
            .collect();
        assert_eq!(
            outer_op_names,
            vec!["add", "multiply", "subtract", "while", "return"]
        );

        let while_op_id = module
            .live_ops()
            .into_iter()
            .find(|&id| module.ops[id].is_op("stablehlo", "while"))
            .expect("find while op");
        let inner_blk = module.regions[module.ops[while_op_id].regions[0]].blocks[0];
        let inner_op_names: Vec<&str> = module.blocks[inner_blk]
            .ops
            .iter()
            .map(|&id| module.ops[id].name.name.as_str())
            .collect();
        assert_eq!(inner_op_names, vec!["add", "return"]);
    }
}
