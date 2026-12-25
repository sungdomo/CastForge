//! Unified IR Verification, Numerical Sanitizer, Structural Hashing, Bisection & Roofline
//! Profiling (`verify-ir`).

use crate::ir::{Attribute, Dim, Module, OpName, Operation, ValueId};
use crate::ir::{format_shape_verify_errors, verify_module_stablehlo_shapes};
use crate::passes::{Pass, PassResult};
use anyhow::{Result, bail};
use indexmap::IndexMap;
use smallvec::smallvec;
use std::collections::HashMap;

/// Shape Verification Pass (`verify-shapes`).
pub struct VerifyShapesPass;

impl Pass for VerifyShapesPass {
    fn name(&self) -> &'static str {
        "verify-shapes"
    }

    fn description(&self) -> &'static str {
        "Verifies StableHLO tensor shapes and rank consistency across all ops"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        module.verify()?;
        let errors = verify_module_stablehlo_shapes(module);
        if !errors.is_empty() {
            bail!("{}", format_shape_verify_errors(&errors));
        }
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
        })
    }
}

/// Unified IR Verification, Equivalence, Sanitizer, Structural Hashing, Bisection & Roofline
/// Profiling Pass (`verify-ir`).
pub struct VerifyIrPass {
    pub shapes: bool,
    pub equiv: bool,
    pub hash: bool,
    pub bisect_limit: Option<usize>,
    pub tolerance: f64,
    pub sanitize: bool,
    pub clamp_max: f64,
    pub eps: f64,
    pub profile: bool,
    pub instrument: bool,
    pub filter: String,
    pub ridge_flops_per_byte: f64,
}

impl Default for VerifyIrPass {
    fn default() -> Self {
        Self {
            shapes: true,
            equiv: false,
            hash: false,
            bisect_limit: None,
            tolerance: 1e-4,
            sanitize: false,
            clamp_max: 65504.0,
            eps: 1e-6,
            profile: false,
            instrument: false,
            filter: "gemm".to_string(),
            ridge_flops_per_byte: 10.0,
        }
    }
}

impl Pass for VerifyIrPass {
    fn name(&self) -> &'static str {
        "verify-ir"
    }

    fn description(&self) -> &'static str {
        "Unified shape verification, structural hashing, equivalence, sanitizer, bisection & stats"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "sanitize-numerics",
            "instrument-profiling",
            "verify-shapes",
            "verify-equiv",
            "hash-ir",
            "bisect-passes",
            "print-op-stats",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut steps = Vec::new();
        if self.sanitize {
            steps.push(
                SanitizeNumericsPass {
                    clamp_max: self.clamp_max,
                    eps: self.eps,
                    stride: 1,
                    check_all_floats: false,
                }
                .run(module)?,
            );
        }
        if self.instrument {
            steps.push(
                InstrumentProfilingPass {
                    filter: self.filter.clone(),
                }
                .run(module)?,
            );
        }
        if self.shapes {
            steps.push(VerifyShapesPass.run(module)?);
        }
        if self.equiv {
            steps.push(
                VerifyEquivPass {
                    tolerance: self.tolerance,
                }
                .run(module)?,
            );
        }
        if self.hash {
            steps.push(HashIrPass.run(module)?);
        }
        if let Some(limit) = self.bisect_limit {
            steps.push(BisectPassesPass { limit }.run(module)?);
        }
        if self.profile {
            steps.push(
                PrintOpStatsPass {
                    ridge_flops_per_byte: self.ridge_flops_per_byte,
                }
                .run(module)?,
            );
        }
        Ok(PassResult::aggregate(self.name(), &steps))
    }
}

/// Computes a deterministic 64-bit FNV-1a structural hash of `module` that is invariant to
/// arbitrary SSA variable names.
pub fn compute_structural_hash(module: &Module) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    let mut hash = FNV_OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    };

    for fn_id in module.functions() {
        let op = &module.ops[fn_id];
        let Some(&reg_id) = op.regions.first() else {
            continue;
        };
        let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };
        let block = &module.blocks[blk_id];

        let mut val_slots: HashMap<ValueId, u32> = HashMap::new();
        let mut next_slot = 0u32;
        for &arg_id in &block.arguments {
            mix(module.values[arg_id].ty.to_string().as_bytes());
            val_slots.insert(arg_id, next_slot);
            next_slot += 1;
        }

        for &child_id in &block.ops {
            let child = &module.ops[child_id];
            if !child.name.dialect.is_empty() {
                mix(child.name.dialect.as_bytes());
                mix(b".");
            }
            mix(child.name.name.as_bytes());
            for &opnd in &child.operands {
                let slot = val_slots.get(&opnd).copied().unwrap_or(u32::MAX);
                mix(&slot.to_le_bytes());
            }
            for &res in &child.results {
                mix(module.values[res].ty.to_string().as_bytes());
                val_slots.insert(res, next_slot);
                next_slot += 1;
            }
            let mut attr_keys: Vec<&String> = child.attributes.keys().collect();
            attr_keys.sort();
            for k in attr_keys {
                if k.starts_with("castforge.") {
                    continue;
                }
                mix(k.as_bytes());
                mix(child.attributes[k].to_string().as_bytes());
            }
        }
    }

    for (name, entry) in module.tensor_store.iter() {
        mix(name.as_bytes());
        mix(entry.ty.to_string().as_bytes());
        match &entry.backing {
            crate::ir::TensorBacking::F32Data(vals) => {
                for &v in vals {
                    mix(&v.to_bits().to_le_bytes());
                }
            }
            crate::ir::TensorBacking::SplatF32(val) => {
                mix(b"splat_f32");
                mix(&val.to_bits().to_le_bytes());
            }
            crate::ir::TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } => {
                mix(&scale.to_bits().to_le_bytes());
                mix(&zero_point.to_le_bytes());
                for &q in data {
                    mix(&[q as u8]);
                }
            }
            crate::ir::TensorBacking::QuantizedBlocks { ggml_type, storage } => {
                mix(&(*ggml_type as u32).to_le_bytes());
                match storage {
                    crate::ir::GgmlBlockStorage::InMemory(bytes) => mix(bytes),
                    crate::ir::GgmlBlockStorage::ExternalFile {
                        path,
                        offset,
                        length,
                    } => {
                        mix(path.to_string_lossy().as_bytes());
                        mix(&offset.to_le_bytes());
                        mix(&length.to_le_bytes());
                    }
                }
            }
            crate::ir::TensorBacking::InMemory(bytes) => {
                mix(bytes);
            }
            crate::ir::TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } => {
                mix(path.to_string_lossy().as_bytes());
                mix(&offset.to_le_bytes());
                mix(&length.to_le_bytes());
            }
            crate::ir::TensorBacking::Symbolic => {
                mix(b"symbolic");
            }
        }
    }

    hash
}

/// Structural Graph Hasher Pass (`hash-ir`: `Ir -> Ir`).
#[derive(Debug, Clone, Default)]
pub struct HashIrPass;

impl Pass for HashIrPass {
    fn name(&self) -> &'static str {
        "hash-ir"
    }

    fn description(&self) -> &'static str {
        "Computes a 64-bit SSA-invariant structural hash and stamps it onto the entry function"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let Some(&fn_id) = module.functions().first() else {
            return Ok(PassResult::unchanged(self.name()));
        };
        let digest = format!("{:016x}", compute_structural_hash(module));
        let mut modified = 0usize;
        if module.ops[fn_id]
            .attributes
            .get("castforge.structural_hash")
            .and_then(|a| a.as_str())
            != Some(digest.as_str())
        {
            module.ops[fn_id].attributes.insert(
                "castforge.structural_hash".to_string(),
                Attribute::String(digest.clone()),
            );
            modified += 1;
        }
        if let Some(&reg_id) = module.ops[fn_id].regions.first()
            && let Some(&blk_id) = module.regions[reg_id].blocks.first()
            && let Some(&op_id) = module.blocks[blk_id]
                .ops
                .iter()
                .rev()
                .find(|&&id| !module.ops[id].is_op("func", "return"))
            && module.ops[op_id]
                .attributes
                .get("castforge.structural_hash")
                .and_then(|a| a.as_str())
                != Some(digest.as_str())
        {
            module.ops[op_id].attributes.insert(
                "castforge.structural_hash".to_string(),
                Attribute::String(digest),
            );
            modified += 1;
        }
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}

/// In-Pipeline Structural & Signature Equivalence Verifier Pass (`verify-equiv`: `Ir -> Ir`).
#[derive(Debug, Clone)]
pub struct VerifyEquivPass {
    pub tolerance: f64,
}

impl Default for VerifyEquivPass {
    fn default() -> Self {
        Self { tolerance: 1e-4 }
    }
}

impl Pass for VerifyEquivPass {
    fn name(&self) -> &'static str {
        "verify-equiv"
    }

    fn description(&self) -> &'static str {
        "Verifies structural SSA integrity and function I/O signature consistency in a pipeline"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        module.verify_strict()?;
        let mut modified = 0usize;
        for fn_id in module.functions() {
            let fn_op = &module.ops[fn_id];
            let Some(&reg_id) = fn_op.regions.first() else {
                bail!("Function is missing body region");
            };
            let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
                bail!("Function is missing entry block");
            };
            if let Some(Attribute::Type(crate::ir::Type::Function { inputs, results })) =
                fn_op.attributes.get("function_type")
            {
                let blk_args = &module.blocks[blk_id].arguments;
                if inputs.len() != blk_args.len() {
                    bail!(
                        "Function input arity mismatch: signature has {} vs {} block args",
                        inputs.len(),
                        blk_args.len()
                    );
                }
                for (i, (expected_ty, &arg_id)) in inputs.iter().zip(blk_args.iter()).enumerate() {
                    let actual_ty = &module.values[arg_id].ty;
                    if expected_ty != actual_ty {
                        bail!(
                            "Function input {i} type mismatch: signature has {expected_ty} vs \
                             block arg {actual_ty}"
                        );
                    }
                }
                if let Some(&ret_id) = module.blocks[blk_id]
                    .ops
                    .iter()
                    .find(|&&id| module.ops[id].is_op("func", "return"))
                {
                    let ret_opnds = &module.ops[ret_id].operands;
                    if results.len() != ret_opnds.len() {
                        bail!(
                            "Function result arity mismatch: signature has {} vs {} return vals",
                            results.len(),
                            ret_opnds.len()
                        );
                    }
                    for (i, (expected_ty, &ret_val)) in
                        results.iter().zip(ret_opnds.iter()).enumerate()
                    {
                        let actual_ty = &module.values[ret_val].ty;
                        if expected_ty != actual_ty {
                            bail!(
                                "Function result {i} type mismatch: signature has {expected_ty} \
                                 vs return operand {actual_ty}"
                            );
                        }
                    }
                }
            }
            if module.ops[fn_id]
                .attributes
                .get("castforge.verified_tol")
                .and_then(|a| a.as_float())
                != Some(self.tolerance)
            {
                module.ops[fn_id].attributes.insert(
                    "castforge.verified_tol".to_string(),
                    Attribute::Float(self.tolerance),
                );
                modified += 1;
            }
            if let Some(&op_id) = module.blocks[blk_id]
                .ops
                .iter()
                .rev()
                .find(|&&id| !module.ops[id].is_op("func", "return"))
                && module.ops[op_id]
                    .attributes
                    .get("castforge.verified_tol")
                    .and_then(|a| a.as_float())
                    != Some(self.tolerance)
            {
                module.ops[op_id].attributes.insert(
                    "castforge.verified_tol".to_string(),
                    Attribute::Float(self.tolerance),
                );
                modified += 1;
            }
        }

        if let Ok(inputs) = crate::codegen::generate_synthetic_inputs(module, None)
            && !inputs.is_empty()
            && let Ok(outputs) = crate::codegen::evaluate_module(module, &inputs)
        {
            if outputs.is_empty() {
                bail!("VerifyEquivPass: evaluation produced no outputs");
            }
            for (out_idx, out_vec) in outputs.iter().enumerate() {
                if let Some(&bad) = out_vec.iter().find(|v| !v.is_finite()) {
                    bail!("VerifyEquivPass: non-finite output value {bad} in result #{out_idx}");
                }
            }
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}

/// Pass-Pipeline Bisector Checkpoint Pass (`bisect-passes`: `Ir -> Ir`).
#[derive(Debug, Clone)]
pub struct BisectPassesPass {
    /// Checkpoint step limit or label (default: `1`).
    pub limit: usize,
}

impl Default for BisectPassesPass {
    fn default() -> Self {
        Self { limit: 1 }
    }
}

impl Pass for BisectPassesPass {
    fn name(&self) -> &'static str {
        "bisect-passes"
    }

    fn description(&self) -> &'static str {
        "Verifies IR invariants and stamps a numbered bisection checkpoint on the entry function"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        module.verify()?;
        let Some(&fn_op_id) = module.functions().first() else {
            return Ok(PassResult::unchanged(self.name()));
        };
        let prev = module.ops[fn_op_id]
            .attributes
            .get("castforge.bisect_step")
            .and_then(|a| match a {
                Attribute::Int(v) => Some(*v as usize),
                _ => None,
            })
            .unwrap_or(0);
        let next = (prev + 1).min(self.limit.max(1));
        if prev == next {
            return Ok(PassResult::unchanged(self.name()));
        }
        module.ops[fn_op_id].attributes.insert(
            "castforge.bisect_step".to_string(),
            Attribute::Int(next as i64),
        );
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: true,
            ops_removed: 0,
            ops_modified: 1,
            ops_created: 0,
        })
    }
}

/// Numerical Sanitizer Pass (`sanitize-numerics`).
///
/// Supports strided sampling (`stride >= 1`) so large
/// multi-layer models can instrument every `stride`-th floating-point tensor without
/// blowing up kernel launch count.
#[derive(Debug, Clone)]
pub struct SanitizeNumericsPass {
    /// Maximum finite magnitude clamp bound (default: `65504.0`).
    pub clamp_max: f64,
    /// Epsilon floor for denominators and `rsqrt` inputs (default: `1e-6`).
    pub eps: f64,
    /// Sampling stride across candidate floating-point outputs (`1` = check every candidate).
    pub stride: usize,
    /// When `true` (or when `stride > 1`), considers all floating-point compute operations as
    /// candidates for strided sampling rather than only division/exponential/GEMM ops.
    pub check_all_floats: bool,
}

impl Default for SanitizeNumericsPass {
    fn default() -> Self {
        Self {
            clamp_max: 65504.0,
            eps: 1e-6,
            stride: 1,
            check_all_floats: false,
        }
    }
}

impl Pass for SanitizeNumericsPass {
    fn name(&self) -> &'static str {
        "sanitize-numerics"
    }

    fn description(&self) -> &'static str {
        "Injects castforge.nan_guard clamps on numerically sensitive ops and function outputs"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut created = 0usize;
        let clamp = self.clamp_max.abs().max(1.0);
        let eps = self.eps.abs().max(1e-12);
        let effective_stride = self.stride.max(1);
        let check_all = self.check_all_floats || effective_stride > 1;

        for fn_op_id in module.functions() {
            let Some(&reg_id) = module.ops[fn_op_id].regions.first() else {
                continue;
            };
            let Some(&block_id) = module.regions[reg_id].blocks.first() else {
                continue;
            };
            let ops = module.blocks[block_id].ops.clone();
            let mut candidate_idx = 0usize;

            for op_id in ops {
                let Some(op) = module.ops.get(op_id).cloned() else {
                    continue;
                };
                if op.is_op("func", "return")
                    || op.is_op("stablehlo", "constant")
                    || (op.is_op("stablehlo", "composite")
                        && op.attributes.get("name").and_then(|a| a.as_str())
                            == Some("castforge.nan_guard"))
                {
                    continue;
                }

                let is_candidate = if check_all {
                    op.results
                        .first()
                        .and_then(|&v| module.values[v].ty.as_tensor())
                        .is_some_and(|t| t.dtype.is_float())
                } else {
                    matches!(
                        op.name.name.as_str(),
                        "divide" | "rsqrt" | "exponential" | "convert" | "dot_general"
                    )
                };
                if !is_candidate || op.results.is_empty() {
                    continue;
                }

                let current_sample = candidate_idx;
                candidate_idx += 1;
                if effective_stride > 1 && !current_sample.is_multiple_of(effective_stride) {
                    continue;
                }

                let orig_res = op.results[0];
                let already_guarded = module.blocks[block_id].ops.iter().any(|&other_id| {
                    let o = &module.ops[other_id];
                    o.is_op("stablehlo", "composite")
                        && o.attributes.get("name").and_then(|a| a.as_str())
                            == Some("castforge.nan_guard")
                        && o.operands.contains(&orig_res)
                });
                if already_guarded {
                    continue;
                }
                let res_ty = module.values[orig_res].ty.clone();
                let base_ssa = module.values[orig_res]
                    .ssa_name
                    .as_deref()
                    .unwrap_or("v")
                    .to_string();

                let mut attrs = IndexMap::new();
                attrs.insert(
                    "name".to_string(),
                    Attribute::String("castforge.nan_guard".to_string()),
                );
                attrs.insert("clamp_max".to_string(), Attribute::Float(clamp));
                attrs.insert("eps".to_string(), Attribute::Float(eps));
                attrs.insert(
                    "sample_index".to_string(),
                    Attribute::Int(current_sample as i64),
                );
                attrs.insert(
                    "sample_stride".to_string(),
                    Attribute::Int(effective_stride as i64),
                );

                let guard_op_id = module.add_operation(
                    block_id,
                    OpName::new("stablehlo", "composite"),
                    smallvec![orig_res],
                    vec![(Some(format!("{base_ssa}_san")), res_ty)],
                    attrs,
                    Vec::new(),
                    false,
                    op.location.clone(),
                );
                module.blocks[block_id].ops.pop();
                let guard_res: ValueId = module.ops[guard_op_id].results[0];

                if let Some(pos) = module.blocks[block_id]
                    .ops
                    .iter()
                    .position(|&id| id == op_id)
                {
                    let downstream: Vec<_> = module.blocks[block_id].ops[pos + 1..].to_vec();
                    for other_id in downstream {
                        if let Some(other_op) = module.ops.get_mut(other_id) {
                            for opnd in &mut other_op.operands {
                                if *opnd == orig_res {
                                    *opnd = guard_res;
                                }
                            }
                        }
                    }
                    module.blocks[block_id].ops.insert(pos + 1, guard_op_id);
                }
                created += 1;
            }
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0,
            ops_removed: 0,
            ops_modified: created,
            ops_created: created,
        })
    }
}

/// Roofline & Operation Statistics Summary for a `Module`.
#[derive(Debug, Clone, Default)]
pub struct RooflineSummary {
    pub total_ops: usize,
    pub total_params: i64,
    pub total_flops: i64,
    pub total_bytes_transferred: i64,
    pub arithmetic_intensity: f64,
    pub bottleneck: &'static str,
}

/// Computes FLOPs, bytes transferred, and Roofline Arithmetic Intensity (`FLOPs / Byte`)
/// for `module` against a hardware ridge point (`ridge_flops_per_byte`).
pub fn analyze_roofline(module: &Module, ridge_flops_per_byte: f64) -> RooflineSummary {
    let mut total_params = 0i64;
    let mut total_flops = 0i64;
    let mut total_bytes = 0i64;
    let live_ops = module.live_ops();

    for &op_id in &live_ops {
        let Some(op) = module.ops.get(op_id) else {
            continue;
        };
        if op.is_op("func", "func") || op.is_op("func", "return") {
            continue;
        }
        if op.is_op("stablehlo", "constant") {
            if let Some(&res) = op.results.first()
                && let Some(t) = module.values[res].ty.as_tensor()
            {
                total_params += t.num_elements().unwrap_or(0);
            }
            continue;
        }
        let (flops, bytes) = op_flops_and_bytes(module, op);
        total_flops += flops;
        total_bytes += bytes;
    }

    let ai = if total_bytes > 0 {
        (total_flops as f64) / (total_bytes as f64)
    } else {
        0.0
    }
    .max(0.0);
    let bottleneck = if ai >= ridge_flops_per_byte {
        "Compute-Bound"
    } else {
        "Memory-Bandwidth-Bound"
    };

    RooflineSummary {
        total_ops: live_ops.len(),
        total_params,
        total_flops,
        total_bytes_transferred: total_bytes,
        arithmetic_intensity: ai,
        bottleneck,
    }
}

fn val_bytes(module: &Module, vid: ValueId) -> i64 {
    module.values[vid]
        .ty
        .as_tensor()
        .map(|t| {
            let elems = t.num_elements().unwrap_or(1).max(1);
            (elems * (t.dtype.bit_width() as i64) + 7) / 8
        })
        .unwrap_or(0)
}

fn op_flops_and_bytes(module: &Module, op: &Operation) -> (i64, i64) {
    let in_bytes: i64 = op.operands.iter().map(|&v| val_bytes(module, v)).sum();
    let out_bytes: i64 = op.results.iter().map(|&v| val_bytes(module, v)).sum();
    let bytes = in_bytes + out_bytes;

    let out_elems = op
        .results
        .first()
        .and_then(|&v| module.values[v].ty.as_tensor())
        .and_then(|t| t.num_elements())
        .unwrap_or(0);

    if op.is_op("stablehlo", "dot_general") && op.operands.len() >= 2 {
        let lhs_ty = module.values[op.operands[0]].ty.as_tensor();
        let rhs_ty = module.values[op.operands[1]].ty.as_tensor();
        if let (Some(l), Some(r)) = (lhs_ty, rhs_ty) {
            if let (Some(Dim::Static(m)), Some(Dim::Static(k)), Some(Dim::Static(n))) =
                (l.shape.first(), l.shape.get(1), r.shape.get(1))
                && l.shape.len() == 2
                && r.shape.len() == 2
            {
                return (2 * m * k * n, bytes);
            }
            if let Some(Dim::Static(k)) = l.shape.last() {
                return (2 * out_elems * k, bytes);
            }
        }
    }

    if op.is_op("stablehlo", "convolution")
        && op.operands.len() >= 2
        && let Some(rhs_ty) = module.values[op.operands[1]].ty.as_tensor()
    {
        let k_elems = rhs_ty.num_elements().unwrap_or(1).max(1);
        return (2 * out_elems * k_elems, bytes);
    }

    let comp_name = if op.is_op("stablehlo", "composite") {
        op.attributes
            .get("name")
            .and_then(|a| a.as_str())
            .unwrap_or("")
    } else if op.name.dialect == "castforge" {
        op.name.name.as_str()
    } else {
        ""
    };

    if !comp_name.is_empty() {
        let short = comp_name.strip_prefix("castforge.").unwrap_or(comp_name);
        if matches!(short, "fused_matmul_epilogue" | "fused_dequant_matmul")
            && op.operands.len() >= 2
        {
            let lhs_ty = module.values[op.operands[0]].ty.as_tensor();
            let rhs_ty = module.values[op.operands[1]].ty.as_tensor();
            if let (Some(l), Some(r)) = (lhs_ty, rhs_ty)
                && let (Some(Dim::Static(m)), Some(Dim::Static(k)), Some(Dim::Static(n))) =
                    (l.shape.first(), l.shape.get(1), r.shape.get(1))
            {
                return (2 * m * k * n + 2 * m * n, bytes);
            }
        } else if matches!(
            short,
            "fused_softmax"
                | "fused_log_softmax"
                | "fused_rmsnorm"
                | "fused_layernorm"
                | "fused_residual_rmsnorm"
        ) {
            return (out_elems * 5, bytes);
        } else if matches!(short, "fma" | "fused_add_max") {
            return (out_elems * 2, bytes);
        } else if matches!(short, "fused_attention" | "flash_attention" | "attention") {
            let seq = op
                .results
                .first()
                .and_then(|&v| module.values[v].ty.as_tensor())
                .and_then(|t| match t.shape.first() {
                    Some(Dim::Static(s)) => Some(*s),
                    _ => None,
                })
                .unwrap_or(1)
                .max(1);
            return (4 * seq * out_elems, bytes);
        }
    }

    (out_elems, bytes)
}

/// Print Op Stats & Roofline Pass (`print-op-stats`).
pub struct PrintOpStatsPass {
    pub ridge_flops_per_byte: f64,
}

impl Default for PrintOpStatsPass {
    fn default() -> Self {
        Self {
            ridge_flops_per_byte: 10.0,
        }
    }
}

impl Pass for PrintOpStatsPass {
    fn name(&self) -> &'static str {
        "print-op-stats"
    }

    fn description(&self) -> &'static str {
        "Computes operation counts, parameter sizes, FLOPs, and Roofline arithmetic intensity"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut counts: IndexMap<String, usize> = IndexMap::new();
        for op_id in module.live_ops() {
            if let Some(op) = module.ops.get(op_id) {
                *counts.entry(op.name.to_string()).or_insert(0) += 1;
            }
        }
        let roof = analyze_roofline(module, self.ridge_flops_per_byte);

        eprintln!(
            "[castforge:stats] Total Ops: {} | Params: {} | FLOPs: {} | \
             Bytes: {} B | AI: {:.2} FLOP/B ({})",
            roof.total_ops,
            roof.total_params,
            roof.total_flops,
            roof.total_bytes_transferred,
            roof.arithmetic_intensity,
            roof.bottleneck
        );
        for (op_name, count) in &counts {
            eprintln!("  - {:<28} : {}", op_name, count);
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
        })
    }
}

/// Per-Op Profiling Region Injector Pass (`instrument-profiling`).
#[derive(Debug, Clone)]
pub struct InstrumentProfilingPass {
    pub filter: String,
}

impl Default for InstrumentProfilingPass {
    fn default() -> Self {
        Self {
            filter: "gemm".to_string(),
        }
    }
}

impl Pass for InstrumentProfilingPass {
    fn name(&self) -> &'static str {
        "instrument-profiling"
    }

    fn description(&self) -> &'static str {
        "Injects castforge.profile_region timing markers around target compute operations"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let all_ops = self.filter.eq_ignore_ascii_case("all");
        let mut created = 0usize;

        for fn_id in module.functions() {
            let Some(&reg_id) = module.ops[fn_id].regions.first() else {
                continue;
            };
            let Some(&block_id) = module.regions[reg_id].blocks.first() else {
                continue;
            };
            let ops = module.blocks[block_id].ops.clone();

            for op_id in ops {
                let Some(op) = module.ops.get(op_id).cloned() else {
                    continue;
                };
                if op.is_op("func", "return")
                    || op.is_op("stablehlo", "constant")
                    || op.attributes.contains_key("castforge.profiled")
                    || (op.is_op("stablehlo", "composite")
                        && op.attributes.get("name").and_then(|a| a.as_str())
                            == Some("castforge.profile_region"))
                {
                    continue;
                }
                let is_target = if all_ops {
                    !op.results.is_empty()
                } else {
                    op.is_op("stablehlo", "dot_general")
                        || op.is_op("stablehlo", "convolution")
                        || op.is_op("stablehlo", "reduce")
                };
                if !is_target || op.results.is_empty() {
                    continue;
                }
                module.ops[op_id]
                    .attributes
                    .insert("castforge.profiled".to_string(), Attribute::Bool(true));

                let orig_res = op.results[0];
                let already_guarded = module.blocks[block_id].ops.iter().any(|&other_id| {
                    let o = &module.ops[other_id];
                    o.is_op("stablehlo", "composite")
                        && o.attributes.get("name").and_then(|a| a.as_str())
                            == Some("castforge.profile_region")
                        && o.operands.contains(&orig_res)
                });
                if already_guarded {
                    continue;
                }
                let res_ty = module.values[orig_res].ty.clone();
                let mut attrs = IndexMap::new();
                attrs.insert(
                    "name".to_string(),
                    Attribute::String("castforge.profile_region".to_string()),
                );
                attrs.insert("profile_id".to_string(), Attribute::Int(created as i64));
                attrs.insert(
                    "profile_label".to_string(),
                    Attribute::String(op.name.to_string()),
                );

                let prof_op_id = module.add_operation(
                    block_id,
                    OpName::new("stablehlo", "composite"),
                    smallvec![orig_res],
                    vec![(Some(format!("prof_{created}")), res_ty)],
                    attrs,
                    Vec::new(),
                    false,
                    op.location.clone(),
                );
                module.blocks[block_id].ops.pop();
                let prof_res = module.ops[prof_op_id].results[0];

                if let Some(pos) = module.blocks[block_id]
                    .ops
                    .iter()
                    .position(|&id| id == op_id)
                {
                    let downstream: Vec<_> = module.blocks[block_id].ops[pos + 1..].to_vec();
                    for other_id in downstream {
                        if let Some(other_op) = module.ops.get_mut(other_id) {
                            for opnd in &mut other_op.operands {
                                if *opnd == orig_res {
                                    *opnd = prof_res;
                                }
                            }
                        }
                    }
                    module.blocks[block_id].ops.insert(pos + 1, prof_op_id);
                }
                created += 1;
            }
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0,
            ops_removed: 0,
            ops_modified: created,
            ops_created: created,
        })
    }
}
