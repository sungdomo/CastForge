//! Deterministic structural FNV-1a hashing over CastForge IR regions and modules.

use crate::mlir::{Module, RegionId, ValueId};
use std::collections::HashMap;

/// FNV-1a 64-bit offset basis.
pub const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
/// FNV-1a 64-bit prime multiplier.
pub const FNV_PRIME: u64 = 0x100000001b3;

/// Feeds a byte slice into an ongoing 64-bit FNV-1a hash state.
pub fn fnv1a_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Feeds a 64-bit unsigned integer (little-endian) into an ongoing 64-bit FNV-1a hash state.
pub fn fnv1a_u64(hash: u64, val: u64) -> u64 {
    fnv1a_bytes(hash, &val.to_le_bytes())
}

fn hash_region_recursive(
    module: &Module,
    region_id: RegionId,
    mut hash: u64,
    val_map: &mut HashMap<ValueId, u64>,
) -> u64 {
    let Some(region) = module.regions.get(region_id) else {
        return hash;
    };
    hash = fnv1a_u64(hash, region.blocks.len() as u64);
    for &block_id in &region.blocks {
        let Some(block) = module.blocks.get(block_id) else {
            continue;
        };
        hash = fnv1a_u64(hash, block.arguments.len() as u64);
        for &arg_val in &block.arguments {
            let next_idx = val_map.len() as u64;
            val_map.insert(arg_val, next_idx);
            if let Some(v) = module.values.get(arg_val) {
                let ty_str = v.ty.to_string();
                hash = fnv1a_bytes(hash, ty_str.as_bytes());
            }
        }
        hash = fnv1a_u64(hash, block.ops.len() as u64);
        for &op_id in &block.ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            hash = fnv1a_u64(hash, op.name.dialect.len() as u64);
            hash = fnv1a_bytes(hash, op.name.dialect.as_bytes());
            hash = fnv1a_u64(hash, op.name.name.len() as u64);
            hash = fnv1a_bytes(hash, op.name.name.as_bytes());
            hash = fnv1a_u64(hash, op.operands.len() as u64);
            for &operand in &op.operands {
                let canonical_idx = val_map.get(&operand).copied().unwrap_or(u64::MAX);
                hash = fnv1a_u64(hash, canonical_idx);
            }
            hash = fnv1a_u64(hash, op.results.len() as u64);
            for &res in &op.results {
                let next_idx = val_map.len() as u64;
                val_map.insert(res, next_idx);
                if let Some(v) = module.values.get(res) {
                    let ty_str = v.ty.to_string();
                    hash = fnv1a_u64(hash, ty_str.len() as u64);
                    hash = fnv1a_bytes(hash, ty_str.as_bytes());
                }
            }
            let mut attr_keys: Vec<&String> = op
                .attributes
                .keys()
                .filter(|k| k.as_str() != "sym_name")
                .collect();
            attr_keys.sort();
            hash = fnv1a_u64(hash, attr_keys.len() as u64);
            for k in attr_keys {
                hash = fnv1a_u64(hash, k.len() as u64);
                hash = fnv1a_bytes(hash, k.as_bytes());
                if let Some(attr) = op.attributes.get(k) {
                    let attr_str = attr.to_string();
                    hash = fnv1a_u64(hash, attr_str.len() as u64);
                    hash = fnv1a_bytes(hash, attr_str.as_bytes());
                }
            }
            for &child_reg in &op.regions {
                hash = hash_region_recursive(module, child_reg, hash, val_map);
            }
        }
    }
    hash
}

/// Computes a deterministic 64-bit FNV-1a structural hash of a [`RegionId`] within `module`,
/// normalizing SSA value numbering and ignoring cosmetic symbol names (`sym_name`) and source
/// locations so structurally identical subgraphs or decoder layers produce identical hashes.
pub fn compute_region_structural_hash(module: &Module, region_id: RegionId) -> u64 {
    let mut val_map = HashMap::new();
    hash_region_recursive(module, region_id, FNV_OFFSET_BASIS, &mut val_map)
}

/// Computes a deterministic 64-bit FNV-1a structural hash of an entire [`Module`].
pub fn compute_module_structural_hash(module: &Module) -> u64 {
    compute_region_structural_hash(module, module.root_region)
}

/// Computes `(sym_name, structural_hash)` for every `func.func` operation in `module`.
///
/// Outlined decoder layers with identical operator topology, shapes, and attributes (e.g.
/// `@layer_0`, `@layer_1`, ..., `@layer_31`) produce the exact same 64-bit `structural_hash`.
pub fn compute_function_structural_hashes(module: &Module) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let root_block = module.body_block();
    let Some(block) = module.blocks.get(root_block) else {
        return out;
    };
    for &op_id in &block.ops {
        let Some(op) = module.ops.get(op_id) else {
            continue;
        };
        if op.is_op("func", "func")
            && let Some(&body_region) = op.regions.first()
        {
            let sym_name = op
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                .unwrap_or("unnamed")
                .to_string();
            let h = compute_region_structural_hash(module, body_region);
            out.push((sym_name, h));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_mlir;

    #[test]
    fn test_structural_hash_ignores_sym_name_and_locations() {
        let a = concat!(
            "module @m1 {\n",
            "  func.func @layer_0(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.tanh %x : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let b = concat!(
            "module @m2 {\n",
            "  func.func @layer_1(%input: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %res = stablehlo.tanh %input : tensor<4xf32>\n",
            "    func.return %res : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut ma = parse_mlir(a).expect("parse a");
        let mb = parse_mlir(b).expect("parse b");
        assert_eq!(
            compute_module_structural_hash(&ma),
            compute_module_structural_hash(&mb)
        );
        let ha = compute_function_structural_hashes(&ma);
        let hb = compute_function_structural_hashes(&mb);
        assert_eq!(ha[0].0, "layer_0");
        assert_eq!(hb[0].0, "layer_1");
        assert_eq!(ha[0].1, hb[0].1);

        // strip_debug_info should clear any non-Unknown locations cleanly.
        assert_eq!(ma.strip_debug_info(), 0);
    }
}
