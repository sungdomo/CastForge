//! Deterministic structural FNV-1a hashing over CastForge IR regions and modules.

use crate::mlir::{Attribute, DType, Dim, Module, RegionId, TensorType, Type, ValueId};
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

#[inline]
fn fnv1a_u8(hash: u64, byte: u8) -> u64 {
    (hash ^ (byte as u64)).wrapping_mul(FNV_PRIME)
}

#[inline]
fn fnv1a_i64(hash: u64, val: i64) -> u64 {
    fnv1a_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv1a_str(hash: u64, s: &str) -> u64 {
    let hash = fnv1a_u64(hash, s.len() as u64);
    fnv1a_bytes(hash, s.as_bytes())
}

#[inline]
fn fnv1a_f64(hash: u64, val: f64) -> u64 {
    // Canonicalize -0.0 to +0.0 and all NaN payloads to a single IEEE 754 quiet NaN bit pattern
    // so structural hashes are deterministic across platforms.
    let canonical_bits = if val == 0.0 {
        0.0_f64.to_bits()
    } else if val.is_nan() {
        0x7ff8_0000_0000_0000_u64
    } else {
        val.to_bits()
    };
    fnv1a_u64(hash, canonical_bits)
}

fn hash_dtype(hash: u64, dtype: &DType) -> u64 {
    match dtype {
        DType::I1 => fnv1a_u8(hash, 0),
        DType::I4 => fnv1a_u8(hash, 1),
        DType::I8 => fnv1a_u8(hash, 2),
        DType::I16 => fnv1a_u8(hash, 3),
        DType::I32 => fnv1a_u8(hash, 4),
        DType::I64 => fnv1a_u8(hash, 5),
        DType::U4 => fnv1a_u8(hash, 6),
        DType::U8 => fnv1a_u8(hash, 7),
        DType::U16 => fnv1a_u8(hash, 8),
        DType::U32 => fnv1a_u8(hash, 9),
        DType::U64 => fnv1a_u8(hash, 10),
        DType::F8E4M3FN => fnv1a_u8(hash, 11),
        DType::F8E5M2 => fnv1a_u8(hash, 12),
        DType::F16 => fnv1a_u8(hash, 13),
        DType::BF16 => fnv1a_u8(hash, 14),
        DType::F32 => fnv1a_u8(hash, 15),
        DType::F64 => fnv1a_u8(hash, 16),
        DType::Index => fnv1a_u8(hash, 17),
        DType::QuantUniform {
            storage_type,
            expressed_type,
            scale,
            zero_point,
        } => {
            let hash = fnv1a_u8(hash, 18);
            let hash = hash_dtype(hash, storage_type);
            let hash = hash_dtype(hash, expressed_type);
            let hash = fnv1a_str(hash, scale);
            fnv1a_i64(hash, *zero_point)
        }
    }
}

fn hash_dim(hash: u64, dim: &Dim) -> u64 {
    match dim {
        Dim::Static(d) => {
            let hash = fnv1a_u8(hash, 0);
            fnv1a_i64(hash, *d)
        }
        Dim::Dynamic => fnv1a_u8(hash, 1),
        Dim::Symbolic(s) => {
            let hash = fnv1a_u8(hash, 2);
            fnv1a_str(hash, s)
        }
    }
}

fn hash_tensor_type(mut hash: u64, ty: &TensorType) -> u64 {
    hash = fnv1a_u64(hash, ty.shape.len() as u64);
    for dim in &ty.shape {
        hash = hash_dim(hash, dim);
    }
    hash = hash_dtype(hash, &ty.dtype);
    match &ty.encoding {
        None => fnv1a_u8(hash, 0),
        Some(enc) => {
            let hash = fnv1a_u8(hash, 1);
            fnv1a_str(hash, enc)
        }
    }
}

fn hash_type(mut hash: u64, ty: &Type) -> u64 {
    match ty {
        Type::Tensor(t) => {
            hash = fnv1a_u8(hash, 0);
            hash_tensor_type(hash, t)
        }
        Type::Scalar(d) => {
            hash = fnv1a_u8(hash, 1);
            hash_dtype(hash, d)
        }
        Type::Tuple(items) => {
            hash = fnv1a_u8(hash, 2);
            hash = fnv1a_u64(hash, items.len() as u64);
            for item in items {
                hash = hash_type(hash, item);
            }
            hash
        }
        Type::Function { inputs, results } => {
            hash = fnv1a_u8(hash, 3);
            hash = fnv1a_u64(hash, inputs.len() as u64);
            for inp in inputs {
                hash = hash_type(hash, inp);
            }
            hash = fnv1a_u64(hash, results.len() as u64);
            for res in results {
                hash = hash_type(hash, res);
            }
            hash
        }
        Type::Opaque(raw) => {
            hash = fnv1a_u8(hash, 4);
            fnv1a_str(hash, raw)
        }
    }
}

fn hash_attribute<'a>(
    mut hash: u64,
    attr: &'a Attribute,
    scratch: &mut Vec<(&'a str, &'a Attribute)>,
) -> u64 {
    match attr {
        Attribute::Bool(b) => {
            hash = fnv1a_u8(hash, 0);
            fnv1a_u8(hash, u8::from(*b))
        }
        Attribute::Int(i) => {
            hash = fnv1a_u8(hash, 1);
            fnv1a_i64(hash, *i)
        }
        Attribute::Float(f) => {
            hash = fnv1a_u8(hash, 2);
            fnv1a_f64(hash, *f)
        }
        Attribute::String(s) => {
            hash = fnv1a_u8(hash, 3);
            fnv1a_str(hash, s)
        }
        Attribute::SymbolRef(s) => {
            hash = fnv1a_u8(hash, 4);
            fnv1a_str(hash, s)
        }
        Attribute::Type(ty) => {
            hash = fnv1a_u8(hash, 5);
            hash_type(hash, ty)
        }
        Attribute::Array(items) => {
            hash = fnv1a_u8(hash, 6);
            hash = fnv1a_u64(hash, items.len() as u64);
            for item in items {
                hash = hash_attribute(hash, item, scratch);
            }
            hash
        }
        Attribute::DenseIntArray(vals) => {
            hash = fnv1a_u8(hash, 7);
            hash = fnv1a_u64(hash, vals.len() as u64);
            for &v in vals {
                hash = fnv1a_i64(hash, v);
            }
            hash
        }
        Attribute::DenseF64Array(vals) => {
            hash = fnv1a_u8(hash, 8);
            hash = fnv1a_u64(hash, vals.len() as u64);
            for &v in vals {
                hash = fnv1a_f64(hash, v);
            }
            hash
        }
        Attribute::DenseElements { ty, raw_literal } => {
            hash = fnv1a_u8(hash, 9);
            hash = hash_tensor_type(hash, ty);
            fnv1a_str(hash, raw_literal)
        }
        Attribute::TensorRef { key, ty } => {
            hash = fnv1a_u8(hash, 10);
            hash = fnv1a_str(hash, key);
            hash_tensor_type(hash, ty)
        }
        Attribute::Dictionary(map) => {
            hash = fnv1a_u8(hash, 11);
            let start = scratch.len();
            scratch.extend(map.iter().map(|(k, v)| (k.as_str(), v)));
            let end = scratch.len();
            scratch[start..end].sort_unstable_by_key(|(k, _)| *k);
            hash = fnv1a_u64(hash, (end - start) as u64);
            for idx in start..end {
                let (k, v) = scratch[idx];
                hash = fnv1a_str(hash, k);
                hash = hash_attribute(hash, v, scratch);
            }
            scratch.truncate(start);
            hash
        }
        Attribute::Opaque(raw) => {
            hash = fnv1a_u8(hash, 12);
            fnv1a_str(hash, raw)
        }
    }
}

fn hash_region_recursive<'a>(
    module: &'a Module,
    region_id: RegionId,
    mut hash: u64,
    val_map: &mut HashMap<ValueId, u64>,
    attr_scratch: &mut Vec<(&'a str, &'a Attribute)>,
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
                hash = hash_type(hash, &v.ty);
            }
        }
        hash = fnv1a_u64(hash, block.ops.len() as u64);
        for &op_id in &block.ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            hash = fnv1a_str(hash, &op.name.dialect);
            hash = fnv1a_str(hash, &op.name.name);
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
                    hash = hash_type(hash, &v.ty);
                }
            }
            let start = attr_scratch.len();
            attr_scratch.extend(
                op.attributes
                    .iter()
                    .filter(|(k, _)| k.as_str() != "sym_name")
                    .map(|(k, v)| (k.as_str(), v)),
            );
            let end = attr_scratch.len();
            attr_scratch[start..end].sort_unstable_by_key(|(k, _)| *k);
            hash = fnv1a_u64(hash, (end - start) as u64);
            for idx in start..end {
                let (k, attr) = attr_scratch[idx];
                hash = fnv1a_str(hash, k);
                hash = hash_attribute(hash, attr, attr_scratch);
            }
            attr_scratch.truncate(start);
            hash = fnv1a_u64(hash, op.regions.len() as u64);
            for &child_reg in &op.regions {
                hash = hash_region_recursive(module, child_reg, hash, val_map, attr_scratch);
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
    let mut attr_scratch = Vec::new();
    hash_region_recursive(
        module,
        region_id,
        FNV_OFFSET_BASIS,
        &mut val_map,
        &mut attr_scratch,
    )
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
    let mut val_map = HashMap::new();
    let mut attr_scratch = Vec::new();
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
            val_map.clear();
            attr_scratch.clear();
            let h = hash_region_recursive(
                module,
                body_region,
                FNV_OFFSET_BASIS,
                &mut val_map,
                &mut attr_scratch,
            );
            out.push((sym_name, h));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_mlir;
    use indexmap::IndexMap;
    use std::collections::HashSet;
    use std::sync::Arc;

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

    #[test]
    fn test_hash_all_dtype_dim_and_type_variants() {
        let dtypes = vec![
            DType::I1,
            DType::I4,
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U4,
            DType::U8,
            DType::U16,
            DType::U32,
            DType::U64,
            DType::F8E4M3FN,
            DType::F8E5M2,
            DType::F16,
            DType::BF16,
            DType::F32,
            DType::F64,
            DType::Index,
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.02".to_string(),
                zero_point: 0,
            },
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.02".to_string(),
                zero_point: 1,
            },
            DType::QuantUniform {
                storage_type: Box::new(DType::I4),
                expressed_type: Box::new(DType::F16),
                scale: "0.05".to_string(),
                zero_point: 0,
            },
        ];
        let dtype_hashes: HashSet<u64> = dtypes
            .iter()
            .map(|dt| hash_dtype(FNV_OFFSET_BASIS, dt))
            .collect();
        assert_eq!(dtype_hashes.len(), dtypes.len());

        let dims = [
            Dim::Static(4),
            Dim::Static(8),
            Dim::Dynamic,
            Dim::Symbolic("B".to_string()),
            Dim::Symbolic("S".to_string()),
        ];
        let dim_hashes: HashSet<u64> = dims
            .iter()
            .map(|dim| hash_dim(FNV_OFFSET_BASIS, dim))
            .collect();
        assert_eq!(dim_hashes.len(), dims.len());

        let t_plain = TensorType {
            shape: vec![Dim::Static(2), Dim::Dynamic, Dim::Symbolic("N".to_string())],
            dtype: DType::F32,
            encoding: None,
        };
        let t_encoded = TensorType {
            shape: t_plain.shape.clone(),
            dtype: DType::F32,
            encoding: Some("#sparse".to_string()),
        };
        assert_ne!(
            hash_tensor_type(FNV_OFFSET_BASIS, &t_plain),
            hash_tensor_type(FNV_OFFSET_BASIS, &t_encoded)
        );

        let types = vec![
            Type::Tensor(t_plain.clone()),
            Type::Tensor(t_encoded),
            Type::Scalar(DType::F32),
            Type::Scalar(DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.1".to_string(),
                zero_point: -128,
            }),
            Type::Tuple(vec![
                Type::Scalar(DType::I32),
                Type::Tensor(t_plain.clone()),
            ]),
            Type::Function {
                inputs: vec![Type::Tensor(t_plain.clone())],
                results: vec![Type::Scalar(DType::F32)],
            },
            Type::Opaque("!cf.custom<1>".to_string()),
        ];
        let type_hashes: HashSet<u64> = types
            .iter()
            .map(|ty| hash_type(FNV_OFFSET_BASIS, ty))
            .collect();
        assert_eq!(type_hashes.len(), types.len());
    }

    #[test]
    fn test_hash_all_attribute_variants_and_normalization() {
        let tensor_ty = TensorType::static_shape(&[2, 2], DType::F32);
        let tensor_ty_f16 = TensorType::static_shape(&[2, 2], DType::F16);

        let mut dict_ab = IndexMap::new();
        dict_ab.insert("a".to_string(), Attribute::Int(1));
        dict_ab.insert("b".to_string(), Attribute::Bool(true));

        let mut dict_ba = IndexMap::new();
        dict_ba.insert("b".to_string(), Attribute::Bool(true));
        dict_ba.insert("a".to_string(), Attribute::Int(1));

        let mut nested_a = IndexMap::new();
        nested_a.insert("outer".to_string(), Attribute::Dictionary(dict_ab.clone()));
        nested_a.insert("tag".to_string(), Attribute::String("x".to_string()));

        let mut nested_b = IndexMap::new();
        nested_b.insert("tag".to_string(), Attribute::String("x".to_string()));
        nested_b.insert("outer".to_string(), Attribute::Dictionary(dict_ba.clone()));

        let attrs = vec![
            Attribute::Bool(false),
            Attribute::Bool(true),
            Attribute::Int(42),
            Attribute::Float(1.5),
            Attribute::String("foo".to_string()),
            Attribute::SymbolRef("foo".to_string()),
            Attribute::Type(Type::Tensor(tensor_ty.clone())),
            Attribute::Array(vec![Attribute::Int(1), Attribute::Int(2)]),
            Attribute::DenseIntArray(vec![1, 2]),
            Attribute::DenseF64Array(vec![1.0, 2.0]),
            Attribute::DenseElements {
                ty: tensor_ty.clone(),
                raw_literal: Arc::from("1.0"),
            },
            Attribute::DenseElements {
                ty: tensor_ty_f16.clone(),
                raw_literal: Arc::from("1.0"),
            },
            Attribute::DenseElements {
                ty: tensor_ty.clone(),
                raw_literal: Arc::from("2.0"),
            },
            Attribute::TensorRef {
                key: "w0".to_string(),
                ty: tensor_ty.clone(),
            },
            Attribute::TensorRef {
                key: "w1".to_string(),
                ty: tensor_ty.clone(),
            },
            Attribute::TensorRef {
                key: "w0".to_string(),
                ty: tensor_ty_f16,
            },
            Attribute::Dictionary(dict_ab.clone()),
            Attribute::Dictionary(nested_a.clone()),
            Attribute::Opaque("#cf.attr".to_string()),
        ];

        fn hash_attr_once(attr: &Attribute) -> u64 {
            let mut scratch = Vec::new();
            let h = hash_attribute(FNV_OFFSET_BASIS, attr, &mut scratch);
            assert!(scratch.is_empty());
            h
        }

        let attr_hashes: HashSet<u64> = attrs.iter().map(hash_attr_once).collect();
        assert_eq!(attr_hashes.len(), attrs.len());

        // Dictionary hashing must be invariant to insertion order, including nested dictionaries.
        let h_ab = hash_attr_once(&Attribute::Dictionary(dict_ab));
        let h_ba = hash_attr_once(&Attribute::Dictionary(dict_ba));
        assert_eq!(h_ab, h_ba);

        let h_na = hash_attr_once(&Attribute::Dictionary(nested_a));
        let h_nb = hash_attr_once(&Attribute::Dictionary(nested_b));
        assert_eq!(h_na, h_nb);

        // Float normalization: -0.0 == +0.0 and distinct NaN payloads canonicalize identically.
        let h_pos_zero = hash_attr_once(&Attribute::Float(0.0));
        let h_neg_zero = hash_attr_once(&Attribute::Float(-0.0));
        assert_eq!(h_pos_zero, h_neg_zero);

        let h_arr_pos = hash_attr_once(&Attribute::DenseF64Array(vec![0.0, 1.0]));
        let h_arr_neg = hash_attr_once(&Attribute::DenseF64Array(vec![-0.0, 1.0]));
        assert_eq!(h_arr_pos, h_arr_neg);

        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0042);
        assert_eq!(
            hash_attr_once(&Attribute::Float(nan_a)),
            hash_attr_once(&Attribute::Float(nan_b))
        );
        assert_ne!(
            hash_attr_once(&Attribute::Float(f64::INFINITY)),
            hash_attr_once(&Attribute::Float(f64::NEG_INFINITY))
        );
    }
}
