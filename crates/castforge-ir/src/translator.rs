//! Composable [`Payload`], [`Translator`], and [`TranslatorChain`] A-to-B pipeline abstraction.

use super::*;
use anyhow::{Result, anyhow};

/// Data payload flowing between concatenated A-to-B [`Translator`] modules.
#[derive(Debug, Clone)]
pub enum Payload {
    /// Raw binary bytes (e.g., GGUF v2/v3 or SafeTensors binary input/output).
    Bytes(Vec<u8>),
    /// UTF-8 text (e.g., MLIR source text, ONNX JSON, or generated Rust / C99 / WGSL / Viz code).
    Text(String),
    /// In-memory Dual-Plane IR [`Module`] (`Compute Graph + TensorStore`).
    Ir(Box<Module>),
}

impl Payload {
    /// Constructs a [`Payload::Ir`] from a [`Module`].
    pub fn from_ir(module: Module) -> Self {
        Self::Ir(Box::new(module))
    }

    /// Returns the human-readable payload kind (`"bytes"`, `"text"`, `"ir"`).
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Bytes(_) => "bytes",
            Self::Text(_) => "text",
            Self::Ir(_) => "ir",
        }
    }

    /// Extracts the inner [`Module`] if this payload is [`Payload::Ir`].
    pub fn into_ir(self) -> Result<Module> {
        match self {
            Self::Ir(m) => Ok(*m),
            other => Err(anyhow!("Expected Payload::Ir, found {}", other.kind())),
        }
    }

    /// Extracts the inner [`String`] if this payload is [`Payload::Text`].
    pub fn into_text(self) -> Result<String> {
        match self {
            Self::Text(s) => Ok(s),
            other => Err(anyhow!("Expected Payload::Text, found {}", other.kind())),
        }
    }

    /// Extracts the inner `Vec<u8>` if this payload is [`Payload::Bytes`].
    pub fn into_bytes(self) -> Result<Vec<u8>> {
        match self {
            Self::Bytes(b) => Ok(b),
            other => Err(anyhow!("Expected Payload::Bytes, found {}", other.kind())),
        }
    }
}

/// A single-purpose modular A-to-B translator (`Input Payload -> Output Payload`).
///
/// Complex compiler, weight-surgery, loop-scheduling, and code-generation workflows are
/// built by concatenating a sequence of simple [`Translator`] modules in a [`TranslatorChain`].
pub trait Translator: Send + Sync {
    /// Canonical identifier of this A-to-B translator module (e.g., `"parse-mlir"`,
    /// `"fuse-attention"`, `"schedule-loops"`, `"codegen-rust"`).
    fn name(&self) -> &str;

    /// Expected input representation (`"text"`, `"bytes"`, `"ir"`).
    fn input_kind(&self) -> &'static str;

    /// Produced output representation (`"text"`, `"bytes"`, `"ir"`).
    fn output_kind(&self) -> &'static str;

    /// Translates `input` (`A`) into `output` (`B`).
    fn translate(&mut self, input: Payload) -> Result<Payload>;
}

/// Concatenated sequence of modular A-to-B [`Translator`] stages (`T_1 -> T_2 -> ... -> T_n`).
#[derive(Default)]
pub struct TranslatorChain {
    stages: Vec<Box<dyn Translator>>,
}

impl TranslatorChain {
    /// Creates an empty [`TranslatorChain`].
    pub fn new() -> Self {
        Self { stages: Vec::new() }
    }

    /// Appends an A-to-B [`Translator`] stage to the end of the chain.
    pub fn push(&mut self, stage: Box<dyn Translator>) -> &mut Self {
        self.stages.push(stage);
        self
    }

    /// Builder-style method to append an A-to-B [`Translator`] stage.
    pub fn then<T: Translator + 'static>(mut self, stage: T) -> Self {
        self.stages.push(Box::new(stage));
        self
    }

    /// Returns the number of concatenated translator stages.
    pub fn len(&self) -> usize {
        self.stages.len()
    }

    /// Returns `true` if the chain has no stages.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Returns a summary of stage transitions (`name (A -> B)`).
    pub fn describe_stages(&self) -> Vec<String> {
        self.stages
            .iter()
            .map(|s| format!("{} ({} -> {})", s.name(), s.input_kind(), s.output_kind()))
            .collect()
    }

    /// Executes all concatenated [`Translator`] modules sequentially on `initial`.
    pub fn execute(&mut self, initial: Payload) -> Result<Payload> {
        let mut current = initial;
        for (idx, stage) in self.stages.iter_mut().enumerate() {
            if current.kind() != stage.input_kind() {
                return Err(anyhow!(
                    "TranslatorChain stage {idx} (`{}`) expected `{}` input, found `{}`",
                    stage.name(),
                    stage.input_kind(),
                    current.kind()
                ));
            }
            current = stage.translate(current).map_err(|e| {
                anyhow!(
                    "TranslatorChain stage {idx} (`{}`) failed: {e}",
                    stage.name()
                )
            })?;
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;
    use smallvec::SmallVec;

    #[test]
    fn test_ir_fixes_and_roundtrips() {
        // 1. Purity of castforge compute ops vs collective/stateful ops
        let mut m = Module::new(Some("test".to_string()));
        let blk = m.body_block();
        let fma_id = m.add_operation(
            blk,
            OpName::new("castforge", "fma"),
            SmallVec::new(),
            Vec::new(),
            IndexMap::new(),
            Vec::new(),
            false,
            Location::Unknown,
        );
        let ar_id = m.add_operation(
            blk,
            OpName::new("castforge", "all_reduce"),
            SmallVec::new(),
            Vec::new(),
            IndexMap::new(),
            Vec::new(),
            false,
            Location::Unknown,
        );
        assert!(m.ops[fma_id].is_pure());
        assert!(!m.ops[ar_id].is_pure());

        // 2. Recursive region cleanup on remove_op
        let sub_blk = m.create_block(None);
        let _arg = m.add_block_argument(sub_blk, Some("a".to_string()), Type::Scalar(DType::F32));
        let sub_reg = m.create_region(vec![sub_blk]);
        let reg_op = m.add_operation(
            blk,
            OpName::new("stablehlo", "while"),
            SmallVec::new(),
            Vec::new(),
            IndexMap::new(),
            vec![sub_reg],
            false,
            Location::Unknown,
        );
        assert!(m.regions.contains_key(sub_reg));
        assert!(m.blocks.contains_key(sub_blk));
        m.remove_op(blk, reg_op);
        assert!(!m.regions.contains_key(sub_reg));
        assert!(!m.blocks.contains_key(sub_blk));
        assert!(m.verify().is_ok());

        // 3. 3D nested literal formatting
        let dims_3d = vec![Dim::Static(2), Dim::Static(1), Dim::Static(2)];
        let lit = format_dense_f32_literal(&[1.0, 2.0, 3.0, 4.0], &dims_3d);
        assert_eq!(lit, "[[[1.0, 2.0]], [[3.0, 4.0]]]");

        // 4. Tuple and Opaque type parsing and FileLineCol location parsing
        let ty = parse_type("tuple<tensor<2xf32>, i32>", 1).expect("tuple parses");
        assert_eq!(ty.to_string(), "tuple<tensor<2xf32>, i32>");
        let opq = parse_type("!castforge.stream", 1).expect("opaque parses");
        assert_eq!(opq, Type::Opaque("!castforge.stream".to_string()));

        let mlir_src = concat!(
            "module @m {\n",
            "  func.func @f1(%x: tensor<2xf32>) -> tensor<2xf32> loc(\"m.py\":10:2) {\n",
            "    %c = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32> loc(\"m.py\":11:4)\n",
            "    %y = stablehlo.add %x, %c : tensor<2xf32>\n",
            "    return %y : tensor<2xf32>\n",
            "  }\n",
            "  func.func @f2(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %c = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>\n",
            "    %y = stablehlo.add %x, %c : tensor<2xf32>\n",
            "    return %y : tensor<2xf32>\n",
            "  }\n",
            "}\n"
        );
        let parsed = parse_mlir(mlir_src).expect("valid mlir");
        assert_eq!(parsed.tensor_store.len(), 0);
        let eager = MlirParser::new()
            .with_eager_inline_dense(true)
            .parse_module(mlir_src)
            .expect("valid mlir eager");
        assert_eq!(eager.tensor_store.len(), 2);
        let fns = parsed.functions();
        assert_eq!(
            parsed.ops[fns[0]].location,
            Location::FileLineCol {
                file: "m.py".to_string(),
                line: 10,
                col: 2,
            }
        );

        // 5. Module::default() is valid and does not panic on body_block()
        let def_mod = Module::default();
        let _ = def_mod.body_block();
        assert!(def_mod.verify().is_ok());

        // 7. Bracketed uniform splat detection
        let splat_attr = Attribute::DenseElements {
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            raw_literal: std::sync::Arc::from("[[1.0, 1.0], [1.0, 1.0]]"),
        };
        assert!(splat_attr.is_splat_one());
        assert!(!splat_attr.is_splat_zero());

        // 8. Non-default contracting_dims / batching_dims & iota dim round-trip
        let dg_mlir = concat!(
            "module @dg {\n",
            "  func.func @main(%a: tensor<2x3x4xf32>, %b: tensor<2x3x5xf32>)",
            " -> tensor<2x4x5xf32> {\n",
            "    %idx = stablehlo.iota dim = 1 : tensor<2x4xi32>\n",
            "    %out = stablehlo.dot_general %a, %b, batching_dims = [0] x [0],",
            " contracting_dims = [1] x [1]",
            " : (tensor<2x3x4xf32>, tensor<2x3x5xf32>) -> tensor<2x4x5xf32>\n",
            "    return %out : tensor<2x4x5xf32>\n",
            "  }\n",
            "}\n"
        );
        let dg_mod = parse_mlir(dg_mlir).expect("dg_mlir parses");
        let dg_fn = dg_mod.functions()[0];
        let dg_blk = dg_mod.regions[dg_mod.ops[dg_fn].regions[0]].blocks[0];
        let iota_op = &dg_mod.ops[dg_mod.blocks[dg_blk].ops[0]];
        assert_eq!(
            iota_op.attributes.get("iota_dimension"),
            Some(&Attribute::Int(1))
        );
        let dot_op = &dg_mod.ops[dg_mod.blocks[dg_blk].ops[1]];
        assert_eq!(
            dot_op.attributes.get("lhs_batching_dimensions"),
            Some(&Attribute::DenseIntArray(vec![0]))
        );
        assert_eq!(
            dot_op.attributes.get("rhs_contracting_dimensions"),
            Some(&Attribute::DenseIntArray(vec![1]))
        );
        assert!(verify_stablehlo_shapes(&dg_mod, dot_op.id).is_ok());

        // 9. Attribute parsing for array<f64: ...>, nested dict, and non-int array
        let attr_f64 = parser::parse_attribute_value("array<f64: 1.5, 2.5>");
        assert_eq!(attr_f64, Attribute::DenseF64Array(vec![1.5, 2.5]));
        let attr_str_arr = parser::parse_attribute_value("[\"x\", \"y\"]");
        assert_eq!(
            attr_str_arr,
            Attribute::Array(vec![
                Attribute::String("x".to_string()),
                Attribute::String("y".to_string()),
            ])
        );

        // 10. f32_to_f16_bits preserves negative zero sign on underflow
        assert_eq!(f32_to_f16_bits(-1e-10), 0x8000);

        // 11. Module::verify detects DanglingOp and InvalidValueDef
        let mut bad_mod = Module::new(None);
        let bad_blk = bad_mod.body_block();
        let dummy_op = bad_mod.add_operation(
            bad_blk,
            OpName::new("stablehlo", "constant"),
            SmallVec::new(),
            vec![(Some("v".to_string()), Type::Scalar(DType::F32))],
            IndexMap::new(),
            Vec::new(),
            true,
            Location::Unknown,
        );
        bad_mod.ops.remove(dummy_op);
        assert!(matches!(bad_mod.verify(), Err(VerifyError::DanglingOp)));

        // 12. Quote-aware comment stripping, func attributes, and nested region parsing
        let nested_src = concat!(
            "module @nested {\n",
            "  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32>",
            " attributes {tag = \"http://a//b\"} {\n",
            "    %w = stablehlo.while %x : (tensor<2xf32>) -> tensor<2xf32> {\n",
            "      %y = stablehlo.add %x, %x : tensor<2xf32>\n",
            "    }\n",
            "    %z = stablehlo.add %w, %x : tensor<2xf32>\n",
            "    return %z : tensor<2xf32>\n",
            "  }\n",
            "}\n"
        );
        let nested_mod = parse_mlir(nested_src).expect("nested_src parses");
        let fn_id = nested_mod.functions()[0];
        assert_eq!(
            nested_mod.ops[fn_id].attributes.get("tag"),
            Some(&Attribute::String("http://a//b".to_string()))
        );
        let printed_nested = print_mlir(&nested_mod);
        assert!(printed_nested.contains("attributes {tag = \"http://a//b\"}"));
        let reparsed_nested = parse_mlir(&printed_nested).expect("reparses");
        assert!(reparsed_nested.verify().is_ok());

        // 13. Printer SSA name collision disambiguation
        let mut col_mod = parse_mlir(
            "module {\n  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
             %a = stablehlo.add %x, %x : tensor<2xf32>\n    \
             %b = stablehlo.multiply %a, %x : tensor<2xf32>\n    \
             return %b : tensor<2xf32>\n  }\n}\n",
        )
        .expect("parses");
        for (_, v) in col_mod.values.iter_mut() {
            if v.ssa_name.as_deref() == Some("b") {
                v.ssa_name = Some("a".to_string());
            }
        }
        let col_printed = print_mlir(&col_mod);
        assert!(col_printed.contains("%a_1 ="));
        assert!(parse_mlir(&col_printed).is_ok());

        // 14. Shape verification for Select, Pad, DynamicSlice, Reduce, UniformDequantize
        let shape_mlir = concat!(
            "module {\n",
            "  func.func @s(%p: tensor<2xi1>, %x: tensor<2xf32>) -> tensor<3xf32> {\n",
            "    %s = stablehlo.select %p, %x, %x",
            " : (tensor<2xi1>, tensor<2xf32>, tensor<2xf32>) -> tensor<3xf32>\n",
            "    return %s : tensor<3xf32>\n",
            "  }\n",
            "}\n"
        );
        let shape_mod = parse_mlir(shape_mlir).expect("parses");
        let s_fn = shape_mod.functions()[0];
        let s_blk = shape_mod.regions[shape_mod.ops[s_fn].regions[0]].blocks[0];
        let s_op = shape_mod.blocks[s_blk].ops[0];
        assert!(verify_stablehlo_shapes(&shape_mod, s_op).is_err());

        // 15. SafeTensors import/export translator round-trip (default deferred parser)
        let st_bytes = SafetensorsExportTranslator
            .translate(Payload::from_ir(parsed))
            .expect("export st")
            .into_bytes()
            .expect("bytes");
        let st_mod = import_safetensors_bytes(&st_bytes).expect("import st");
        assert_eq!(st_mod.tensor_store.len(), 2);
        assert!(st_mod.verify().is_ok());

        // Also verify eager mode exports without duplicating constants.
        let eager_st_bytes = SafetensorsExportTranslator
            .translate(Payload::from_ir(eager))
            .expect("export eager st")
            .into_bytes()
            .expect("eager bytes");
        let eager_st_mod = import_safetensors_bytes(&eager_st_bytes).expect("import eager st");
        assert_eq!(eager_st_mod.tensor_store.len(), 2);
        assert!(eager_st_mod.verify().is_ok());

        // Mixed splat + non-splat + dense_resource + duplicate SSA name across functions.
        let mixed_mlir = concat!(
            "module @mixed_st {\n",
            "  func.func @f1(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
            "    %eps = stablehlo.constant dense<1.0e-5> : tensor<2x2xf32>\n",
            "    %w = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>\n",
            "    %r = stablehlo.constant dense_resource<ext_w> : tensor<2x2xf32>\n",
            "    %a = stablehlo.add %x, %eps : tensor<2x2xf32>\n",
            "    %b = stablehlo.add %a, %w : tensor<2x2xf32>\n",
            "    %c = stablehlo.add %b, %r : tensor<2x2xf32>\n",
            "    return %c : tensor<2x2xf32>\n",
            "  }\n",
            "  func.func @f2(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
            "    %w = stablehlo.constant dense<[[5.0, 6.0], [7.0, 8.0]]> : tensor<2x2xf32>\n",
            "    %y = stablehlo.add %x, %w : tensor<2x2xf32>\n",
            "    return %y : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mixed_mod = parse_mlir(mixed_mlir).expect("parse mixed_st");
        assert!(mixed_mod.tensor_store.is_empty());
        mixed_mod.tensor_store.insert(TensorEntry::from_f32(
            "ext_w",
            TensorType::static_shape(&[2, 2], DType::F32),
            vec![9.0, 10.0, 11.0, 12.0],
        ));
        let mixed_bytes = SafetensorsExportTranslator
            .translate(Payload::from_ir(mixed_mod))
            .expect("export mixed st")
            .into_bytes()
            .expect("mixed bytes");
        let mixed_st = import_safetensors_bytes(&mixed_bytes).expect("import mixed st");
        assert_eq!(mixed_st.tensor_store.len(), 4);
        assert!(mixed_st.tensor_store.get("ext_w").is_some());
        assert!(mixed_st.tensor_store.get("eps").is_some());
        assert!(mixed_st.tensor_store.get("w").is_some());
        assert!(mixed_st.tensor_store.get("w_1").is_some());

        // 16. Terminators, multi-region `{ ... } { ... }`, `^bb0(%arg: ty):`, and typed attributes
        let multi_region_mlir = concat!(
            "module @mr {\n",
            "  func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x2xf32>)",
            " -> tensor<2x6xf32> {\n",
            "    %cat = stablehlo.concatenate %x, %y, dimension = 1 : i64",
            " : (tensor<2x4xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>\n",
            "    %w = stablehlo.while %cat : (tensor<2x6xf32>) -> tensor<2x6xf32> {\n",
            "    ^bb0(%arg0: tensor<2x6xf32>):\n",
            "      %c = stablehlo.compare %arg0, %arg0, EQ",
            " : (tensor<2x6xf32>, tensor<2x6xf32>) -> tensor<2x6xi1>\n",
            "      stablehlo.return %c : tensor<2x6xi1>\n",
            "    } {\n",
            "    ^bb0(%arg1: tensor<2x6xf32>):\n",
            "      %inv = stablehlo.add %x, %x : tensor<2x4xf32>\n",
            "      %next = stablehlo.add %arg1, %arg1 : tensor<2x6xf32>\n",
            "      stablehlo.return %next : tensor<2x6xf32>\n",
            "    }\n",
            "    return %w : tensor<2x6xf32>\n",
            "  }\n",
            "}\n"
        );
        let mr_mod = parse_mlir(multi_region_mlir).expect("multi_region_mlir parses");
        assert!(mr_mod.verify().is_ok());
        let mr_fn = mr_mod.functions()[0];
        let mr_blk = mr_mod.regions[mr_mod.ops[mr_fn].regions[0]].blocks[0];
        let cat_op = &mr_mod.ops[mr_mod.blocks[mr_blk].ops[0]];
        assert_eq!(cat_op.attributes.get("dimension"), Some(&Attribute::Int(1)));
        assert!(verify_stablehlo_shapes(&mr_mod, cat_op.id).is_ok());
        let while_op = &mr_mod.ops[mr_mod.blocks[mr_blk].ops[1]];
        assert_eq!(while_op.regions.len(), 2);

        let mr_printed = print_mlir(&mr_mod);
        assert!(mr_printed.contains("} {"));
        assert!(mr_printed.contains("^bb0("));
        assert!(mr_printed.contains("stablehlo.return"));
        let mr_reparsed = parse_mlir(&mr_printed).expect("mr_printed reparses");
        assert_eq!(
            mr_reparsed.ops[mr_reparsed.blocks[mr_reparsed.regions
                [mr_reparsed.ops[mr_reparsed.functions()[0]].regions[0]]
                .blocks[0]]
                .ops[1]]
                .regions
                .len(),
            2
        );
    }
}
