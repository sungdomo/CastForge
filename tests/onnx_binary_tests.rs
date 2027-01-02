#[cfg(feature = "cli")]
use castforge::ir::TensorStore;
use castforge::ir::{
    DType, Dim, MlirParseTranslator, OnnxBinaryExportTranslator, OnnxBinaryImportTranslator,
    OnnxExportOptions, OnnxExternalDataMode, Payload, TensorBacking, TensorEntry, TensorType,
    TranslatorChain, export_onnx_binary_file, export_onnx_binary_file_with_options,
    export_onnx_bytes, import_onnx_bytes, import_onnx_file, parse_mlir, print_mlir,
};
use std::process::Command;

// ---------------------------------------------------------------------------
// Minimal protobuf v3 wire encoder helpers for constructing standard .onnx
// binary fixtures in tests (no external protobuf crate required).
// ---------------------------------------------------------------------------

fn pb_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut b = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if val == 0 {
            break;
        }
    }
}

fn pb_tag(buf: &mut Vec<u8>, field: u32, wire: u32) {
    pb_varint(buf, u64::from((field << 3) | wire));
}

fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(buf, field, 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(buf, field, s.as_bytes());
}

fn pb_i64(buf: &mut Vec<u8>, field: u32, v: i64) {
    pb_tag(buf, field, 0);
    pb_varint(buf, v as u64);
}

fn pb_f32(buf: &mut Vec<u8>, field: u32, v: f32) {
    pb_tag(buf, field, 5);
    buf.extend_from_slice(&v.to_le_bytes());
}

fn enc_value_info(name: &str, elem_type: i32, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        pb_i64(&mut dim, 1, d);
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_ty = Vec::new();
    pb_i64(&mut tensor_ty, 1, i64::from(elem_type));
    pb_bytes(&mut tensor_ty, 2, &shape);
    let mut ty = Vec::new();
    pb_bytes(&mut ty, 1, &tensor_ty);
    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &ty);
    vi
}

fn enc_tensor_raw(name: &str, elem_type: i32, dims: &[i64], raw: &[u8]) -> Vec<u8> {
    let mut t = Vec::new();
    let mut packed_dims = Vec::new();
    for &d in dims {
        pb_varint(&mut packed_dims, d as u64);
    }
    if !packed_dims.is_empty() {
        pb_bytes(&mut t, 1, &packed_dims);
    }
    pb_i64(&mut t, 2, i64::from(elem_type));
    if !name.is_empty() {
        pb_str(&mut t, 8, name);
    }
    pb_bytes(&mut t, 9, raw);
    t
}

fn enc_tensor_f32(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    enc_tensor_raw(name, 1, dims, &raw)
}

fn enc_tensor_i64(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    enc_tensor_raw(name, 7, dims, &raw)
}

fn enc_attr_i64(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_i64(&mut a, 3, val);
    pb_i64(&mut a, 20, 2); // INT
    a
}

fn enc_attr_f32(name: &str, val: f32) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_f32(&mut a, 2, val);
    pb_i64(&mut a, 20, 1); // FLOAT
    a
}

fn enc_attr_str(name: &str, val: &str) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_str(&mut a, 4, val);
    pb_i64(&mut a, 20, 3); // STRING
    a
}

fn enc_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    let mut packed = Vec::new();
    for &v in vals {
        pb_varint(&mut packed, v as u64);
    }
    pb_bytes(&mut a, 8, &packed);
    pb_i64(&mut a, 20, 7); // INTS
    a
}

fn enc_attr_tensor(name: &str, tensor_bytes: &[u8]) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_bytes(&mut a, 5, tensor_bytes);
    pb_i64(&mut a, 20, 4); // TENSOR
    a
}

fn enc_node(
    op_type: &str,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: &[Vec<u8>],
) -> Vec<u8> {
    let mut n = Vec::new();
    for &i in inputs {
        pb_str(&mut n, 1, i);
    }
    for &o in outputs {
        pb_str(&mut n, 2, o);
    }
    pb_str(&mut n, 3, name);
    pb_str(&mut n, 4, op_type);
    for attr in attrs {
        pb_bytes(&mut n, 5, attr);
    }
    n
}

fn enc_model(
    graph_name: &str,
    inputs: &[Vec<u8>],
    outputs: &[Vec<u8>],
    initializers: &[Vec<u8>],
    nodes: &[Vec<u8>],
) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        pb_bytes(&mut g, 1, n);
    }
    pb_str(&mut g, 2, graph_name);
    for init in initializers {
        pb_bytes(&mut g, 5, init);
    }
    for inp in inputs {
        pb_bytes(&mut g, 11, inp);
    }
    for out in outputs {
        pb_bytes(&mut g, 12, out);
    }
    let mut opset = Vec::new();
    pb_str(&mut opset, 1, "");
    pb_i64(&mut opset, 2, 18);

    let mut m = Vec::new();
    pb_i64(&mut m, 1, 9); // ir_version
    pb_str(&mut m, 2, "castforge-test");
    pb_bytes(&mut m, 7, &g);
    pb_bytes(&mut m, 8, &opset);
    m
}

// ---------------------------------------------------------------------------
// Fixture builders: MLP, CNN, and Transformer block
// ---------------------------------------------------------------------------

fn build_mlp_onnx_bytes() -> Vec<u8> {
    // x: [2, 4] f32 -> Gemm(w1: [4, 4] f32, b1: [4] f32) -> Relu -> y: [2, 4] f32
    let w1 = enc_tensor_f32("fc1.weight", &[4, 4], &[0.25; 16]);
    let b1 = enc_tensor_f32("fc1.bias", &[4], &[0.1, 0.2, 0.3, 0.4]);
    let n_gemm = enc_node(
        "Gemm",
        "gemm0",
        &["x", "fc1.weight", "fc1.bias"],
        &["h1"],
        &[],
    );
    let n_relu = enc_node("Relu", "relu0", &["h1"], &["y"], &[]);
    enc_model(
        "mlp_model",
        &[enc_value_info("x", 1, &[2, 4])],
        &[enc_value_info("y", 1, &[2, 4])],
        &[w1, b1],
        &[n_gemm, n_relu],
    )
}

fn build_cnn_onnx_bytes() -> Vec<u8> {
    // x: [1, 3, 8, 8] -> Conv(W:[4,3,3,3], B:[4], strides=[1,1], pads=[0,0,0,0])
    // -> [1, 4, 6, 6] -> BatchNormalization -> Relu -> y: [1, 4, 6, 6]
    let w = enc_tensor_f32("conv.weight", &[4, 3, 3, 3], &[0.1; 108]);
    let b = enc_tensor_f32("conv.bias", &[4], &[0.0, 0.1, 0.2, 0.3]);
    let bn_scale = enc_tensor_f32("bn.scale", &[4], &[1.0; 4]);
    let bn_bias = enc_tensor_f32("bn.bias", &[4], &[0.0; 4]);
    let bn_mean = enc_tensor_f32("bn.mean", &[4], &[0.0; 4]);
    let bn_var = enc_tensor_f32("bn.var", &[4], &[1.0; 4]);

    let n_conv = enc_node(
        "Conv",
        "conv0",
        &["x", "conv.weight", "conv.bias"],
        &["c0"],
        &[
            enc_attr_ints("strides", &[1, 1]),
            enc_attr_ints("pads", &[0, 0, 0, 0]),
        ],
    );
    let n_bn = enc_node(
        "BatchNormalization",
        "bn0",
        &["c0", "bn.scale", "bn.bias", "bn.mean", "bn.var"],
        &["b0"],
        &[enc_attr_f32("epsilon", 1e-5)],
    );
    let n_relu = enc_node("Relu", "relu0", &["b0"], &["y"], &[]);

    enc_model(
        "cnn_model",
        &[enc_value_info("x", 1, &[1, 3, 8, 8])],
        &[enc_value_info("y", 1, &[1, 4, 6, 6])],
        &[w, b, bn_scale, bn_bias, bn_mean, bn_var],
        &[n_conv, n_bn, n_relu],
    )
}

fn build_transformer_onnx_bytes() -> Vec<u8> {
    // Transformer block exercising:
    // LayerNormalization -> Cast(f32->f16->f32) -> Split(axis=-1, [4, 4])
    // -> branch0: Gelu(tanh) + Erf
    // -> branch1: Constant + Shape + ConstantOfShape + Expand + Range + QuantizeLinear +
    //             DequantizeLinear
    // Multi-output graph returning (y_gelu, y_dq)
    let ln_scale = enc_tensor_f32("ln.weight", &[8], &[1.0; 8]);
    let ln_bias = enc_tensor_f32("ln.bias", &[8], &[0.0; 8]);
    let q_scale = enc_tensor_f32("q.scale", &[], &[0.05]);
    let q_zp = enc_tensor_raw("q.zp", 3, &[], &[0u8]); // I8 scalar 0
    let start_c = enc_tensor_i64("r.start", &[], &[0]);
    let limit_c = enc_tensor_i64("r.limit", &[], &[4]);
    let delta_c = enc_tensor_i64("r.delta", &[], &[1]);
    let split_sizes = enc_tensor_i64("split_sz", &[2], &[4, 4]);

    let n_ln = enc_node(
        "LayerNormalization",
        "ln0",
        &["x", "ln.weight", "ln.bias"],
        &["h_ln"],
        &[enc_attr_i64("axis", -1), enc_attr_f32("epsilon", 1e-5)],
    );
    let n_cast_f16 = enc_node(
        "Cast",
        "cast_f16",
        &["h_ln"],
        &["h_f16"],
        &[enc_attr_i64("to", 10)], // FLOAT16
    );
    let n_cast_f32 = enc_node(
        "Cast",
        "cast_f32",
        &["h_f16"],
        &["h_f32"],
        &[enc_attr_i64("to", 1)], // FLOAT
    );
    let n_split = enc_node(
        "Split",
        "split0",
        &["h_f32", "split_sz"],
        &["s0", "s1"],
        &[enc_attr_i64("axis", -1)],
    );
    let n_gelu = enc_node(
        "Gelu",
        "gelu0",
        &["s0"],
        &["g0"],
        &[enc_attr_str("approximate", "tanh")],
    );
    let n_erf = enc_node("Erf", "erf0", &["g0"], &["y_gelu"], &[]);

    // Shape + Constant + ConstantOfShape + Expand + Range + QuantizeLinear + DequantizeLinear
    let n_shape = enc_node("Shape", "shape0", &["s1"], &["s1_shape"], &[]);
    let n_cos = enc_node(
        "ConstantOfShape",
        "cos0",
        &["s1_shape"],
        &["ones_s1"],
        &[enc_attr_tensor("value", &enc_tensor_f32("", &[1], &[1.0]))],
    );
    let n_const = enc_node(
        "Constant",
        "const_row",
        &[],
        &["row_bias"],
        &[enc_attr_tensor(
            "value",
            &enc_tensor_f32("", &[1, 4], &[0.1, 0.2, 0.3, 0.4]),
        )],
    );
    let n_expand = enc_node(
        "Expand",
        "exp0",
        &["row_bias", "s1_shape"],
        &["exp_bias"],
        &[],
    );
    let n_range = enc_node(
        "Range",
        "range0",
        &["r.start", "r.limit", "r.delta"],
        &["pos_ids"],
        &[],
    );
    let n_pos_f32 = enc_node(
        "Cast",
        "pos_f32",
        &["pos_ids"],
        &["pos_f"],
        &[enc_attr_i64("to", 1)],
    );
    let n_add0 = enc_node("Add", "add0", &["s1", "ones_s1"], &["t0"], &[]);
    let n_add1 = enc_node("Add", "add1", &["t0", "exp_bias"], &["t1"], &[]);
    let n_add2 = enc_node("Add", "add2", &["t1", "pos_f"], &["t2"], &[]);
    let n_ql = enc_node(
        "QuantizeLinear",
        "ql0",
        &["t2", "q.scale", "q.zp"],
        &["t_q"],
        &[],
    );
    let n_dql = enc_node(
        "DequantizeLinear",
        "dql0",
        &["t_q", "q.scale", "q.zp"],
        &["y_dq"],
        &[],
    );

    enc_model(
        "transformer_block",
        &[enc_value_info("x", 1, &[2, 8])],
        &[
            enc_value_info("y_gelu", 1, &[2, 4]),
            enc_value_info("y_dq", 1, &[2, 4]),
        ],
        &[
            ln_scale,
            ln_bias,
            q_scale,
            q_zp,
            start_c,
            limit_c,
            delta_c,
            split_sizes,
        ],
        &[
            n_ln, n_cast_f16, n_cast_f32, n_split, n_gelu, n_erf, n_shape, n_cos, n_const,
            n_expand, n_range, n_pos_f32, n_add0, n_add1, n_add2, n_ql, n_dql,
        ],
    )
}

#[test]
fn test_binary_onnx_mlp_cnn_and_transformer_import() {
    // 1. MLP
    let mlp_bytes = build_mlp_onnx_bytes();
    let mlp_mod = import_onnx_bytes(&mlp_bytes).expect("import binary MLP");
    assert!(mlp_mod.verify().is_ok());
    assert_eq!(mlp_mod.tensor_store.len(), 2);
    let mlp_mlir = print_mlir(&mlp_mod);
    assert!(mlp_mlir.contains("dense_resource<"));
    assert!(mlp_mlir.contains("stablehlo.dot_general"));
    assert!(mlp_mlir.contains("stablehlo.maximum"));
    assert!(parse_mlir(&mlp_mlir).is_ok());

    // 2. CNN (Conv + BatchNormalization + Relu)
    let cnn_bytes = build_cnn_onnx_bytes();
    let cnn_mod = import_onnx_bytes(&cnn_bytes).expect("import binary CNN");
    assert!(cnn_mod.verify().is_ok());
    assert_eq!(cnn_mod.tensor_store.len(), 6);
    let cnn_mlir = print_mlir(&cnn_mod);
    assert!(cnn_mlir.contains("stablehlo.convolution"));
    assert!(cnn_mlir.contains("tensor<1x4x6x6xf32>"));
    assert!(cnn_mlir.contains("stablehlo.rsqrt"));
    assert!(parse_mlir(&cnn_mlir).is_ok());

    // 3. Transformer block (LayerNorm, Cast, Split, Gelu, Erf, Shape, Constant,
    //    ConstantOfShape, Expand, Range, QuantizeLinear, DequantizeLinear, multi-output)
    let tx_bytes = build_transformer_onnx_bytes();
    let tx_mod = import_onnx_bytes(&tx_bytes).expect("import binary Transformer");
    assert!(tx_mod.verify().is_ok());
    assert!(tx_mod.tensor_store.len() >= 8);
    let tx_mlir = print_mlir(&tx_mod);
    assert!(tx_mlir.contains("stablehlo.convert"));
    assert!(tx_mlir.contains("stablehlo.slice"));
    assert!(tx_mlir.contains("chlo.erf"));
    assert!(tx_mlir.contains("stablehlo.iota"));
    assert!(tx_mlir.contains("tensor<2x8xf16>"));
    assert!(tx_mlir.contains("tensor<2x4xi8>"));
    assert!(parse_mlir(&tx_mlir).is_ok());
}

#[test]
fn test_binary_onnx_mixed_precision_dtypes_and_translator_chain() {
    // Mixed-precision model with f16 weights, bf16 bias, and i64 index tensor
    let f16_raw: Vec<u8> = [0x3c00u16, 0x4000, 0x3c00, 0x4000]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let bf16_raw: Vec<u8> = [0x3f80u16, 0x4000]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let w_f16 = enc_tensor_raw("w_f16", 10, &[2, 2], &f16_raw);
    let b_bf16 = enc_tensor_raw("b_bf16", 16, &[2], &bf16_raw);
    let n_mm = enc_node("MatMul", "mm0", &["x", "w_f16"], &["h0"], &[]);
    let n_cast = enc_node("Cast", "c0", &["h0"], &["h1"], &[enc_attr_i64("to", 16)]);
    let n_add = enc_node("Add", "a0", &["h1", "b_bf16"], &["y"], &[]);
    let bytes = enc_model(
        "mixed_prec",
        &[enc_value_info("x", 10, &[2, 2])],
        &[enc_value_info("y", 16, &[2, 2])],
        &[w_f16, b_bf16],
        &[n_mm, n_cast, n_add],
    );

    let mut chain = TranslatorChain::new().then(OnnxBinaryImportTranslator::default());
    let module = chain
        .execute(Payload::Bytes(bytes))
        .expect("TranslatorChain binary ONNX")
        .into_ir()
        .expect("IR payload");
    assert!(module.verify().is_ok());

    let w_entry = module.tensor_store.get("w_f16").expect("w_f16 entry");
    assert_eq!(w_entry.ty.dtype, DType::F16);
    assert_eq!(w_entry.backing, TensorBacking::InMemory(f16_raw));

    let b_entry = module.tensor_store.get("b_bf16").expect("b_bf16 entry");
    assert_eq!(b_entry.ty.dtype, DType::BF16);
    assert_eq!(b_entry.backing, TensorBacking::InMemory(bf16_raw));
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_import_binary_onnx_and_save_weights_and_legacy_json() {
    let tmp_dir =
        std::env::temp_dir().join(format!("castforge_onnx_bin_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. CLI import MLP with --save-weights
    let mlp_path = tmp_dir.join("mlp.onnx");
    let weights_path = tmp_dir.join("mlp_weights.safetensors");
    std::fs::write(&mlp_path, build_mlp_onnx_bytes()).expect("write mlp.onnx");
    let out = Command::new(bin)
        .args([
            "import",
            mlp_path.to_str().expect("path"),
            "--save-weights",
            weights_path.to_str().expect("weights path"),
        ])
        .output()
        .expect("run castforge import mlp.onnx");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mlir_out = String::from_utf8_lossy(&out.stdout);
    assert!(mlir_out.contains("stablehlo.dot_general"));
    assert!(parse_mlir(&mlir_out).is_ok());
    let st_bytes = std::fs::read(&weights_path).expect("read safetensors");
    let loaded_store = TensorStore::from_safetensors_bytes(&st_bytes).expect("parse safetensors");
    assert_eq!(loaded_store.len(), 2);

    // 2. CLI import CNN and Transformer
    let cnn_path = tmp_dir.join("cnn.onnx");
    std::fs::write(&cnn_path, build_cnn_onnx_bytes()).expect("write cnn.onnx");
    let cnn_out = Command::new(bin)
        .args(["import", cnn_path.to_str().expect("path")])
        .output()
        .expect("run castforge import cnn.onnx");
    assert!(
        cnn_out.status.success(),
        "cnn stderr: {}",
        String::from_utf8_lossy(&cnn_out.stderr)
    );
    assert!(String::from_utf8_lossy(&cnn_out.stdout).contains("stablehlo.convolution"));

    let tx_path = tmp_dir.join("transformer.onnx");
    std::fs::write(&tx_path, build_transformer_onnx_bytes()).expect("write transformer.onnx");
    let tx_out = Command::new(bin)
        .args(["import", tx_path.to_str().expect("path")])
        .output()
        .expect("run castforge import transformer.onnx");
    assert!(
        tx_out.status.success(),
        "tx stderr: {}",
        String::from_utf8_lossy(&tx_out.stderr)
    );
    let tx_mlir = String::from_utf8_lossy(&tx_out.stdout);
    assert!(tx_mlir.contains("stablehlo.convert"));
    assert!(tx_mlir.contains("stablehlo.slice"));

    // 3. Legacy ONNX-JSON file auto-detected by import_onnx_file
    let json_path = tmp_dir.join("legacy.onnx");
    let legacy_json = r#"{
      "name": "legacy_json",
      "inputs": [{ "name": "x", "shape": [2, 2], "dtype": "f32" }],
      "initializers": [],
      "nodes": [{ "op_type": "Relu", "inputs": ["x"], "outputs": ["y"], "output_shape": [2, 2] }],
      "outputs": [{ "name": "y", "shape": [2, 2], "dtype": "f32" }]
    }"#;
    std::fs::write(&json_path, legacy_json).expect("write legacy.onnx");
    let legacy_mod = import_onnx_file(&json_path).expect("auto-detect ONNX-JSON");
    assert!(print_mlir(&legacy_mod).contains("module @legacy_json"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_import_onnx_file_auto_detects_binary_and_legacy_json() {
    let tmp_dir =
        std::env::temp_dir().join(format!("castforge_onnx_autodetect_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");

    let mlp_path = tmp_dir.join("mlp.onnx");
    std::fs::write(&mlp_path, build_mlp_onnx_bytes()).expect("write mlp.onnx");
    let bin_mod = import_onnx_file(&mlp_path).expect("auto-detect binary ONNX");
    assert!(print_mlir(&bin_mod).contains("stablehlo.dot_general"));

    let json_path = tmp_dir.join("legacy.onnx");
    let legacy_json = r#"{
      "name": "legacy_json",
      "inputs": [{ "name": "x", "shape": [2, 2], "dtype": "f32" }],
      "initializers": [],
      "nodes": [{ "op_type": "Relu", "inputs": ["x"], "outputs": ["y"], "output_shape": [2, 2] }],
      "outputs": [{ "name": "y", "shape": [2, 2], "dtype": "f32" }]
    }"#;
    std::fs::write(&json_path, legacy_json).expect("write legacy.onnx");
    let legacy_mod = import_onnx_file(&json_path).expect("auto-detect ONNX-JSON");
    assert!(print_mlir(&legacy_mod).contains("module @legacy_json"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_binary_onnx_error_reporting() {
    // Unsupported operator names the offending op_type
    let bad_op_node = enc_node("CustomUnsupportedOp", "bad0", &["x"], &["y"], &[]);
    let bad_op_bytes = enc_model(
        "bad_op",
        &[enc_value_info("x", 1, &[2, 2])],
        &[enc_value_info("y", 1, &[2, 2])],
        &[],
        &[bad_op_node],
    );
    let err = import_onnx_bytes(&bad_op_bytes).expect_err("unsupported op must fail");
    assert!(
        err.to_string().contains("CustomUnsupportedOp"),
        "expected op_type in error, got: {err}"
    );

    // Malformed / truncated bytes return error instead of panicking
    assert!(import_onnx_bytes(&[0x3a, 0xff, 0xff, 0x01]).is_err());
    assert!(import_onnx_bytes(&[]).is_err());
}

#[test]
fn test_binary_onnx_hardening_softmax_gemm_and_rejections() {
    // 1. Softmax subtracts axis max so large logits do not overflow to NaN
    let sm_node = enc_node(
        "Softmax",
        "sm0",
        &["x"],
        &["y"],
        &[enc_attr_i64("axis", -1)],
    );
    let sm_bytes = enc_model(
        "sm_stable",
        &[enc_value_info("x", 1, &[1, 3])],
        &[enc_value_info("y", 1, &[1, 3])],
        &[],
        &[sm_node],
    );
    let sm_mod = import_onnx_bytes(&sm_bytes).expect("import softmax");
    assert!(sm_mod.verify_strict().is_ok());
    let sm_out = castforge::codegen::evaluate_module(&sm_mod, &[vec![1000.0, 1001.0, 1000.0]])
        .expect("eval softmax");
    assert!(sm_out[0].iter().all(|v| v.is_finite()));
    let sum: f32 = sm_out[0].iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "expected sum ~1.0, got {sum}");
    assert!(sm_out[0][1] > sm_out[0][0]);

    // 2. Gemm honors alpha and beta
    let w = enc_tensor_f32("w", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let b = enc_tensor_f32("b", &[2], &[10.0, 20.0]);
    let gemm_node = enc_node(
        "Gemm",
        "g0",
        &["x", "w", "b"],
        &["y"],
        &[enc_attr_f32("alpha", 2.0), enc_attr_f32("beta", 0.5)],
    );
    let gemm_bytes = enc_model(
        "gemm_ab",
        &[enc_value_info("x", 1, &[1, 2])],
        &[enc_value_info("y", 1, &[1, 2])],
        &[w, b],
        &[gemm_node],
    );
    let gemm_mod = import_onnx_bytes(&gemm_bytes).expect("import gemm");
    let gemm_out =
        castforge::codegen::evaluate_module(&gemm_mod, &[vec![3.0, 4.0]]).expect("eval gemm");
    assert!(
        (gemm_out[0][0] - 11.0).abs() < 1e-5,
        "got {:?}",
        gemm_out[0]
    );
    assert!(
        (gemm_out[0][1] - 18.0).abs() < 1e-5,
        "got {:?}",
        gemm_out[0]
    );

    // 3. Slice negative step rejected explicitly
    let starts = enc_tensor_i64("starts", &[1], &[3]);
    let ends = enc_tensor_i64("ends", &[1], &[0]);
    let axes = enc_tensor_i64("axes", &[1], &[0]);
    let steps = enc_tensor_i64("steps", &[1], &[-1]);
    let slice_node = enc_node(
        "Slice",
        "sl0",
        &["x", "starts", "ends", "axes", "steps"],
        &["y"],
        &[],
    );
    let slice_bytes = enc_model(
        "slice_neg_step",
        &[enc_value_info("x", 1, &[4])],
        &[enc_value_info("y", 1, &[3])],
        &[starts, ends, axes, steps],
        &[slice_node],
    );
    let err = import_onnx_bytes(&slice_bytes).expect_err("negative slice step must fail");
    assert!(err.to_string().contains("non-positive step"));

    // 4. Conv group > 1 succeeds when channels match, and rejects mismatched group/channels
    let cw = enc_tensor_f32("cw", &[4, 2, 3, 3], &[0.1; 72]);
    let conv_node = enc_node(
        "Conv",
        "c0",
        &["x", "cw"],
        &["y"],
        &[enc_attr_i64("group", 2)],
    );
    let conv_bytes = enc_model(
        "conv_grouped",
        &[enc_value_info("x", 1, &[1, 4, 5, 5])],
        &[enc_value_info("y", 1, &[1, 4, 3, 3])],
        std::slice::from_ref(&cw),
        &[conv_node],
    );
    let conv_mod = import_onnx_bytes(&conv_bytes).expect("grouped conv must succeed");
    assert!(conv_mod.verify_strict().is_ok());

    let bad_conv_node = enc_node(
        "Conv",
        "c_bad",
        &["x", "cw"],
        &["y"],
        &[enc_attr_i64("group", 3)],
    );
    let bad_conv_bytes = enc_model(
        "conv_bad_group",
        &[enc_value_info("x", 1, &[1, 4, 5, 5])],
        &[enc_value_info("y", 1, &[1, 4, 3, 3])],
        &[cw],
        &[bad_conv_node],
    );
    let err = import_onnx_bytes(&bad_conv_bytes).expect_err("mismatched group must fail");
    assert!(err.to_string().contains("group"));

    // 5. Expand rank shrink rejected explicitly (dynamic shape falls back to output hint [4])
    let exp_node = enc_node("Expand", "e0", &["x", "sh"], &["y"], &[]);
    let exp_bytes = enc_model(
        "exp_shrink",
        &[
            enc_value_info("x", 1, &[2, 4]),
            enc_value_info("sh", 7, &[1]),
        ],
        &[enc_value_info("y", 1, &[4])],
        &[],
        &[exp_node],
    );
    let err = import_onnx_bytes(&exp_bytes).expect_err("expand rank shrink must fail");
    assert!(err.to_string().contains("cannot shrink rank"));
}

#[test]
fn test_binary_onnx_slice_rank_and_axes_validation() {
    // 1. 0-D scalar Slice with starts=[0], ends=[1] returns an error instead of panicking
    let scalar_slice_attrs = enc_node(
        "Slice",
        "sl_scalar_attrs",
        &["x"],
        &["y"],
        &[enc_attr_ints("starts", &[0]), enc_attr_ints("ends", &[1])],
    );
    let scalar_slice_bytes = enc_model(
        "scalar_slice",
        &[enc_value_info("x", 1, &[])],
        &[enc_value_info("y", 1, &[])],
        &[],
        &[scalar_slice_attrs],
    );
    let err = import_onnx_bytes(&scalar_slice_bytes)
        .expect_err("0-D scalar Slice with starts/ends must fail cleanly");
    assert!(
        err.to_string().contains("0-D scalar tensor"),
        "expected 0-D scalar error, got: {err}"
    );

    // 2. 0-D scalar Slice with non-empty axes attribute also returns an error
    let scalar_axes_only = enc_node(
        "Slice",
        "sl_scalar_axes",
        &["x"],
        &["y"],
        &[enc_attr_ints("axes", &[0])],
    );
    let scalar_axes_bytes = enc_model(
        "scalar_slice_axes",
        &[enc_value_info("x", 1, &[])],
        &[enc_value_info("y", 1, &[])],
        &[],
        &[scalar_axes_only],
    );
    let err = import_onnx_bytes(&scalar_axes_bytes)
        .expect_err("0-D scalar Slice with axes must fail cleanly");
    assert!(
        err.to_string().contains("0-D scalar tensor"),
        "expected 0-D scalar error, got: {err}"
    );

    // 3. 0-D scalar Slice with empty slice attributes lowers cleanly as a no-op
    let scalar_empty_slice = enc_node("Slice", "sl_scalar_empty", &["x"], &["y"], &[]);
    let scalar_empty_bytes = enc_model(
        "scalar_slice_empty",
        &[enc_value_info("x", 1, &[])],
        &[enc_value_info("y", 1, &[])],
        &[],
        &[scalar_empty_slice],
    );
    let scalar_mod =
        import_onnx_bytes(&scalar_empty_bytes).expect("0-D Slice with empty attrs should succeed");
    assert!(scalar_mod.verify_strict().is_ok());
    let mlir = print_mlir(&scalar_mod);
    assert!(
        mlir.contains("stablehlo.slice"),
        "expected stablehlo.slice in MLIR:\n{mlir}"
    );

    // 4. Out-of-range axes on 1-D input (positive, negative, and i64::MIN overflow edge case)
    for bad_axis in [1_i64, -2_i64, i64::MIN, i64::MAX] {
        let starts = enc_tensor_i64("starts", &[1], &[0]);
        let ends = enc_tensor_i64("ends", &[1], &[2]);
        let axes = enc_tensor_i64("axes", &[1], &[bad_axis]);
        let node = enc_node(
            "Slice",
            "sl_oob",
            &["x", "starts", "ends", "axes"],
            &["y"],
            &[],
        );
        let bytes = enc_model(
            "slice_oob_axis",
            &[enc_value_info("x", 1, &[4])],
            &[enc_value_info("y", 1, &[2])],
            &[starts, ends, axes],
            &[node],
        );
        let err =
            import_onnx_bytes(&bytes).expect_err("out-of-range Slice axis must return an error");
        assert!(
            err.to_string().contains("out of bounds for rank 1"),
            "expected out-of-bounds axis error for axis={bad_axis}, got: {err}"
        );
    }

    // 5. Valid 1-D Slice with negative axis (-1) continues to lower and evaluate identically
    let starts = enc_tensor_i64("starts", &[1], &[1]);
    let ends = enc_tensor_i64("ends", &[1], &[3]);
    let axes = enc_tensor_i64("axes", &[1], &[-1]);
    let valid_node = enc_node(
        "Slice",
        "sl_valid",
        &["x", "starts", "ends", "axes"],
        &["y"],
        &[],
    );
    let valid_bytes = enc_model(
        "slice_valid_neg_axis",
        &[enc_value_info("x", 1, &[4])],
        &[enc_value_info("y", 1, &[2])],
        &[starts, ends, axes],
        &[valid_node],
    );
    let valid_mod = import_onnx_bytes(&valid_bytes).expect("valid 1-D Slice must succeed");
    assert!(valid_mod.verify_strict().is_ok());
    let out = castforge::codegen::evaluate_module(&valid_mod, &[vec![10.0, 20.0, 30.0, 40.0]])
        .expect("evaluate valid Slice");
    assert_eq!(out[0], vec![20.0, 30.0]);
}

#[test]
fn test_onnx_external_data_e2e_file_import_eval_and_cli() {
    let dir = std::env::temp_dir().join(format!("castforge_e2e_onnx_ext_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Pack weights at non-zero offset inside sidecar
    let mut sidecar = vec![0u8; 32];
    for v in [2.0_f32, 0.0, 0.0, 3.0] {
        sidecar.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join("model.onnx_data"), &sidecar).expect("write sidecar");

    let mut ext_w = Vec::new();
    pb_i64(&mut ext_w, 1, 2);
    pb_i64(&mut ext_w, 1, 2);
    pb_i64(&mut ext_w, 2, 1); // F32
    pb_str(&mut ext_w, 8, "w_ext");
    for (k, v) in [
        ("location", "model.onnx_data"),
        ("offset", "32"),
        ("length", "16"),
    ] {
        let mut kv = Vec::new();
        pb_str(&mut kv, 1, k);
        pb_str(&mut kv, 2, v);
        pb_bytes(&mut ext_w, 13, &kv);
    }
    pb_i64(&mut ext_w, 14, 1); // EXTERNAL

    let mm = enc_node("MatMul", "mm0", &["x", "w_ext"], &["y"], &[]);
    let model_bytes = enc_model(
        "e2e_ext_model",
        &[enc_value_info("x", 1, &[1, 2])],
        &[enc_value_info("y", 1, &[1, 2])],
        &[ext_w],
        &[mm],
    );
    let onnx_path = dir.join("model.onnx");
    std::fs::write(&onnx_path, &model_bytes).expect("write onnx file");

    let module = import_onnx_file(&onnx_path).expect("import external onnx");
    assert_eq!(module.tensor_store.materialized_bytes(), 0);
    let entry = module.tensor_store.get("w_ext").expect("w_ext entry");
    assert!(matches!(entry.backing, TensorBacking::ExternalFile { .. }));

    // Evaluate end-to-end: [5, 7] * [[2, 0], [0, 3]] = [10, 21]
    let out = castforge::codegen::evaluate_module(&module, &[vec![5.0, 7.0]]).expect("eval");
    assert!((out[0][0] - 10.0).abs() < 1e-5, "got {:?}", out[0]);
    assert!((out[0][1] - 21.0).abs() < 1e-5, "got {:?}", out[0]);

    #[cfg(feature = "cli")]
    {
        let bin = env!("CARGO_BIN_EXE_castforge");
        let out_mlir = dir.join("out.mlir");
        let status = Command::new(bin)
            .args([
                "import",
                onnx_path.to_str().expect("utf8 path"),
                "-o",
                out_mlir.to_str().expect("utf8 path"),
            ])
            .status()
            .expect("run castforge import");
        assert!(status.success(), "castforge import failed");
        let mlir_str = std::fs::read_to_string(&out_mlir).expect("read out.mlir");
        assert!(mlir_str.contains("w_ext"));

        let inspect_out = Command::new(bin)
            .args(["inspect", onnx_path.to_str().expect("utf8 path")])
            .output()
            .expect("run castforge inspect");
        assert!(
            inspect_out.status.success(),
            "castforge inspect failed: {}",
            String::from_utf8_lossy(&inspect_out.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_export_onnx_bytes_roundtrip_and_validation() {
    // 1. Round-trip an imported binary MLP through export_onnx_bytes -> import_onnx_bytes
    let orig_bytes = build_mlp_onnx_bytes();
    let orig_mod = import_onnx_bytes(&orig_bytes).expect("import mlp");
    let exported_bytes = export_onnx_bytes(&orig_mod).expect("export mlp binary onnx");
    assert!(!exported_bytes.is_empty());
    assert!(
        !exported_bytes.starts_with(b"{"),
        "export_onnx_bytes must emit binary protobuf, not JSON"
    );
    let roundtrip_mod = import_onnx_bytes(&exported_bytes).expect("re-import exported mlp");
    assert!(roundtrip_mod.verify_strict().is_ok());
    let rt_mlir = print_mlir(&roundtrip_mod);
    assert!(rt_mlir.contains("stablehlo.dot_general"));
    assert!(rt_mlir.contains("stablehlo.maximum"));

    // 2. Round-trip multi-dtype (f16, bf16, f32) + Cast + Transpose + Reshape + Slice + Reduce
    let mlir_src = "\
module @multi_op_onnx {\n\
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x2xf16> {\n\
    %w = stablehlo.constant dense<0.5> : tensor<4x4xf32>\n\
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] \
: (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>\n\
    %t = stablehlo.transpose %mm, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>\n\
    %r = stablehlo.reshape %t : (tensor<4x2xf32>) -> tensor<2x4xf32>\n\
    %s = stablehlo.slice %r {start_indices = [0, 0], limit_indices = [2, 2], strides = [1, 1]} \
: (tensor<2x4xf32>) -> tensor<2x2xf32>\n\
    %y = stablehlo.convert %s : (tensor<2x2xf32>) -> tensor<2x2xf16>\n\
    func.return %y : tensor<2x2xf16>\n\
  }\n\
}\n";
    let mut chain = TranslatorChain::new()
        .then(MlirParseTranslator)
        .then(OnnxBinaryExportTranslator)
        .then(OnnxBinaryImportTranslator::default());
    let rt = chain
        .execute(Payload::Text(mlir_src.to_string()))
        .expect("TranslatorChain MLIR -> ONNX bytes -> IR")
        .into_ir()
        .expect("IR payload");
    assert!(rt.verify_strict().is_ok());
    let printed = print_mlir(&rt);
    assert!(printed.contains("stablehlo.convert"));
    assert!(printed.contains("stablehlo.transpose"));
    assert!(printed.contains("stablehlo.slice"));

    // 3. Explicit rejection of unsupported ops
    let bad_op_mlir = r#"
module @bad_op {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %y = "castforge.custom_unknown"(%x) : (tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#;
    let bad_op_mod = parse_mlir(bad_op_mlir).expect("parse bad op");
    let err = export_onnx_bytes(&bad_op_mod).expect_err("unsupported op must fail");
    assert!(
        err.to_string().contains("castforge.custom_unknown"),
        "expected offending op in error: {err}"
    );

    // 4. Explicit rejection of unsupported dtype (!quant.uniform)
    let bad_dtype_mlir = r#"
module @bad_dtype {
  func.func @f(%x: tensor<2x!quant.uniform<i8:f32, 1.0>>) -> tensor<2x!quant.uniform<i8:f32, 1.0>> {
    %y = stablehlo.add %x, %x : tensor<2x!quant.uniform<i8:f32, 1.0>>
    func.return %y : tensor<2x!quant.uniform<i8:f32, 1.0>>
  }
}
"#;
    let bad_dtype_mod = parse_mlir(bad_dtype_mlir).expect("parse bad dtype");
    let err = export_onnx_bytes(&bad_dtype_mod).expect_err("quant.uniform dtype must fail");
    assert!(
        err.to_string().contains("quant.uniform"),
        "expected dtype in error: {err}"
    );

    // 5. Explicit rejection of missing TensorStore entry
    let missing_tensor_mlir = r#"
module @missing_weight {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %w = stablehlo.constant dense_resource<missing_w> : tensor<2x2xf32>
    %y = stablehlo.add %x, %w : tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#;
    let missing_mod = parse_mlir(missing_tensor_mlir).expect("parse missing weight");
    let err = export_onnx_bytes(&missing_mod).expect_err("missing tensor must fail");
    assert!(
        err.to_string().contains("missing_w"),
        "expected tensor name in error: {err}"
    );

    // 6. export_onnx_binary_file writes binary file readable by import_onnx_file
    let tmp_dir = std::env::temp_dir().join(format!("castforge_onnx_exp_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let out_file = tmp_dir.join("exported.onnx");
    export_onnx_binary_file(&orig_mod, &out_file).expect("write binary onnx file");
    let file_bytes = std::fs::read(&out_file).expect("read exported.onnx");
    assert!(!file_bytes.starts_with(b"{"));
    let reloaded = import_onnx_file(&out_file).expect("reload exported.onnx");
    assert!(reloaded.verify_strict().is_ok());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_binary_onnx_chain_export_and_list_targets() {
    let tmp_dir =
        std::env::temp_dir().join(format!("castforge_onnx_cli_rt_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. castforge chain model.onnx -s "import-onnx-bytes | print-mlir" succeeds
    let mlp_path = tmp_dir.join("mlp.onnx");
    std::fs::write(&mlp_path, build_mlp_onnx_bytes()).expect("write mlp.onnx");
    let chain_ok = Command::new(bin)
        .args([
            "chain",
            mlp_path.to_str().expect("path"),
            "-s",
            "import-onnx-bytes | print-mlir",
        ])
        .output()
        .expect("run castforge chain import-onnx-bytes");
    assert!(
        chain_ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&chain_ok.stderr)
    );
    let mlir_out = String::from_utf8_lossy(&chain_ok.stdout);
    assert!(mlir_out.contains("stablehlo.dot_general"));
    assert!(parse_mlir(&mlir_out).is_ok());

    // 2. Unknown option on import-onnx-bytes returns an error
    let chain_bad = Command::new(bin)
        .args([
            "chain",
            mlp_path.to_str().expect("path"),
            "-s",
            "import-onnx-bytes(bogus=1) | print-mlir",
        ])
        .output()
        .expect("run castforge chain with bogus option");
    assert!(!chain_bad.status.success());
    let bad_stderr = String::from_utf8_lossy(&chain_bad.stderr);
    assert!(
        bad_stderr.contains("bogus") || bad_stderr.contains("Unknown option"),
        "expected unknown option error, got: {bad_stderr}"
    );

    // 3. castforge export input.mlir -o out.onnx writes binary protobuf (not JSON)
    let input_mlir = tmp_dir.join("input.mlir");
    std::fs::write(
        &input_mlir,
        "module @exp_test {\n  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n    \
         %w = stablehlo.constant dense<2.0> : tensor<2x2xf32>\n    \
         %y = stablehlo.add %x, %w : tensor<2x2xf32>\n    \
         func.return %y : tensor<2x2xf32>\n  }\n}\n",
    )
    .expect("write input.mlir");

    let out_onnx = tmp_dir.join("out.onnx");
    let exp_bin = Command::new(bin)
        .args([
            "export",
            input_mlir.to_str().expect("in"),
            "-o",
            out_onnx.to_str().expect("out"),
        ])
        .output()
        .expect("run castforge export out.onnx");
    assert!(
        exp_bin.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&exp_bin.stderr)
    );
    let out_onnx_bytes = std::fs::read(&out_onnx).expect("read out.onnx");
    assert!(!out_onnx_bytes.starts_with(b"{"));
    assert!(import_onnx_bytes(&out_onnx_bytes).is_ok());

    // 4. castforge export input.mlir -o out.onnx.json and --format onnx-json write JSON
    let out_json = tmp_dir.join("out.onnx.json");
    let exp_json = Command::new(bin)
        .args([
            "export",
            input_mlir.to_str().expect("in"),
            "-o",
            out_json.to_str().expect("out"),
        ])
        .output()
        .expect("run castforge export out.onnx.json");
    assert!(
        exp_json.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&exp_json.stderr)
    );
    let json_text = std::fs::read_to_string(&out_json).expect("read out.onnx.json");
    assert!(json_text.trim_start().starts_with('{'));
    assert!(import_onnx_file(&out_json).is_ok());

    let out_fmt_json = tmp_dir.join("custom_ext.model");
    let exp_fmt_json = Command::new(bin)
        .args([
            "export",
            input_mlir.to_str().expect("in"),
            "--format",
            "onnx-json",
            "-o",
            out_fmt_json.to_str().expect("out"),
        ])
        .output()
        .expect("run castforge export --format onnx-json");
    assert!(
        exp_fmt_json.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&exp_fmt_json.stderr)
    );
    let fmt_json_text = std::fs::read_to_string(&out_fmt_json).expect("read custom_ext.model");
    assert!(fmt_json_text.trim_start().starts_with('{'));

    // 5. castforge chain input.mlir -s "export-onnx-bytes" -o chain_out.onnx emits binary protobuf
    let chain_out = tmp_dir.join("chain_out.onnx");
    let chain_exp = Command::new(bin)
        .args([
            "chain",
            input_mlir.to_str().expect("in"),
            "-s",
            "export-onnx-bytes",
            "-o",
            chain_out.to_str().expect("out"),
        ])
        .output()
        .expect("run castforge chain export-onnx-bytes");
    assert!(
        chain_exp.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&chain_exp.stderr)
    );
    let chain_bytes = std::fs::read(&chain_out).expect("read chain_out.onnx");
    assert!(!chain_bytes.starts_with(b"{"));
    assert!(import_onnx_bytes(&chain_bytes).is_ok());

    // 6. castforge list-targets includes import-onnx-bytes and export-onnx-bytes
    let targets_out = Command::new(bin)
        .args(["list-targets"])
        .output()
        .expect("run castforge list-targets");
    assert!(targets_out.status.success());
    let targets_str = String::from_utf8_lossy(&targets_out.stdout);
    assert!(targets_str.contains("import-onnx-bytes"));
    assert!(targets_str.contains("export-onnx-bytes"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

// ---------------------------------------------------------------------------
// Minimal protobuf v3 wire reader helpers for inspecting exported .onnx bytes
// ---------------------------------------------------------------------------

struct DecodedNode {
    op_type: String,
    domain: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    int_attrs: Vec<(String, i64)>,
    ints_attrs: Vec<(String, Vec<i64>)>,
}

struct DecodedGraph {
    nodes: Vec<DecodedNode>,
    i64_inits: Vec<(String, Vec<i64>)>,
    value_infos: Vec<String>,
}

fn read_varint(buf: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = buf[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return val;
        }
        shift += 7;
    }
}

fn skip_pb_field(buf: &[u8], pos: &mut usize, wire: u64) {
    match wire {
        0 => {
            let _ = read_varint(buf, pos);
        }
        1 => *pos += 8,
        2 => {
            let len = read_varint(buf, pos) as usize;
            *pos += len;
        }
        5 => *pos += 4,
        other => panic!("unexpected wire type {other}"),
    }
}

fn decode_pb_attr(buf: &[u8]) -> (String, Option<i64>, Vec<i64>) {
    let mut pos = 0;
    let mut name = String::new();
    let mut i_val = None;
    let mut ints = Vec::new();
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos);
        let (field, wire) = (tag >> 3, tag & 7);
        match (field, wire) {
            (1, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                name = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
                pos += len;
            }
            (3, 0) => i_val = Some(read_varint(buf, &mut pos) as i64),
            (8, 0) => ints.push(read_varint(buf, &mut pos) as i64),
            (8, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                let end = pos + len;
                while pos < end {
                    ints.push(read_varint(buf, &mut pos) as i64);
                }
            }
            _ => skip_pb_field(buf, &mut pos, wire),
        }
    }
    (name, i_val, ints)
}

fn decode_pb_node(buf: &[u8]) -> DecodedNode {
    let mut pos = 0;
    let mut node = DecodedNode {
        op_type: String::new(),
        domain: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        int_attrs: Vec::new(),
        ints_attrs: Vec::new(),
    };
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos);
        let (field, wire) = (tag >> 3, tag & 7);
        match (field, wire) {
            (1, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                node.inputs
                    .push(String::from_utf8_lossy(&buf[pos..pos + len]).into_owned());
                pos += len;
            }
            (2, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                node.outputs
                    .push(String::from_utf8_lossy(&buf[pos..pos + len]).into_owned());
                pos += len;
            }
            (4, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                node.op_type = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
                pos += len;
            }
            (5, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                let (aname, iv, ivs) = decode_pb_attr(&buf[pos..pos + len]);
                if let Some(v) = iv {
                    node.int_attrs.push((aname.clone(), v));
                }
                if !ivs.is_empty() {
                    node.ints_attrs.push((aname, ivs));
                }
                pos += len;
            }
            (7, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                node.domain = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
                pos += len;
            }
            _ => skip_pb_field(buf, &mut pos, wire),
        }
    }
    node
}

fn decode_pb_i64_tensor(buf: &[u8]) -> Option<(String, Vec<i64>)> {
    let mut pos = 0;
    let mut name = String::new();
    let mut dtype = 0i64;
    let mut raw: &[u8] = &[];
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos);
        let (field, wire) = (tag >> 3, tag & 7);
        match (field, wire) {
            (2, 0) => dtype = read_varint(buf, &mut pos) as i64,
            (8, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                name = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
                pos += len;
            }
            (9, 2) => {
                let len = read_varint(buf, &mut pos) as usize;
                raw = &buf[pos..pos + len];
                pos += len;
            }
            _ => skip_pb_field(buf, &mut pos, wire),
        }
    }
    (dtype == 7).then(|| {
        let vals = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        (name, vals)
    })
}

fn decode_pb_vi_name(buf: &[u8]) -> String {
    let mut pos = 0;
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos);
        let (field, wire) = (tag >> 3, tag & 7);
        if field == 1 && wire == 2 {
            let len = read_varint(buf, &mut pos) as usize;
            return String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
        }
        skip_pb_field(buf, &mut pos, wire);
    }
    String::new()
}

fn decode_exported_graph(model_bytes: &[u8]) -> DecodedGraph {
    let mut pos = 0;
    let mut graph_slice: &[u8] = &[];
    while pos < model_bytes.len() {
        let tag = read_varint(model_bytes, &mut pos);
        let (field, wire) = (tag >> 3, tag & 7);
        if field == 7 && wire == 2 {
            let len = read_varint(model_bytes, &mut pos) as usize;
            graph_slice = &model_bytes[pos..pos + len];
            pos += len;
        } else {
            skip_pb_field(model_bytes, &mut pos, wire);
        }
    }
    let mut gpos = 0;
    let mut out = DecodedGraph {
        nodes: Vec::new(),
        i64_inits: Vec::new(),
        value_infos: Vec::new(),
    };
    while gpos < graph_slice.len() {
        let tag = read_varint(graph_slice, &mut gpos);
        let (field, wire) = (tag >> 3, tag & 7);
        match (field, wire) {
            (1, 2) => {
                let len = read_varint(graph_slice, &mut gpos) as usize;
                out.nodes
                    .push(decode_pb_node(&graph_slice[gpos..gpos + len]));
                gpos += len;
            }
            (5, 2) => {
                let len = read_varint(graph_slice, &mut gpos) as usize;
                if let Some(init) = decode_pb_i64_tensor(&graph_slice[gpos..gpos + len]) {
                    out.i64_inits.push(init);
                }
                gpos += len;
            }
            (13, 2) => {
                let len = read_varint(graph_slice, &mut gpos) as usize;
                out.value_infos
                    .push(decode_pb_vi_name(&graph_slice[gpos..gpos + len]));
                gpos += len;
            }
            _ => skip_pb_field(graph_slice, &mut gpos, wire),
        }
    }
    out
}

#[test]
fn test_export_broadcast_in_dim_standard_ops_roundtrip_and_numerics() {
    // 1. Non-monotonic dims = [2, 0] -> Transpose + Reshape + Expand (no BroadcastInDim)
    let mlir = r#"
module @bc_perm_expand {
  func.func @main(%x: tensor<3x2xf32>) -> tensor<2x2x3xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [2, 0] : (tensor<3x2xf32>) -> tensor<2x2x3xf32>
    func.return %y : tensor<2x2x3xf32>
  }
}
"#;
    let orig_mod = parse_mlir(mlir).expect("parse bc_perm_expand");
    let bytes = export_onnx_bytes(&orig_mod).expect("export bc_perm_expand");
    let graph = decode_exported_graph(&bytes);
    let ops: Vec<&str> = graph.nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(ops, vec!["Transpose", "Reshape", "Expand"]);
    assert!(graph.nodes.iter().all(|n| n.domain.is_empty()));
    assert!(graph.nodes.iter().all(|n| n.op_type != "BroadcastInDim"));
    assert_eq!(
        graph.nodes[0].ints_attrs,
        vec![("perm".to_string(), vec![1, 0])]
    );
    let reshape_shape = graph
        .i64_inits
        .iter()
        .find(|(k, _)| k == &graph.nodes[1].inputs[1])
        .expect("reshape shape init");
    assert_eq!(reshape_shape.1, vec![2, 1, 3]);
    let expand_shape = graph
        .i64_inits
        .iter()
        .find(|(k, _)| k == &graph.nodes[2].inputs[1])
        .expect("expand shape init");
    assert_eq!(expand_shape.1, vec![2, 2, 3]);

    // Roundtrip and verify exact numerical equivalence
    let rt_mod = import_onnx_bytes(&bytes).expect("re-import bc_perm_expand");
    assert!(rt_mod.verify_strict().is_ok());
    let input = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let orig_out = castforge::codegen::evaluate_module(&orig_mod, std::slice::from_ref(&input))
        .expect("eval orig");
    let rt_out = castforge::codegen::evaluate_module(&rt_mod, &[input]).expect("eval roundtrip");
    assert_eq!(orig_out[0], rt_out[0]);

    // 2. Right-aligned broadcast dims = [1] -> Expand only
    let right_mlir = r#"
module @bc_right {
  func.func @main(%x: tensor<4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let right_bytes = export_onnx_bytes(&parse_mlir(right_mlir).expect("parse")).expect("export");
    let right_graph = decode_exported_graph(&right_bytes);
    let right_ops: Vec<&str> = right_graph
        .nodes
        .iter()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(right_ops, vec!["Expand"]);
    assert!(import_onnx_bytes(&right_bytes).is_ok());

    // 3. Non-right-aligned dims = [0] -> Reshape + Expand
    let left_mlir = r#"
module @bc_left {
  func.func @main(%x: tensor<2xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<2xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let left_bytes = export_onnx_bytes(&parse_mlir(left_mlir).expect("parse")).expect("export");
    let left_graph = decode_exported_graph(&left_bytes);
    let left_ops: Vec<&str> = left_graph
        .nodes
        .iter()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(left_ops, vec!["Reshape", "Expand"]);
    assert!(import_onnx_bytes(&left_bytes).is_ok());

    // 4. Identity broadcast dims = [0, 1] -> Identity
    let id_mlir = r#"
module @bc_id {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let id_bytes = export_onnx_bytes(&parse_mlir(id_mlir).expect("parse")).expect("export");
    let id_graph = decode_exported_graph(&id_bytes);
    let id_ops: Vec<&str> = id_graph.nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(id_ops, vec!["Identity"]);
    assert!(import_onnx_bytes(&id_bytes).is_ok());

    // 5. Dynamic output shape rejected explicitly
    let dyn_mlir = r#"
module @bc_dyn {
  func.func @main(%x: tensor<4xf32>) -> tensor<?x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<4xf32>) -> tensor<?x4xf32>
    func.return %y : tensor<?x4xf32>
  }
}
"#;
    let err = export_onnx_bytes(&parse_mlir(dyn_mlir).expect("parse"))
        .expect_err("dynamic broadcast_in_dim must fail");
    assert!(err.to_string().contains("dynamic output shape"));
}

#[test]
fn test_export_rsqrt_sqrt_reciprocal_roundtrip_and_numerics() {
    let mlir = r#"
module @rsqrt_rt {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = stablehlo.rsqrt %x : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let orig_mod = parse_mlir(mlir).expect("parse rsqrt");
    let bytes = export_onnx_bytes(&orig_mod).expect("export rsqrt");
    let graph = decode_exported_graph(&bytes);
    let ops: Vec<&str> = graph.nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(ops, vec!["Sqrt", "Reciprocal"]);
    assert!(graph.nodes.iter().all(|n| n.op_type != "Rsqrt"));
    let sqrt_out = &graph.nodes[0].outputs[0];
    assert_eq!(&graph.nodes[1].inputs[0], sqrt_out);
    assert!(graph.value_infos.contains(sqrt_out));

    let rt_mod = import_onnx_bytes(&bytes).expect("import Sqrt + Reciprocal");
    assert!(rt_mod.verify_strict().is_ok());
    let input = vec![1.0_f32, 4.0, 9.0, 16.0];
    let orig_out = castforge::codegen::evaluate_module(&orig_mod, std::slice::from_ref(&input))
        .expect("eval orig rsqrt");
    let rt_out =
        castforge::codegen::evaluate_module(&rt_mod, &[input]).expect("eval roundtrip rsqrt");
    for (a, b) in orig_out[0].iter().zip(rt_out[0].iter()) {
        assert!((a - b).abs() < 1e-6, "mismatch: {a} vs {b}");
    }
}

#[test]
fn test_export_conv_padding_group_dilations_roundtrip_and_errors() {
    // 1. Asymmetric padding [1, 2, 3, 4] -> ONNX pads [1, 3, 2, 4] and roundtrips back
    let asym_mlir = r#"
module @conv_asym {
  func.func @main(%x: tensor<1x1x4x4xf32>, %w: tensor<1x1x3x3xf32>) -> tensor<1x1x5x9xf32> {
    %y = stablehlo.convolution %x, %w {window_strides = [1, 1], padding = [1, 2, 3, 4]}
      : (tensor<1x1x4x4xf32>, tensor<1x1x3x3xf32>) -> tensor<1x1x5x9xf32>
    func.return %y : tensor<1x1x5x9xf32>
  }
}
"#;
    let asym_mod = parse_mlir(asym_mlir).expect("parse asym conv");
    let asym_bytes = export_onnx_bytes(&asym_mod).expect("export asym conv");
    let asym_graph = decode_exported_graph(&asym_bytes);
    assert_eq!(asym_graph.nodes.len(), 1);
    assert_eq!(asym_graph.nodes[0].op_type, "Conv");
    let pads_attr = asym_graph.nodes[0]
        .ints_attrs
        .iter()
        .find(|(k, _)| k == "pads")
        .expect("pads attr");
    assert_eq!(pads_attr.1, vec![1, 3, 2, 4]);

    // Re-importing ONNX pads [1, 3, 2, 4] restores StableHLO per-axis padding [1, 2, 3, 4]
    let rt_mod = import_onnx_bytes(&asym_bytes).expect("re-import asym conv");
    assert!(rt_mod.verify_strict().is_ok());
    let rt_mlir = print_mlir(&rt_mod);
    assert!(
        rt_mlir.contains("padding = array<i64: 1, 2, 3, 4>"),
        "expected per-axis padding [1, 2, 3, 4] in roundtrip MLIR:\n{rt_mlir}"
    );

    // 2. Grouped + dilated convolution exports group and dilations
    let gd_mlir = r#"
module @conv_gd {
  func.func @main(%x: tensor<1x4x6x6xf32>, %w: tensor<4x2x3x3xf32>) -> tensor<1x4x5x9xf32> {
    %y = stablehlo.convolution(%x, %w)
      window = {stride = [1, 1], pad = [[1, 2], [3, 4]], rhs_dilate = [2, 3]}
      {feature_group_count = 2 : i64}
      : (tensor<1x4x6x6xf32>, tensor<4x2x3x3xf32>) -> tensor<1x4x5x9xf32>
    func.return %y : tensor<1x4x5x9xf32>
  }
}
"#;
    let gd_bytes = export_onnx_bytes(&parse_mlir(gd_mlir).expect("parse gd")).expect("export gd");
    let gd_graph = decode_exported_graph(&gd_bytes);
    assert_eq!(
        gd_graph.nodes[0]
            .int_attrs
            .iter()
            .find(|(k, _)| k == "group"),
        Some(&("group".to_string(), 2))
    );
    assert_eq!(
        gd_graph.nodes[0]
            .ints_attrs
            .iter()
            .find(|(k, _)| k == "dilations"),
        Some(&("dilations".to_string(), vec![2, 3]))
    );
    assert_eq!(
        gd_graph.nodes[0]
            .ints_attrs
            .iter()
            .find(|(k, _)| k == "pads"),
        Some(&("pads".to_string(), vec![1, 3, 2, 4]))
    );

    // 3. Unsupported lhs_dilation > 1 and batch_group_count > 1 return errors
    let bad_lhs = r#"
module @conv_bad_lhs {
  func.func @main(%x: tensor<1x2x4x4xf32>, %w: tensor<2x2x3x3xf32>) -> tensor<1x2x5x5xf32> {
    %y = stablehlo.convolution(%x, %w)
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [2, 1]}
      : (tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x5x5xf32>
    func.return %y : tensor<1x2x5x5xf32>
  }
}
"#;
    assert!(
        export_onnx_bytes(&parse_mlir(bad_lhs).expect("parse"))
            .expect_err("lhs_dilation > 1 must fail")
            .to_string()
            .contains("lhs_dilation")
    );

    let bad_bg = r#"
module @conv_bad_bg {
  func.func @main(%x: tensor<2x2x4x4xf32>, %w: tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32> {
    %y = stablehlo.convolution(%x, %w)
      {batch_group_count = 2 : i64}
      : (tensor<2x2x4x4xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32>
    func.return %y : tensor<1x2x2x2xf32>
  }
}
"#;
    assert!(
        export_onnx_bytes(&parse_mlir(bad_bg).expect("parse"))
            .expect_err("batch_group_count > 1 must fail")
            .to_string()
            .contains("batch_group_count")
    );
}

#[test]
fn test_export_gather_axis_from_start_index_map_and_errors() {
    // 1. start_index_map = [1] -> ONNX Gather axis = 1
    let mlir = r#"
module @gather_axis1 {
  func.func @main(%d: tensor<3x8xf32>, %i: tensor<2xi64>) -> tensor<3x2xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [0],
      collapsed_slice_dims = [1],
      start_index_map = [1],
      index_vector_dim = 1,
      slice_sizes = array<i64: 3, 1>
      : (tensor<3x8xf32>, tensor<2xi64>) -> tensor<3x2xf32>
    func.return %y : tensor<3x2xf32>
  }
}
"#;
    let bytes = export_onnx_bytes(&parse_mlir(mlir).expect("parse")).expect("export gather");
    let graph = decode_exported_graph(&bytes);
    assert_eq!(graph.nodes.len(), 1);
    assert_eq!(graph.nodes[0].op_type, "Gather");
    assert_eq!(graph.nodes[0].int_attrs, vec![("axis".to_string(), 1)]);

    // 2. Multi-axis start_index_map returns actionable error
    let multi = r#"
module @gather_multi {
  func.func @main(%d: tensor<3x8xf32>, %i: tensor<2x2xi64>) -> tensor<2xf32> {
    %y = stablehlo.gather %d, %i,
      start_index_map = [0, 1],
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 1,
      slice_sizes = array<i64: 1, 1>
      : (tensor<3x8xf32>, tensor<2x2xi64>) -> tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
    let err = export_onnx_bytes(&parse_mlir(multi).expect("parse"))
        .expect_err("multi-axis start_index_map must fail");
    assert!(err.to_string().contains("start_index_map"));

    // 3. Out-of-bounds start_index_map axis returns error
    let oob = r#"
module @gather_oob {
  func.func @main(%d: tensor<3x8xf32>, %i: tensor<2xi64>) -> tensor<3x2xf32> {
    %y = stablehlo.gather %d, %i, start_index_map = [2]
      : (tensor<3x8xf32>, tensor<2xi64>) -> tensor<3x2xf32>
    func.return %y : tensor<3x2xf32>
  }
}
"#;
    let err = export_onnx_bytes(&parse_mlir(oob).expect("parse"))
        .expect_err("out-of-bounds gather axis must fail");
    assert!(err.to_string().contains("out of bounds"));

    // 4. Mismatched offset_dims returns error
    let bad_offset = r#"
module @gather_bad_offset {
  func.func @main(%d: tensor<3x8xf32>, %i: tensor<2xi64>) -> tensor<2x3xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1],
      collapsed_slice_dims = [1],
      start_index_map = [1],
      index_vector_dim = 1
      : (tensor<3x8xf32>, tensor<2xi64>) -> tensor<2x3xf32>
    func.return %y : tensor<2x3xf32>
  }
}
"#;
    let err = export_onnx_bytes(&parse_mlir(bad_offset).expect("parse"))
        .expect_err("mismatched offset_dims must fail");
    assert!(err.to_string().contains("offset_dims"));

    // 5. Non-empty operand_batching_dims returns error
    let bad_batch = r#"
module @gather_batch {
  func.func @main(%d: tensor<2x3x8xf32>, %i: tensor<2x4xi64>) -> tensor<2x4x8xf32> {
    %y = stablehlo.gather %d, %i,
      start_index_map = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0]
      : (tensor<2x3x8xf32>, tensor<2x4xi64>) -> tensor<2x4x8xf32>
    func.return %y : tensor<2x4x8xf32>
  }
}
"#;
    let err = export_onnx_bytes(&parse_mlir(bad_batch).expect("parse"))
        .expect_err("operand_batching_dims must fail");
    assert!(err.to_string().contains("operand_batching_dims"));
}

#[test]
fn test_export_onnx_external_data_threshold_and_roundtrip() {
    let dir = std::env::temp_dir().join(format!(
        "castforge_onnx_ext_thresh_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Module with one small tensor (4 floats = 16 bytes) and one large tensor (512 floats = 2 KiB).
    let mlir = r#"
module @ext_threshold {
  func.func @main(%x: tensor<1x512xf32>) -> tensor<1x512xf32> {
    %big = stablehlo.constant dense_resource<big_w> : tensor<1x512xf32>
    %h = stablehlo.add %x, %big : tensor<1x512xf32>
    %small = stablehlo.constant dense_resource<small_b> : tensor<1x4xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<1x4xf32>
    %unused_pair = stablehlo.add %small, %zero : tensor<1x4xf32>
    %slice = stablehlo.slice %h [0:1, 0:4] : (tensor<1x512xf32>) -> tensor<1x4xf32>
    %sum = stablehlo.add %slice, %unused_pair : tensor<1x4xf32>
    %out = stablehlo.add %h, %big : tensor<1x512xf32>
    func.return %out : tensor<1x512xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("parse mlir");
    let big_vals: Vec<f32> = (0..512).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let small_vals: Vec<f32> = vec![1.5, -2.5, 3.5, -4.5];
    module.tensor_store.insert(TensorEntry::from_f32(
        "big_w".to_string(),
        TensorType::new(vec![Dim::Static(1), Dim::Static(512)], DType::F32),
        big_vals.clone(),
    ));
    module.tensor_store.insert(TensorEntry::from_f32(
        "small_b".to_string(),
        TensorType::new(vec![Dim::Static(1), Dim::Static(4)], DType::F32),
        small_vals.clone(),
    ));

    let onnx_path = dir.join("mixed.onnx");
    let opts = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Always,
        size_threshold_bytes: 256,
        external_data_location: Some("mixed.onnx_data".to_string()),
        ..OnnxExportOptions::default()
    };
    export_onnx_binary_file_with_options(&module, &onnx_path, &opts)
        .expect("export with external data");

    let sidecar_path = dir.join("mixed.onnx_data");
    assert!(sidecar_path.is_file(), "sidecar file must be created");
    let sidecar_len = std::fs::metadata(&sidecar_path)
        .expect("stat sidecar")
        .len();
    assert_eq!(
        sidecar_len,
        512 * 4,
        "only the 2048-byte tensor should spill to the sidecar file"
    );

    // Round-trip through CastForge's ONNX importer.
    let reimported = import_onnx_file(&onnx_path).expect("reimport exported onnx+sidecar");
    let big_entry = reimported
        .tensor_store
        .get("big")
        .expect("big initializer present");
    assert!(
        matches!(
            big_entry.backing,
            TensorBacking::ExternalFile { length: 2048, .. }
        ),
        "large tensor must be imported as ExternalFile, got {:?}",
        big_entry.backing
    );
    assert_eq!(big_entry.to_f32_vec().expect("read big"), big_vals);

    let small_entry = reimported
        .tensor_store
        .get("small")
        .expect("small initializer present");
    assert!(
        !matches!(small_entry.backing, TensorBacking::ExternalFile { .. }),
        "small tensor below threshold must remain inline, got {:?}",
        small_entry.backing
    );
    assert_eq!(small_entry.to_f32_vec().expect("read small"), small_vals);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_export_onnx_streams_external_file_and_supports_inplace_overwrite() {
    let dir = std::env::temp_dir().join(format!(
        "castforge_onnx_ext_stream_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Create a >128 KiB external weight file (multiple 64 KiB streaming chunks) at non-zero offset.
    let num_elems: usize = 40_000; // 160,000 bytes (> 2 chunks of 64 KiB)
    let prefix_len: usize = 256;
    let src_data_path = dir.join("model.onnx.data");
    let mut file_bytes = vec![0x5Au8; prefix_len];
    let mut expected_vals = Vec::with_capacity(num_elems);
    for i in 0..num_elems {
        let v = ((i % 1024) as f32) * 0.125 - 32.0;
        expected_vals.push(v);
        file_bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&src_data_path, &file_bytes).expect("write source sidecar");

    let mlir = format!(
        r#"
module @ext_stream {{
  func.func @main(%x: tensor<1x{num_elems}xf32>) -> tensor<1x{num_elems}xf32> {{
    %w = stablehlo.constant dense_resource<stream_w> : tensor<1x{num_elems}xf32>
    %y = stablehlo.add %x, %w : tensor<1x{num_elems}xf32>
    func.return %y : tensor<1x{num_elems}xf32>
  }}
}}
"#
    );
    let mut module = parse_mlir(&mlir).expect("parse mlir");
    module.tensor_store.insert(TensorEntry {
        name: "stream_w".to_string(),
        ty: TensorType::new(
            vec![Dim::Static(1), Dim::Static(num_elems as i64)],
            DType::F32,
        ),
        backing: TensorBacking::ExternalFile {
            path: src_data_path.clone(),
            offset: prefix_len as u64,
            length: (num_elems * 4) as u64,
        },
    });

    // Overwrite `model.onnx` + `model.onnx.data` IN PLACE while reading from `model.onnx.data`!
    let onnx_path = dir.join("model.onnx");
    let opts = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Always,
        size_threshold_bytes: 1024,
        external_data_location: None, // defaults to `model.onnx.data` (same path as source!)
        ..OnnxExportOptions::default()
    };
    export_onnx_binary_file_with_options(&module, &onnx_path, &opts)
        .expect("in-place streaming export must not truncate source sidecar");

    let onnx_len = std::fs::metadata(&onnx_path).expect("stat onnx").len();
    assert!(
        onnx_len < 4096,
        "exported .onnx metadata should stay compact, got {onnx_len} bytes"
    );
    let sidecar_len = std::fs::metadata(&src_data_path)
        .expect("stat overwritten sidecar")
        .len();
    assert_eq!(sidecar_len, (num_elems * 4) as u64);

    let reimported = import_onnx_file(&onnx_path).expect("reimport overwritten model");
    let w_entry = reimported.tensor_store.get("w").expect("w present");
    assert!(matches!(
        w_entry.backing,
        TensorBacking::ExternalFile {
            offset: 0,
            length,
            ..
        } if length == (num_elems * 4) as u64
    ));
    assert_eq!(w_entry.to_f32_vec().expect("decode w"), expected_vals);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_export_onnx_auto_spill_and_2gib_bytes_limit() {
    let dir = std::env::temp_dir().join(format!(
        "castforge_onnx_auto_spill_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mlir = r#"
module @auto_spill {
  func.func @main(%x: tensor<1x64xf32>) -> tensor<1x64xf32> {
    %w = stablehlo.constant dense_resource<w> : tensor<1x64xf32>
    %y = stablehlo.add %x, %w : tensor<1x64xf32>
    func.return %y : tensor<1x64xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("parse mlir");
    let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
    module.tensor_store.insert(TensorEntry::from_f32(
        "w".to_string(),
        TensorType::new(vec![Dim::Static(1), Dim::Static(64)], DType::F32),
        vals.clone(),
    ));

    // 1. Default Auto mode keeps small model self-contained (no sidecar file created).
    let small_onnx = dir.join("small.onnx");
    export_onnx_binary_file(&module, &small_onnx).expect("default auto export");
    assert!(small_onnx.is_file());
    assert!(
        !dir.join("small.onnx.data").exists(),
        "small model under auto spill limit must remain self-contained"
    );

    // 2. Auto mode triggers spilling when total initializer bytes (256) exceed configured limit.
    let spilled_onnx = dir.join("spilled.onnx");
    let auto_opts = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Auto,
        size_threshold_bytes: 128,
        external_data_location: None,
        auto_spill_limit_bytes: 200,
        target_opset: None,
    };
    export_onnx_binary_file_with_options(&module, &spilled_onnx, &auto_opts)
        .expect("auto spill export");
    let default_sidecar = dir.join("spilled.onnx.data");
    assert!(
        default_sidecar.is_file(),
        "auto mode must spill to default `<model_filename>.data` when limit exceeded"
    );
    let reimported = import_onnx_file(&spilled_onnx).expect("reimport auto-spilled model");
    let w_entry = reimported.tensor_store.get("w").expect("w present");
    assert!(matches!(
        w_entry.backing,
        TensorBacking::ExternalFile { length: 256, .. }
    ));
    assert_eq!(w_entry.to_f32_vec().expect("decode w"), vals);

    // 3. export_onnx_bytes fails cleanly above 2 GiB without allocating 2 GiB of RAM.
    let huge_mlir = r#"
module @over_2gib {
  func.func @main(%x: tensor<536870913xf32>) -> tensor<536870913xf32> {
    %w = stablehlo.constant dense_resource<huge_w> : tensor<536870913xf32>
    %y = stablehlo.add %x, %w : tensor<536870913xf32>
    func.return %y : tensor<536870913xf32>
  }
}
"#;
    let mut huge_mod = parse_mlir(huge_mlir).expect("parse huge mlir");
    huge_mod.tensor_store.insert(TensorEntry {
        name: "huge_w".to_string(),
        ty: TensorType::new(vec![Dim::Static(536_870_913)], DType::F32),
        backing: TensorBacking::SplatF32(1.0),
    });
    let err = export_onnx_bytes(&huge_mod)
        .expect_err("export_onnx_bytes must reject models exceeding 2 GiB");
    let msg = err.to_string();
    assert!(
        msg.contains("2 GiB"),
        "expected clear 2 GiB protobuf limit error, got: {msg}"
    );

    // Never mode also fails cleanly above 2 GiB.
    let never_opts = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Never,
        ..OnnxExportOptions::default()
    };
    let never_err =
        export_onnx_binary_file_with_options(&huge_mod, dir.join("never.onnx"), &never_opts)
            .expect_err("Never mode must reject >2 GiB model");
    assert!(never_err.to_string().contains("2 GiB"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_export_onnx_external_data_flags_and_path_validation() {
    let dir = std::env::temp_dir().join(format!(
        "castforge_cli_onnx_ext_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mlir_path = dir.join("model.mlir");
    let weights_path = dir.join("weights.safetensors");
    let mlir = r#"
module @cli_ext_onnx {
  func.func @main(%x: tensor<1x64xf32>) -> tensor<1x64xf32> {
    %big = stablehlo.constant dense_resource<big> : tensor<1x64xf32>
    %y = stablehlo.add %x, %big : tensor<1x64xf32>
    func.return %y : tensor<1x64xf32>
  }
}
"#;
    std::fs::write(&mlir_path, mlir).expect("write mlir");
    let mut store = TensorStore::new();
    let big_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5).collect();
    store.insert(TensorEntry::from_f32(
        "big".to_string(),
        TensorType::new(vec![Dim::Static(1), Dim::Static(64)], DType::F32),
        big_vals.clone(),
    ));
    store
        .save_safetensors_file(&weights_path)
        .expect("save weights safetensors");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Bare `--external-data` + `--external-data-threshold` + `--external-data-location`.
    let out_onnx = dir.join("exported.onnx");
    let output = Command::new(bin)
        .args([
            "export",
            mlir_path.to_str().expect("utf8 mlir"),
            "-w",
            weights_path.to_str().expect("utf8 weights"),
            "-o",
            out_onnx.to_str().expect("utf8 out"),
            "--external-data",
            "--external-data-threshold",
            "128",
            "--external-data-location",
            "custom_weights.onnx_data",
        ])
        .output()
        .expect("run castforge export");
    assert!(
        output.status.success(),
        "CLI export failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let custom_sidecar = dir.join("custom_weights.onnx_data");
    assert!(custom_sidecar.is_file(), "custom sidecar file must exist");
    let reimported = import_onnx_file(&out_onnx).expect("reimport CLI exported onnx");
    let big_entry = reimported.tensor_store.get("big").expect("big present");
    assert!(matches!(
        big_entry.backing,
        TensorBacking::ExternalFile { length: 256, .. }
    ));
    assert_eq!(big_entry.to_f32_vec().expect("decode big"), big_vals);

    // 2. Reject `..` path traversal in `--external-data-location`.
    let bad_traversal = Command::new(bin)
        .args([
            "export",
            mlir_path.to_str().expect("utf8 mlir"),
            "-w",
            weights_path.to_str().expect("utf8 weights"),
            "-o",
            dir.join("bad1.onnx").to_str().expect("utf8 out"),
            "--external-data",
            "always",
            "--external-data-threshold",
            "128",
            "--external-data-location",
            "../escape.data",
        ])
        .output()
        .expect("run traversal check");
    assert!(
        !bad_traversal.status.success(),
        "path traversal must be rejected"
    );
    let stderr = String::from_utf8_lossy(&bad_traversal.stderr);
    assert!(
        stderr.contains("traversal"),
        "expected traversal error, got: {stderr}"
    );

    // 3. Reject absolute path in `--external-data-location`.
    let bad_abs = Command::new(bin)
        .args([
            "export",
            mlir_path.to_str().expect("utf8 mlir"),
            "-w",
            weights_path.to_str().expect("utf8 weights"),
            "-o",
            dir.join("bad2.onnx").to_str().expect("utf8 out"),
            "--external-data",
            "always",
            "--external-data-location",
            "/tmp/forbidden.data",
        ])
        .output()
        .expect("run abs path check");
    assert!(!bad_abs.status.success(), "absolute path must be rejected");
    let stderr_abs = String::from_utf8_lossy(&bad_abs.stderr);
    assert!(
        stderr_abs.contains("relative"),
        "expected relative path error, got: {stderr_abs}"
    );

    // 4. Reject sidecar path colliding with target `.onnx` file.
    let bad_collide = Command::new(bin)
        .args([
            "export",
            mlir_path.to_str().expect("utf8 mlir"),
            "-w",
            weights_path.to_str().expect("utf8 weights"),
            "-o",
            dir.join("collide.onnx").to_str().expect("utf8 out"),
            "--external-data",
            "always",
            "--external-data-location",
            "collide.onnx",
        ])
        .output()
        .expect("run collision check");
    assert!(
        !bad_collide.status.success(),
        "collision with target .onnx must be rejected"
    );
    let stderr_col = String::from_utf8_lossy(&bad_collide.stderr);
    assert!(
        stderr_col.contains("collides"),
        "expected collision error, got: {stderr_col}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_onnx_external_data_multi_tensor_subdir_symlink_and_cleanup() {
    let dir = std::env::temp_dir().join(format!("castforge_onnx_ext_edge_{}", std::process::id()));
    let outside_dir =
        std::env::temp_dir().join(format!("castforge_onnx_ext_outside_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    std::fs::create_dir_all(&outside_dir).expect("create outside dir");

    let mlir_two = r#"
module @two_spilled {
  func.func @main(%x: tensor<1x32xf32>) -> tensor<1x32xf32> {
    %a = stablehlo.constant dense_resource<a> : tensor<1x32xf32>
    %b = stablehlo.constant dense_resource<b> : tensor<1x32xf32>
    %t = stablehlo.add %x, %a : tensor<1x32xf32>
    %y = stablehlo.add %t, %b : tensor<1x32xf32>
    func.return %y : tensor<1x32xf32>
  }
}
"#;
    let ty32 = TensorType::new(vec![Dim::Static(1), Dim::Static(32)], DType::F32);
    let vals_a: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let vals_b: Vec<f32> = (0..32).map(|i| (i as f32) * -2.0).collect();

    // (a) 2+ spilled tensors produce contiguous offsets (0 and 128) and roundtrip cleanly.
    let mut mod_two = parse_mlir(mlir_two).expect("parse mlir_two");
    mod_two.tensor_store.insert(TensorEntry::from_f32(
        "a".to_string(),
        ty32.clone(),
        vals_a.clone(),
    ));
    mod_two.tensor_store.insert(TensorEntry::from_f32(
        "b".to_string(),
        ty32.clone(),
        vals_b.clone(),
    ));
    let multi_onnx = dir.join("multi.onnx");
    let opts_multi = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Always,
        size_threshold_bytes: 64,
        external_data_location: Some("sub/weights.data".to_string()),
        ..Default::default()
    };
    export_onnx_binary_file_with_options(&mod_two, &multi_onnx, &opts_multi)
        .expect("export multi spilled onnx");
    let sidecar_path = dir.join("sub").join("weights.data");
    assert!(sidecar_path.is_file(), "sub/weights.data must be created");
    assert_eq!(std::fs::metadata(&sidecar_path).expect("meta").len(), 256);
    let re = import_onnx_file(&multi_onnx).expect("reimport multi onnx");
    let ea = re.tensor_store.get("a").expect("a present");
    let eb = re.tensor_store.get("b").expect("b present");
    assert!(matches!(
        ea.backing,
        TensorBacking::ExternalFile {
            offset: 0,
            length: 128,
            ..
        }
    ));
    assert!(matches!(
        eb.backing,
        TensorBacking::ExternalFile {
            offset: 128,
            length: 128,
            ..
        }
    ));
    assert_eq!(ea.to_f32_vec().expect("decode a"), vals_a);
    assert_eq!(eb.to_f32_vec().expect("decode b"), vals_b);

    // (b) No-spill export with subdir location leaves no orphan directory; trailing '/' rejected.
    let nospill_onnx = dir.join("nospill.onnx");
    let opts_nospill = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Always,
        size_threshold_bytes: 1024,
        external_data_location: Some("orphan/weights.data".to_string()),
        ..Default::default()
    };
    export_onnx_binary_file_with_options(&mod_two, &nospill_onnx, &opts_nospill)
        .expect("export nospill onnx");
    assert!(
        !dir.join("orphan").exists(),
        "no-spill export must not leave orphan directory"
    );
    let opts_slash = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Always,
        external_data_location: Some("sub/".to_string()),
        ..Default::default()
    };
    assert!(
        export_onnx_binary_file_with_options(&mod_two, &nospill_onnx, &opts_slash).is_err(),
        "trailing slash location must be rejected"
    );

    // (c) Symlink-escape rejection.
    #[cfg(unix)]
    {
        let link_path = dir.join("escape_link");
        std::os::unix::fs::symlink(&outside_dir, &link_path).expect("create escape symlink");
        let opts_sym = OnnxExportOptions {
            external_data_mode: OnnxExternalDataMode::Always,
            size_threshold_bytes: 64,
            external_data_location: Some("escape_link/w.data".to_string()),
            ..Default::default()
        };
        let err = export_onnx_binary_file_with_options(&mod_two, dir.join("sym.onnx"), &opts_sym)
            .expect_err("symlink escape must fail");
        assert!(
            err.to_string().contains("outside output directory"),
            "unexpected symlink error: {err}"
        );
    }

    // (d) Error after first tensor spills cleans up `.castforge_tmp.*` temp files.
    let mut mod_bad = parse_mlir(mlir_two).expect("parse mlir_two");
    mod_bad
        .tensor_store
        .insert(TensorEntry::from_f32("a".to_string(), ty32.clone(), vals_a));
    mod_bad.tensor_store.insert(TensorEntry {
        name: "b".to_string(),
        ty: ty32,
        backing: TensorBacking::QuantizedI8 {
            data: vec![1i8; 8], // mismatched len (8 != 32)
            scale: 1.0,
            zero_point: 0,
        },
    });
    let err_dir = dir.join("err_out");
    std::fs::create_dir_all(&err_dir).expect("create err_out");
    let opts_err = OnnxExportOptions {
        external_data_mode: OnnxExternalDataMode::Always,
        size_threshold_bytes: 64,
        external_data_location: Some("bad.data".to_string()),
        ..Default::default()
    };
    let err = export_onnx_binary_file_with_options(&mod_bad, err_dir.join("bad.onnx"), &opts_err)
        .expect_err("mismatched QuantizedI8 len must fail");
    assert!(
        err.to_string().contains("does not match"),
        "unexpected mismatch error: {err}"
    );
    let leftovers: Vec<_> = std::fs::read_dir(&err_dir)
        .expect("read err_dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".castforge_tmp."))
        .collect();
    assert!(
        leftovers.is_empty(),
        "temp files leaked after error: {leftovers:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
}

fn enc_graph(
    name: &str,
    inputs: &[Vec<u8>],
    outputs: &[Vec<u8>],
    inits: &[Vec<u8>],
    nodes: &[Vec<u8>],
) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        pb_bytes(&mut g, 1, n);
    }
    pb_str(&mut g, 2, name);
    for t in inits {
        pb_bytes(&mut g, 5, t);
    }
    for i in inputs {
        pb_bytes(&mut g, 11, i);
    }
    for o in outputs {
        pb_bytes(&mut g, 12, o);
    }
    g
}

fn enc_attr_graph(name: &str, graph_bytes: &[u8]) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_bytes(&mut a, 6, graph_bytes);
    pb_i64(&mut a, 20, 5); // GRAPH
    a
}

fn enc_tensor_i32(name: &str, dims: &[i64], vals: &[i32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    enc_tensor_raw(name, 6, dims, &raw)
}

fn enc_tensor_u8(name: &str, dims: &[i64], vals: &[u8]) -> Vec<u8> {
    enc_tensor_raw(name, 2, dims, vals)
}

fn enc_tensor_i8(name: &str, dims: &[i64], vals: &[i8]) -> Vec<u8> {
    let raw: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
    enc_tensor_raw(name, 3, dims, &raw)
}

fn assert_approx_eq(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{ctx}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{ctx}[{i}]: actual={a} != expected={e} (tol={tol})"
        );
    }
}

#[test]
fn test_binary_onnx_if_nested_and_outer_scope_capture_eval() {
    // Nested If capturing outer-scope tensor `x` and `bias`:
    // if c1 {
    //   if c2 { x + bias } else { x - bias }
    // } else {
    //   x * bias
    // }
    let inner_then = enc_graph(
        "inner_then",
        &[],
        &[enc_value_info("r_add", 1, &[4])],
        &[],
        &[enc_node("Add", "add0", &["x", "bias"], &["r_add"], &[])],
    );
    let inner_else = enc_graph(
        "inner_else",
        &[],
        &[enc_value_info("r_sub", 1, &[4])],
        &[],
        &[enc_node("Sub", "sub0", &["x", "bias"], &["r_sub"], &[])],
    );
    let outer_then = enc_graph(
        "outer_then",
        &[],
        &[enc_value_info("inner_out", 1, &[4])],
        &[],
        &[enc_node(
            "If",
            "inner_if",
            &["c2"],
            &["inner_out"],
            &[
                enc_attr_graph("then_branch", &inner_then),
                enc_attr_graph("else_branch", &inner_else),
            ],
        )],
    );
    let outer_else = enc_graph(
        "outer_else",
        &[],
        &[enc_value_info("r_mul", 1, &[4])],
        &[],
        &[enc_node("Mul", "mul0", &["x", "bias"], &["r_mul"], &[])],
    );

    let model = enc_model(
        "nested_if_model",
        &[
            enc_value_info("c1", 9, &[]),
            enc_value_info("c2", 9, &[]),
            enc_value_info("x", 1, &[4]),
        ],
        &[enc_value_info("y", 1, &[4])],
        &[enc_tensor_f32("bias", &[4], &[1.0, 2.0, 3.0, 4.0])],
        &[enc_node(
            "If",
            "outer_if",
            &["c1"],
            &["y"],
            &[
                enc_attr_graph("then_branch", &outer_then),
                enc_attr_graph("else_branch", &outer_else),
            ],
        )],
    );

    let module = import_onnx_bytes(&model).expect("import nested If ONNX");
    module.verify_strict().expect("verify_strict nested If");
    let mlir = print_mlir(&module);
    assert!(
        mlir.contains("stablehlo.case"),
        "expected stablehlo.case: {mlir}"
    );

    let x = vec![10.0, 20.0, 30.0, 40.0];
    let out_tt = castforge::codegen::evaluate_module(&module, &[vec![1.0], vec![1.0], x.clone()])
        .expect("eval then-then");
    assert_approx_eq(&out_tt[0], &[11.0, 22.0, 33.0, 44.0], 1e-5, "If(1,1)");

    let out_tf = castforge::codegen::evaluate_module(&module, &[vec![1.0], vec![0.0], x.clone()])
        .expect("eval then-else");
    assert_approx_eq(&out_tf[0], &[9.0, 18.0, 27.0, 36.0], 1e-5, "If(1,0)");

    let out_f = castforge::codegen::evaluate_module(&module, &[vec![0.0], vec![1.0], x])
        .expect("eval else");
    assert_approx_eq(&out_f[0], &[10.0, 40.0, 90.0, 160.0], 1e-5, "If(0,*)");
}

#[test]
fn test_binary_onnx_loop_carried_state_outer_capture_and_scan_output_eval() {
    // Loop for M=4 steps: v_next = v + step (outer-scope tensor), scan_out = v_next.
    // Starting from v=[1, 2], step=[3, 4]:
    // iter 0 -> [4, 6], iter 1 -> [7, 10], iter 2 -> [10, 14], iter 3 -> [13, 18].
    let body = enc_graph(
        "loop_body",
        &[
            enc_value_info("iter_i", 7, &[]),
            enc_value_info("cond_in", 9, &[]),
            enc_value_info("v_in", 1, &[2]),
        ],
        &[
            enc_value_info("cond_out", 9, &[]),
            enc_value_info("v_out", 1, &[2]),
            enc_value_info("scan_o", 1, &[2]),
        ],
        &[],
        &[
            enc_node("Identity", "id_c", &["cond_in"], &["cond_out"], &[]),
            enc_node("Add", "add_v", &["v_in", "step"], &["v_out"], &[]),
            enc_node("Identity", "id_s", &["v_out"], &["scan_o"], &[]),
        ],
    );

    let model = enc_model(
        "loop_model",
        &[
            enc_value_info("v0", 1, &[2]),
            enc_value_info("step", 1, &[2]),
        ],
        &[
            enc_value_info("v_final", 1, &[2]),
            enc_value_info("history", 1, &[4, 2]),
        ],
        &[
            enc_tensor_i64("trip_count", &[], &[4]),
            enc_tensor_raw("cond0", 9, &[], &[1]),
        ],
        &[enc_node(
            "Loop",
            "loop0",
            &["trip_count", "cond0", "v0"],
            &["v_final", "history"],
            &[enc_attr_graph("body", &body)],
        )],
    );

    let module = import_onnx_bytes(&model).expect("import Loop ONNX");
    module.verify_strict().expect("verify_strict Loop");
    let mlir = print_mlir(&module);
    assert!(
        mlir.contains("stablehlo.while"),
        "expected stablehlo.while: {mlir}"
    );

    let outs = castforge::codegen::evaluate_module(&module, &[vec![1.0, 2.0], vec![3.0, 4.0]])
        .expect("eval Loop");
    assert_approx_eq(&outs[0], &[13.0, 18.0], 1e-5, "Loop v_final");
    assert_approx_eq(
        &outs[1],
        &[4.0, 6.0, 7.0, 10.0, 10.0, 14.0, 13.0, 18.0],
        1e-5,
        "Loop scan history",
    );
}

#[test]
fn test_binary_onnx_scan_forward_and_reverse_eval() {
    // Cumulative sum over sequence xs: [3, 2] with initial state s0: [2].
    // body: s_next = s + x_t; y_t = s_next.
    let body = enc_graph(
        "scan_body",
        &[
            enc_value_info("s_in", 1, &[2]),
            enc_value_info("x_t", 1, &[2]),
        ],
        &[
            enc_value_info("s_out", 1, &[2]),
            enc_value_info("y_t", 1, &[2]),
        ],
        &[],
        &[
            enc_node("Add", "acc", &["s_in", "x_t"], &["s_out"], &[]),
            enc_node("Identity", "id_y", &["s_out"], &["y_t"], &[]),
        ],
    );

    let model_fwd = enc_model(
        "scan_fwd",
        &[
            enc_value_info("s0", 1, &[2]),
            enc_value_info("xs", 1, &[3, 2]),
        ],
        &[
            enc_value_info("s_final", 1, &[2]),
            enc_value_info("ys", 1, &[3, 2]),
        ],
        &[],
        &[enc_node(
            "Scan",
            "scan0",
            &["s0", "xs"],
            &["s_final", "ys"],
            &[
                enc_attr_graph("body", &body),
                enc_attr_i64("num_scan_inputs", 1),
            ],
        )],
    );

    let mod_fwd = import_onnx_bytes(&model_fwd).expect("import Scan fwd");
    mod_fwd.verify_strict().expect("verify_strict Scan fwd");
    let outs_fwd = castforge::codegen::evaluate_module(
        &mod_fwd,
        &[vec![10.0, 20.0], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
    )
    .expect("eval Scan fwd");
    assert_approx_eq(&outs_fwd[0], &[19.0, 32.0], 1e-5, "Scan fwd s_final");
    assert_approx_eq(
        &outs_fwd[1],
        &[11.0, 22.0, 14.0, 26.0, 19.0, 32.0],
        1e-5,
        "Scan fwd ys",
    );

    // Reverse input scan: processes [5,6], then [3,4], then [1,2]
    let model_rev = enc_model(
        "scan_rev",
        &[
            enc_value_info("s0", 1, &[2]),
            enc_value_info("xs", 1, &[3, 2]),
        ],
        &[
            enc_value_info("s_final", 1, &[2]),
            enc_value_info("ys", 1, &[3, 2]),
        ],
        &[],
        &[enc_node(
            "Scan",
            "scan_rev",
            &["s0", "xs"],
            &["s_final", "ys"],
            &[
                enc_attr_graph("body", &body),
                enc_attr_i64("num_scan_inputs", 1),
                enc_attr_ints("scan_input_directions", &[1]),
            ],
        )],
    );
    let mod_rev = import_onnx_bytes(&model_rev).expect("import Scan rev");
    mod_rev.verify_strict().expect("verify_strict Scan rev");
    let outs_rev = castforge::codegen::evaluate_module(
        &mod_rev,
        &[vec![0.0, 0.0], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
    )
    .expect("eval Scan rev");
    assert_approx_eq(&outs_rev[0], &[9.0, 12.0], 1e-5, "Scan rev s_final");
    assert_approx_eq(
        &outs_rev[1],
        &[5.0, 6.0, 8.0, 10.0, 9.0, 12.0],
        1e-5,
        "Scan rev ys",
    );
}

#[test]
fn test_binary_onnx_matmul_integer_qlinear_matmul_and_matmul_nbits_eval() {
    // 1. MatMulInteger: (A - a_zp) @ (B - b_zp)
    // A = [[10, 12], [14, 16]] u8, a_zp = 10 -> [[0, 2], [4, 6]]
    // B = [[3, 1], [2, 4]] u8, b_zp = 1 -> [[2, 0], [1, 3]]
    // Result = [[2, 6], [14, 18]] i32
    let mmi_model = enc_model(
        "mmi_model",
        &[enc_value_info("A", 2, &[2, 2])],
        &[enc_value_info("Y", 6, &[2, 2])],
        &[
            enc_tensor_u8("B", &[2, 2], &[3, 1, 2, 4]),
            enc_tensor_u8("a_zp", &[], &[10]),
            enc_tensor_u8("b_zp", &[], &[1]),
        ],
        &[enc_node(
            "MatMulInteger",
            "mmi0",
            &["A", "B", "a_zp", "b_zp"],
            &["Y"],
            &[],
        )],
    );
    let mmi_mod = import_onnx_bytes(&mmi_model).expect("import MatMulInteger");
    mmi_mod
        .verify_strict()
        .expect("verify_strict MatMulInteger");
    let mmi_out = castforge::codegen::evaluate_module(&mmi_mod, &[vec![10.0, 12.0, 14.0, 16.0]])
        .expect("eval MatMulInteger");
    assert_approx_eq(&mmi_out[0], &[2.0, 6.0, 14.0, 18.0], 1e-5, "MatMulInteger");

    // 2. QLinearMatMul:
    // a_dq = (A - 10) * 0.5 = [[0, 1], [2, 3]]
    // b_dq = (B - 0) * 2.0  = [[2, 4], [6, 8]]
    // dot = [[6, 8], [22, 32]]
    // y = dot / 2.0 + 10 = [[13, 14], [21, 26]] u8
    let qlmm_model = enc_model(
        "qlmm_model",
        &[enc_value_info("a", 2, &[2, 2])],
        &[enc_value_info("y", 2, &[2, 2])],
        &[
            enc_tensor_f32("a_sc", &[], &[0.5]),
            enc_tensor_u8("a_zp", &[], &[10]),
            enc_tensor_u8("b", &[2, 2], &[1, 2, 3, 4]),
            enc_tensor_f32("b_sc", &[], &[2.0]),
            enc_tensor_u8("b_zp", &[], &[0]),
            enc_tensor_f32("y_sc", &[], &[2.0]),
            enc_tensor_u8("y_zp", &[], &[10]),
        ],
        &[enc_node(
            "QLinearMatMul",
            "qlmm0",
            &["a", "a_sc", "a_zp", "b", "b_sc", "b_zp", "y_sc", "y_zp"],
            &["y"],
            &[],
        )],
    );
    let qlmm_mod = import_onnx_bytes(&qlmm_model).expect("import QLinearMatMul");
    qlmm_mod
        .verify_strict()
        .expect("verify_strict QLinearMatMul");
    let qlmm_out = castforge::codegen::evaluate_module(&qlmm_mod, &[vec![10.0, 12.0, 14.0, 16.0]])
        .expect("eval QLinearMatMul");
    assert_approx_eq(
        &qlmm_out[0],
        &[13.0, 14.0, 21.0, 26.0],
        1e-5,
        "QLinearMatMul",
    );

    // 3. com.microsoft.MatMulNBits (4-bit packed weights, K=4, N=2, block_size=2):
    // Row 0 block 0: [9, 10] (packed 0xA9), zp=8, scale=0.5 -> [0.5, 1.0]
    // Row 0 block 1: [6, 12] (packed 0xC6), zp=8, scale=1.0 -> [-2.0, 4.0]
    // Row 1 block 0: [8, 9]  (packed 0x98), zp=8, scale=2.0 -> [0.0, 2.0]
    // Row 1 block 1: [10, 7] (packed 0x7A), zp=8, scale=0.5 -> [1.0, -0.5]
    // A = [[2.0, 3.0, 1.0, 2.0]]
    // A @ B^T = [[2*0.5 + 3*1.0 + 1*(-2.0) + 2*4.0, 2*0.0 + 3*2.0 + 1*1.0 + 2*(-0.5)]]
    //         = [[10.0, 6.0]] + bias [1.0, -1.0] = [[11.0, 5.0]]
    let mut nbits_node = enc_node(
        "MatMulNBits",
        "mmnb0",
        &["A", "B_packed", "scales", "", "", "bias"],
        &["Y"],
        &[
            enc_attr_i64("K", 4),
            enc_attr_i64("N", 2),
            enc_attr_i64("bits", 4),
            enc_attr_i64("block_size", 2),
        ],
    );
    pb_str(&mut nbits_node, 7, "com.microsoft");
    let mmnb_model = enc_model(
        "mmnb_model",
        &[enc_value_info("A", 1, &[1, 4])],
        &[enc_value_info("Y", 1, &[1, 2])],
        &[
            enc_tensor_u8("B_packed", &[2, 2, 1], &[0xA9, 0xC6, 0x98, 0x7A]),
            enc_tensor_f32("scales", &[2, 2], &[0.5, 1.0, 2.0, 0.5]),
            enc_tensor_f32("bias", &[2], &[1.0, -1.0]),
        ],
        &[nbits_node],
    );
    let mmnb_mod = import_onnx_bytes(&mmnb_model).expect("import MatMulNBits");
    mmnb_mod.verify_strict().expect("verify_strict MatMulNBits");
    let mmnb_out = castforge::codegen::evaluate_module(&mmnb_mod, &[vec![2.0, 3.0, 1.0, 2.0]])
        .expect("eval MatMulNBits");
    assert_approx_eq(&mmnb_out[0], &[11.0, 5.0], 1e-5, "MatMulNBits");
}

#[test]
fn test_binary_onnx_conv_integer_and_qlinear_conv_eval() {
    // 1. ConvInteger: x [1, 1, 3, 3] u8 (zp=1), w [1, 1, 2, 2] i8 (zp=0),
    // stride=[1,1], pads=[0,0,0,0].
    // x - 1 = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    // w = [[1, 0], [0, 1]]
    // out [1, 1, 2, 2] = [[1+5, 2+6], [4+8, 5+9]] = [[6, 8], [12, 14]]
    let ci_model = enc_model(
        "ci_model",
        &[enc_value_info("x", 2, &[1, 1, 3, 3])],
        &[enc_value_info("y", 6, &[1, 1, 2, 2])],
        &[
            enc_tensor_i8("w", &[1, 1, 2, 2], &[1, 0, 0, 1]),
            enc_tensor_u8("x_zp", &[], &[1]),
            enc_tensor_i8("w_zp", &[], &[0]),
        ],
        &[enc_node(
            "ConvInteger",
            "ci0",
            &["x", "w", "x_zp", "w_zp"],
            &["y"],
            &[
                enc_attr_ints("strides", &[1, 1]),
                enc_attr_ints("pads", &[0, 0, 0, 0]),
            ],
        )],
    );
    let ci_mod = import_onnx_bytes(&ci_model).expect("import ConvInteger");
    ci_mod.verify_strict().expect("verify_strict ConvInteger");
    let x_u8: Vec<f32> = (2..=10).map(|v| v as f32).collect();
    let ci_out = castforge::codegen::evaluate_module(&ci_mod, std::slice::from_ref(&x_u8))
        .expect("eval ConvInteger");
    assert_approx_eq(&ci_out[0], &[6.0, 8.0, 12.0, 14.0], 1e-5, "ConvInteger");

    // 2. QLinearConv with int32 bias:
    // x_dq = (x - 1) * 0.5, w_dq = (w - 0) * 2.0 -> conv_f = [[6, 8], [12, 14]]
    // bias = [2] * (0.5 * 2.0) = [2.0] -> biased = [[8, 10], [14, 16]]
    // y = biased / 2.0 + 10 = [[14, 15], [17, 18]] u8
    let qlc_model = enc_model(
        "qlc_model",
        &[enc_value_info("x", 2, &[1, 1, 3, 3])],
        &[enc_value_info("y", 2, &[1, 1, 2, 2])],
        &[
            enc_tensor_f32("x_sc", &[], &[0.5]),
            enc_tensor_u8("x_zp", &[], &[1]),
            enc_tensor_i8("w", &[1, 1, 2, 2], &[1, 0, 0, 1]),
            enc_tensor_f32("w_sc", &[], &[2.0]),
            enc_tensor_i8("w_zp", &[], &[0]),
            enc_tensor_f32("y_sc", &[], &[2.0]),
            enc_tensor_u8("y_zp", &[], &[10]),
            enc_tensor_i32("B", &[1], &[2]),
        ],
        &[enc_node(
            "QLinearConv",
            "qlc0",
            &[
                "x", "x_sc", "x_zp", "w", "w_sc", "w_zp", "y_sc", "y_zp", "B",
            ],
            &["y"],
            &[
                enc_attr_ints("strides", &[1, 1]),
                enc_attr_ints("pads", &[0, 0, 0, 0]),
            ],
        )],
    );
    let qlc_mod = import_onnx_bytes(&qlc_model).expect("import QLinearConv");
    qlc_mod.verify_strict().expect("verify_strict QLinearConv");
    let qlc_out = castforge::codegen::evaluate_module(&qlc_mod, &[x_u8]).expect("eval QLinearConv");
    assert_approx_eq(&qlc_out[0], &[14.0, 15.0, 17.0, 18.0], 1e-5, "QLinearConv");
}

#[test]
fn test_binary_onnx_opset21_blocked_qdq_i8_and_i4_roundtrip_eval() {
    // 1. Blocked I8 QDQ: x [2, 4] with axis=1, block_size=2 -> scales [2, 2]
    let model_i8 = enc_model(
        "blocked_qdq_i8",
        &[enc_value_info("x", 1, &[2, 4])],
        &[enc_value_info("y", 1, &[2, 4])],
        &[
            enc_tensor_f32("sc", &[2, 2], &[0.5, 1.0, 2.0, 0.25]),
            enc_tensor_i8("zp", &[2, 2], &[0, 1, -1, 0]),
        ],
        &[
            enc_node(
                "QuantizeLinear",
                "ql0",
                &["x", "sc", "zp"],
                &["q"],
                &[enc_attr_i64("axis", 1), enc_attr_i64("block_size", 2)],
            ),
            enc_node(
                "DequantizeLinear",
                "dql0",
                &["q", "sc", "zp"],
                &["y"],
                &[enc_attr_i64("axis", 1), enc_attr_i64("block_size", 2)],
            ),
        ],
    );
    let mod_i8 = import_onnx_bytes(&model_i8).expect("import blocked I8 QDQ");
    mod_i8
        .verify_strict()
        .expect("verify_strict blocked I8 QDQ");
    let x_i8 = vec![1.0, -2.0, 3.0, -4.0, 4.0, -6.0, 0.5, -1.25];
    let out_i8 = castforge::codegen::evaluate_module(&mod_i8, std::slice::from_ref(&x_i8))
        .expect("eval blocked I8 QDQ");
    assert_approx_eq(&out_i8[0], &x_i8, 1e-5, "blocked I8 QDQ roundtrip");

    // 2. Blocked I4 QDQ with non-divisible axis length: x [1, 5] with axis=1, block_size=2
    // -> n_blocks = 3, scales [1, 3], output_dtype = 22 (INT4, range -8..=7)
    let model_i4 = enc_model(
        "blocked_qdq_i4",
        &[enc_value_info("x", 1, &[1, 5])],
        &[enc_value_info("y", 1, &[1, 5])],
        &[
            enc_tensor_f32("sc", &[1, 3], &[0.5, 1.0, 2.0]),
            // Packed INT4 zero points [0, 0, 0] -> 2 bytes
            enc_tensor_raw("zp", 22, &[1, 3], &[0x00, 0x00]),
        ],
        &[
            enc_node(
                "QuantizeLinear",
                "ql4",
                &["x", "sc", "zp"],
                &["q4"],
                &[
                    enc_attr_i64("axis", 1),
                    enc_attr_i64("block_size", 2),
                    enc_attr_i64("output_dtype", 22),
                ],
            ),
            enc_node(
                "DequantizeLinear",
                "dql4",
                &["q4", "sc", "zp"],
                &["y"],
                &[enc_attr_i64("axis", 1), enc_attr_i64("block_size", 2)],
            ),
        ],
    );
    let mod_i4 = import_onnx_bytes(&model_i4).expect("import blocked I4 QDQ");
    mod_i4
        .verify_strict()
        .expect("verify_strict blocked I4 QDQ");
    // Values chosen inside INT4 range [-8..=7] * scale:
    // block 0 (scale 0.5): [3.5 (=7*0.5), -4.0 (=-8*0.5)]
    // block 1 (scale 1.0): [5.0 (=5*1.0), -3.0 (=-3*1.0)]
    // block 2 (scale 2.0): [6.0 (=3*2.0)]
    let x_i4 = vec![3.5, -4.0, 5.0, -3.0, 6.0];
    let out_i4 = castforge::codegen::evaluate_module(&mod_i4, std::slice::from_ref(&x_i4))
        .expect("eval blocked I4 QDQ");
    assert_approx_eq(&out_i4[0], &x_i4, 1e-5, "blocked I4 QDQ roundtrip");
}

#[test]
fn test_binary_onnx_uint4_range_and_safety_rejections() {
    // 1. UINT4 (output_dtype = 21) roundtrip must preserve values 8..=15 (not clamp to 7).
    let model_u4 = enc_model(
        "qdq_u4_high_range",
        &[enc_value_info("x", 1, &[4])],
        &[enc_value_info("y", 1, &[4])],
        &[
            enc_tensor_f32("sc", &[1], &[1.0]),
            enc_tensor_raw("zp", 21, &[1], &[0x00]),
        ],
        &[
            enc_node(
                "QuantizeLinear",
                "ql_u4",
                &["x", "sc", "zp"],
                &["q_u4"],
                &[enc_attr_i64("output_dtype", 21)],
            ),
            enc_node(
                "DequantizeLinear",
                "dql_u4",
                &["q_u4", "sc", "zp"],
                &["y"],
                &[],
            ),
        ],
    );
    let mod_u4 = import_onnx_bytes(&model_u4).expect("import UINT4 QDQ");
    mod_u4.verify_strict().expect("verify_strict UINT4 QDQ");
    let x_u4 = vec![8.0, 9.0, 12.0, 15.0];
    let out_u4 = castforge::codegen::evaluate_module(&mod_u4, std::slice::from_ref(&x_u4))
        .expect("eval UINT4 QDQ");
    assert_approx_eq(&out_u4[0], &x_u4, 1e-5, "UINT4 high range 8..=15");

    // 2a. MatMulNBits rejects g_idx (input 4).
    let mmnb_gidx = enc_model(
        "mmnb_gidx",
        &[enc_value_info("a", 1, &[1, 16])],
        &[enc_value_info("y", 1, &[1, 2])],
        &[
            enc_tensor_raw("b", 2, &[2, 1, 8], &[0u8; 16]),
            enc_tensor_f32("sc", &[2, 1], &[1.0, 1.0]),
            enc_tensor_raw("zp", 2, &[2, 1], &[0, 0]),
            enc_tensor_raw("g_idx", 6, &[16], &[0u8; 64]),
        ],
        &[enc_node(
            "MatMulNBits",
            "mmnb",
            &["a", "b", "sc", "zp", "g_idx"],
            &["y"],
            &[
                enc_attr_i64("K", 16),
                enc_attr_i64("N", 2),
                enc_attr_i64("bits", 4),
                enc_attr_i64("block_size", 16),
            ],
        )],
    );
    let err_gidx = import_onnx_bytes(&mmnb_gidx).expect_err("MatMulNBits g_idx must fail");
    assert!(
        err_gidx.to_string().contains("g_idx"),
        "expected g_idx rejection, got: {err_gidx}"
    );

    // 2b. MatMulNBits rejects truncated packed 4-bit zero_points.
    let mmnb_trunc_zp = enc_model(
        "mmnb_trunc_zp",
        &[enc_value_info("a", 1, &[1, 32])],
        &[enc_value_info("y", 1, &[1, 2])],
        &[
            enc_tensor_raw("b", 2, &[2, 2, 8], &[0u8; 32]),
            enc_tensor_f32("sc", &[2, 2], &[1.0, 1.0, 1.0, 1.0]),
            enc_tensor_raw("zp", 2, &[1], &[0u8; 1]), // too short for 2x2 packed zp (needs 2B)
        ],
        &[enc_node(
            "MatMulNBits",
            "mmnb_zp",
            &["a", "b", "sc", "zp"],
            &["y"],
            &[
                enc_attr_i64("K", 32),
                enc_attr_i64("N", 2),
                enc_attr_i64("bits", 4),
                enc_attr_i64("block_size", 16),
            ],
        )],
    );
    let err_zp = import_onnx_bytes(&mmnb_trunc_zp).expect_err("truncated packed zp must fail");
    assert!(
        err_zp.to_string().contains("zero_points"),
        "expected zero_points length error, got: {err_zp}"
    );

    // 3a. Scan rejects zero sequence length (trip_count == 0).
    let scan_body = enc_graph(
        "scan_body",
        &[
            enc_value_info("s_in", 1, &[2]),
            enc_value_info("x_t", 1, &[2]),
        ],
        &[
            enc_value_info("s_out", 1, &[2]),
            enc_value_info("y_t", 1, &[2]),
        ],
        &[],
        &[enc_node("Add", "add_s", &["s_in", "x_t"], &["s_out"], &[])],
    );
    let scan_zero = enc_model(
        "scan_zero",
        &[
            enc_value_info("s0", 1, &[2]),
            enc_value_info("xs", 1, &[0, 2]),
        ],
        &[
            enc_value_info("s_final", 1, &[2]),
            enc_value_info("ys", 1, &[0, 2]),
        ],
        &[],
        &[enc_node(
            "Scan",
            "sc0",
            &["s0", "xs"],
            &["s_final", "ys"],
            &[
                enc_attr_i64("num_scan_inputs", 1),
                enc_attr_graph("body", &scan_body),
            ],
        )],
    );
    let err_scan0 = import_onnx_bytes(&scan_zero).expect_err("Scan trip_count=0 must fail");
    assert!(
        err_scan0.to_string().contains("positive sequence length"),
        "unexpected Scan error: {err_scan0}"
    );

    // 3b. Scan rejects mismatched body carried-state output type.
    let bad_state_body = enc_graph(
        "bad_st_body",
        &[
            enc_value_info("s_in", 1, &[2]),
            enc_value_info("x_t", 1, &[2]),
        ],
        &[
            enc_value_info("s_out", 1, &[3]), // mismatched shape vs [2]
            enc_value_info("y_t", 1, &[2]),
        ],
        &[enc_tensor_f32("bad_s", &[3], &[1.0, 2.0, 3.0])],
        &[
            enc_node("Identity", "id_s", &["bad_s"], &["s_out"], &[]),
            enc_node("Identity", "id_y", &["x_t"], &["y_t"], &[]),
        ],
    );
    let scan_bad_st = enc_model(
        "scan_bad_st",
        &[
            enc_value_info("s0", 1, &[2]),
            enc_value_info("xs", 1, &[2, 2]),
        ],
        &[
            enc_value_info("s_final", 1, &[2]),
            enc_value_info("ys", 1, &[2, 2]),
        ],
        &[],
        &[enc_node(
            "Scan",
            "sc_bad",
            &["s0", "xs"],
            &["s_final", "ys"],
            &[
                enc_attr_i64("num_scan_inputs", 1),
                enc_attr_graph("body", &bad_state_body),
            ],
        )],
    );
    let err_st = import_onnx_bytes(&scan_bad_st).expect_err("mismatched state type must fail");
    assert!(
        err_st
            .to_string()
            .contains("does not match initial state type"),
        "unexpected state mismatch error: {err_st}"
    );
}

fn assert_c_and_rust_codegen(module: &castforge_ir::Module, label: &str) {
    let c_code = castforge::codegen::emit_c_module(module)
        .unwrap_or_else(|e| panic!("{label}: C99 codegen failed: {e}"));
    assert!(
        c_code.contains("void "),
        "{label}: expected C99 function definition"
    );
    let rust_code = castforge::codegen::emit_rust_module(module)
        .unwrap_or_else(|e| panic!("{label}: Rust codegen failed: {e}"));
    assert!(
        rust_code.contains("pub fn "),
        "{label}: expected Rust function definition"
    );
}

fn assert_c_and_rust_compile(module: &castforge_ir::Module, label: &str) {
    let c_code = castforge::codegen::emit_c_module(module)
        .unwrap_or_else(|e| panic!("{label}: C99 codegen failed: {e}"));
    let rust_code = castforge::codegen::emit_rust_module(module)
        .unwrap_or_else(|e| panic!("{label}: Rust codegen failed: {e}"));
    let tmp = std::env::temp_dir().join(format!(
        "castforge_vision_{}_{}",
        label.replace([' ', '-', '/'], "_"),
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let c_path = tmp.join("kernel.c");
    let o_path = tmp.join("kernel.o");
    std::fs::write(&c_path, &c_code).expect("write generated C99");
    let c_status = Command::new("cc")
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-Wno-main", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&o_path)
        .output();
    if let Ok(out) = c_status {
        assert!(
            out.status.success(),
            "{label}: generated C99 failed to compile:\n{}\n--- C99 ---\n{c_code}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let rs_path = tmp.join("kernel.rs");
    let rlib_path = tmp.join("libkernel.rlib");
    std::fs::write(&rs_path, &rust_code).expect("write generated Rust");
    let rs_status = Command::new("rustc")
        .args(["--crate-type", "lib", "--edition", "2024"])
        .arg(&rs_path)
        .arg("-o")
        .arg(&rlib_path)
        .output();
    if let Ok(out) = rs_status {
        assert!(
            out.status.success(),
            "{label}: generated Rust failed to compile:\n{}\n--- Rust ---\n{rust_code}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_binary_onnx_conv_grouped_dilated_and_autopad() {
    // 1. Grouped + dilated Conv with SAME_UPPER, SAME_LOWER, and VALID auto_pad
    let w_gd = enc_tensor_f32("w", &[2, 1, 2, 2], &[1.0; 8]);
    for auto_pad in ["SAME_UPPER", "SAME_LOWER", "VALID"] {
        let conv = enc_node(
            "Conv",
            "c0",
            &["x", "w"],
            &["y"],
            &[
                enc_attr_i64("group", 2),
                enc_attr_ints("dilations", &[2, 2]),
                enc_attr_str("auto_pad", auto_pad),
            ],
        );
        let out_hw = if auto_pad == "VALID" { 2 } else { 4 };
        let bytes = enc_model(
            "conv_gd_ap",
            &[enc_value_info("x", 1, &[1, 2, 4, 4])],
            &[enc_value_info("y", 1, &[1, 2, out_hw, out_hw])],
            std::slice::from_ref(&w_gd),
            &[conv],
        );
        let module = import_onnx_bytes(&bytes).expect("import grouped dilated conv");
        assert!(module.verify_strict().is_ok());
        let x: Vec<f32> = (1..=32).map(|v| v as f32).collect();
        let out = castforge::codegen::evaluate_module(&module, &[x]).expect("eval conv");
        assert_eq!(out[0].len(), (2 * out_hw * out_hw) as usize);
        assert!(out[0].iter().all(|v| v.is_finite()));
        assert_c_and_rust_codegen(&module, auto_pad);
    }

    // 2. Dynamic spatial dim with SAME_UPPER fails with a clear error
    let dyn_conv = enc_node(
        "Conv",
        "c_dyn",
        &["x", "w"],
        &["y"],
        &[enc_attr_str("auto_pad", "SAME_UPPER")],
    );
    let dyn_bytes = enc_model(
        "conv_dyn_same",
        &[enc_value_info("x", 1, &[1, 2, -1, 4])],
        &[enc_value_info("y", 1, &[1, 2, -1, 4])],
        &[enc_tensor_f32("w", &[2, 2, 3, 3], &[1.0; 36])],
        &[dyn_conv],
    );
    let err = import_onnx_bytes(&dyn_bytes).expect_err("dynamic SAME_UPPER must fail");
    assert!(err.to_string().contains("static spatial dimensions"));

    // 3. ConvInteger with group=2, dilations=[2,2], auto_pad=VALID
    let ci_w = enc_tensor_i8("w", &[2, 1, 2, 2], &[1; 8]);
    let ci_node = enc_node(
        "ConvInteger",
        "ci0",
        &["x", "w"],
        &["y"],
        &[
            enc_attr_i64("group", 2),
            enc_attr_ints("dilations", &[2, 2]),
            enc_attr_str("auto_pad", "VALID"),
        ],
    );
    let ci_bytes = enc_model(
        "conv_int_gd",
        &[enc_value_info("x", 3, &[1, 2, 4, 4])],
        &[enc_value_info("y", 6, &[1, 2, 2, 2])],
        &[ci_w],
        &[ci_node],
    );
    let ci_mod = import_onnx_bytes(&ci_bytes).expect("import grouped dilated ConvInteger");
    assert!(ci_mod.verify_strict().is_ok());
    let ci_out =
        castforge::codegen::evaluate_module(&ci_mod, &[vec![2.0; 32]]).expect("eval ConvInteger");
    // Each 2x2 dilated filter sums 4 elements of value 2 -> 8.0
    assert_eq!(ci_out[0], vec![8.0; 8]);
    assert_c_and_rust_codegen(&ci_mod, "ConvInteger");

    // 4. QLinearConv with group=2, dilations=[2,2], auto_pad=SAME_UPPER
    let qlc_node = enc_node(
        "QLinearConv",
        "qlc0",
        &["x", "x_sc", "x_zp", "w", "w_sc", "w_zp", "y_sc", "y_zp"],
        &["y"],
        &[
            enc_attr_i64("group", 2),
            enc_attr_ints("dilations", &[2, 2]),
            enc_attr_str("auto_pad", "SAME_UPPER"),
        ],
    );
    let qlc_bytes = enc_model(
        "qlinear_conv_gd",
        &[enc_value_info("x", 2, &[1, 2, 4, 4])],
        &[enc_value_info("y", 2, &[1, 2, 4, 4])],
        &[
            enc_tensor_f32("x_sc", &[], &[1.0]),
            enc_tensor_u8("x_zp", &[], &[0]),
            enc_tensor_u8("w", &[2, 1, 2, 2], &[1; 8]),
            enc_tensor_f32("w_sc", &[], &[1.0]),
            enc_tensor_u8("w_zp", &[], &[0]),
            enc_tensor_f32("y_sc", &[], &[1.0]),
            enc_tensor_u8("y_zp", &[], &[0]),
        ],
        &[qlc_node],
    );
    let qlc_mod = import_onnx_bytes(&qlc_bytes).expect("import grouped dilated QLinearConv");
    assert!(qlc_mod.verify_strict().is_ok());
    let qlc_out =
        castforge::codegen::evaluate_module(&qlc_mod, &[vec![1.0; 32]]).expect("eval QLinearConv");
    assert_eq!(qlc_out[0].len(), 32);
    assert!(qlc_out[0].iter().all(|v| v.is_finite()));
    assert_c_and_rust_codegen(&qlc_mod, "QLinearConv");
}

#[test]
fn test_export_reimport_grouped_dilated_conv_and_reduce_window_eval_parity() {
    // 1. NHWC grouped + dilated stablehlo.convolution -> binary ONNX -> re-import -> eval parity
    let mlir = r#"
module @nhwc_gd_conv {
  func.func @main(%x: tensor<1x4x4x2xf32>, %w: tensor<2x2x1x2xf32>) -> tensor<1x2x2x2xf32> {
    %y = stablehlo.convolution %x, %w
      {window_strides = [1, 1], padding = [0, 0, 0, 0], rhs_dilation = [2, 2],
       feature_group_count = 2 : i64}
      : (tensor<1x4x4x2xf32>, tensor<2x2x1x2xf32>) -> tensor<1x2x2x2xf32>
    func.return %y : tensor<1x2x2x2xf32>
  }
}
"#;
    let orig_mod = parse_mlir(mlir).expect("parse nhwc gd conv");
    assert!(orig_mod.verify_strict().is_ok());
    let x_in: Vec<f32> = (1..=32).map(|v| v as f32 * 0.25).collect();
    let w_in: Vec<f32> = vec![1.0, -0.5, 0.5, 1.0, 0.25, 0.75, -1.0, 0.5];
    let orig_out = castforge::codegen::evaluate_module(&orig_mod, &[x_in.clone(), w_in.clone()])
        .expect("eval orig conv");

    let onnx_bytes = export_onnx_bytes(&orig_mod).expect("export nhwc gd conv");
    let rt_mod = import_onnx_bytes(&onnx_bytes).expect("re-import nhwc gd conv");
    assert!(rt_mod.verify_strict().is_ok());
    let rt_out = castforge::codegen::evaluate_module(&rt_mod, &[x_in, w_in]).expect("eval rt conv");
    assert_eq!(orig_out[0].len(), rt_out[0].len());
    for (a, b) in orig_out[0].iter().zip(rt_out[0].iter()) {
        assert!((a - b).abs() < 1e-4, "conv roundtrip mismatch: {a} vs {b}");
    }

    // 2. stablehlo.reduce_window (MaxPool + sum) -> binary ONNX -> re-import -> eval parity
    let rw_mlir = r#"
module @rw_rt {
  func.func @main(%x: tensor<1x2x4x4xf32>) -> (tensor<1x2x2x2xf32>, tensor<1x2x2x2xf32>) {
    %minf = stablehlo.constant dense<-3.402823e38> : tensor<f32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %mx = stablehlo.reduce_window(%x init: %minf) applies stablehlo.maximum
      {window_dimensions = [1, 1, 2, 2], window_strides = [1, 1, 2, 2],
       padding = [0, 0, 0, 0, 0, 0, 0, 0]}
      : (tensor<1x2x4x4xf32>, tensor<f32>) -> tensor<1x2x2x2xf32>
    %sm = stablehlo.reduce_window(%x init: %zero) applies stablehlo.add
      {window_dimensions = [1, 1, 2, 2], window_strides = [1, 1, 2, 2],
       padding = [0, 0, 0, 0, 0, 0, 0, 0]}
      : (tensor<1x2x4x4xf32>, tensor<f32>) -> tensor<1x2x2x2xf32>
    func.return %mx, %sm : tensor<1x2x2x2xf32>, tensor<1x2x2x2xf32>
  }
}
"#;
    let rw_mod = parse_mlir(rw_mlir).expect("parse reduce_window");
    assert!(rw_mod.verify_strict().is_ok());
    let printed = print_mlir(&rw_mod);
    assert!(printed.contains("stablehlo.reduce_window"));
    assert!(
        parse_mlir(&printed)
            .expect("reparse printed rw")
            .verify_strict()
            .is_ok()
    );

    let rw_in: Vec<f32> = (1..=32).map(|v| v as f32).collect();
    let rw_orig = castforge::codegen::evaluate_module(&rw_mod, std::slice::from_ref(&rw_in))
        .expect("eval rw");
    let rw_bytes = export_onnx_bytes(&rw_mod).expect("export rw to onnx");
    let rw_rt_mod = import_onnx_bytes(&rw_bytes).expect("re-import rw from onnx");
    assert!(rw_rt_mod.verify_strict().is_ok());
    let rw_rt = castforge::codegen::evaluate_module(&rw_rt_mod, &[rw_in]).expect("eval rt rw");
    for idx in 0..2 {
        assert_eq!(rw_orig[idx].len(), rw_rt[idx].len());
        for (a, b) in rw_orig[idx].iter().zip(rw_rt[idx].iter()) {
            assert!((a - b).abs() < 1e-4, "rw[{idx}] mismatch: {a} vs {b}");
        }
    }
    assert_c_and_rust_codegen(&rw_mod, "reduce_window");

    // 3. Strict verifier rejects invalid reduce_window output shape
    let bad_rw = r#"
module @rw_bad {
  func.func @main(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x3x3xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %y = stablehlo.reduce_window %x, %z
      {window_dimensions = [1, 1, 2, 2], window_strides = [1, 1, 2, 2],
       padding = [0, 0, 0, 0, 0, 0, 0, 0], reducer = "stablehlo.add"}
      : (tensor<1x1x4x4xf32>, tensor<f32>) -> tensor<1x1x3x3xf32>
    func.return %y : tensor<1x1x3x3xf32>
  }
}
"#;
    let bad_mod = parse_mlir(bad_rw).expect("parse bad rw");
    assert!(bad_mod.verify_strict().is_err());
}

#[test]
fn test_binary_onnx_maxpool_avgpool_global_avgpool_eval_and_codegen() {
    // 1. MaxPool 2x2 stride 2 with ceil_mode=1 on 1x1x3x3 -> 1x1x2x2
    let mp_node = enc_node(
        "MaxPool",
        "mp0",
        &["x"],
        &["y"],
        &[
            enc_attr_ints("kernel_shape", &[2, 2]),
            enc_attr_ints("strides", &[2, 2]),
            enc_attr_i64("ceil_mode", 1),
        ],
    );
    let mp_bytes = enc_model(
        "maxpool_ceil",
        &[enc_value_info("x", 1, &[1, 1, 3, 3])],
        &[enc_value_info("y", 1, &[1, 1, 2, 2])],
        &[],
        &[mp_node],
    );
    let mp_mod = import_onnx_bytes(&mp_bytes).expect("import MaxPool");
    assert!(mp_mod.verify_strict().is_ok());
    assert!(print_mlir(&mp_mod).contains("stablehlo.reduce_window"));
    let x3x3 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let mp_out = castforge::codegen::evaluate_module(&mp_mod, &[x3x3]).expect("eval MaxPool");
    assert_eq!(mp_out[0], vec![5.0, 6.0, 8.0, 9.0]);
    assert_c_and_rust_codegen(&mp_mod, "MaxPool");

    // 2. AveragePool with pads=[1,1,1,1] testing count_include_pad=0 vs 1
    for (cip, expected_corner) in [(0i64, 1.0_f32), (1i64, 0.25_f32)] {
        let ap_node = enc_node(
            "AveragePool",
            "ap0",
            &["x"],
            &["y"],
            &[
                enc_attr_ints("kernel_shape", &[2, 2]),
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_ints("pads", &[1, 1, 1, 1]),
                enc_attr_i64("count_include_pad", cip),
            ],
        );
        let ap_bytes = enc_model(
            "avgpool_pad",
            &[enc_value_info("x", 1, &[1, 1, 2, 2])],
            &[enc_value_info("y", 1, &[1, 1, 2, 2])],
            &[],
            &[ap_node],
        );
        let ap_mod = import_onnx_bytes(&ap_bytes).expect("import AveragePool");
        assert!(ap_mod.verify_strict().is_ok());
        let ap_out = castforge::codegen::evaluate_module(&ap_mod, &[vec![1.0, 2.0, 3.0, 4.0]])
            .expect("eval AveragePool");
        assert!(
            (ap_out[0][0] - expected_corner).abs() < 1e-5,
            "cip={cip}: expected {expected_corner}, got {}",
            ap_out[0][0]
        );
        assert_c_and_rust_codegen(&ap_mod, "AveragePool");
    }

    // 3. GlobalAveragePool on 1x2x2x2 -> 1x2x1x1
    let gap_node = enc_node("GlobalAveragePool", "gap0", &["x"], &["y"], &[]);
    let gap_bytes = enc_model(
        "gap",
        &[enc_value_info("x", 1, &[1, 2, 2, 2])],
        &[enc_value_info("y", 1, &[1, 2, 1, 1])],
        &[],
        &[gap_node],
    );
    let gap_mod = import_onnx_bytes(&gap_bytes).expect("import GlobalAveragePool");
    assert!(gap_mod.verify_strict().is_ok());
    let gap_out = castforge::codegen::evaluate_module(
        &gap_mod,
        &[vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]],
    )
    .expect("eval GlobalAveragePool");
    assert!((gap_out[0][0] - 2.5).abs() < 1e-5);
    assert!((gap_out[0][1] - 25.0).abs() < 1e-5);
    assert_c_and_rust_codegen(&gap_mod, "GlobalAveragePool");

    // 4. Reject MaxPool secondary Indices output
    let mp_idx = enc_node(
        "MaxPool",
        "mp_idx",
        &["x"],
        &["y", "indices"],
        &[enc_attr_ints("kernel_shape", &[2, 2])],
    );
    let mp_idx_bytes = enc_model(
        "mp_indices",
        &[enc_value_info("x", 1, &[1, 1, 4, 4])],
        &[
            enc_value_info("y", 1, &[1, 1, 3, 3]),
            enc_value_info("indices", 7, &[1, 1, 3, 3]),
        ],
        &[],
        &[mp_idx],
    );
    let err_idx = import_onnx_bytes(&mp_idx_bytes).expect_err("MaxPool Indices must fail");
    assert!(err_idx.to_string().contains("Indices"));

    // 5. Reject 3D volumetric pooling
    let mp_3d = enc_node(
        "MaxPool",
        "mp_3d",
        &["x"],
        &["y"],
        &[enc_attr_ints("kernel_shape", &[2, 2, 2])],
    );
    let mp_3d_bytes = enc_model(
        "mp_3d",
        &[enc_value_info("x", 1, &[1, 1, 4, 4, 4])],
        &[enc_value_info("y", 1, &[1, 1, 3, 3, 3])],
        &[],
        &[mp_3d],
    );
    let err_3d = import_onnx_bytes(&mp_3d_bytes).expect_err("3D MaxPool must fail");
    assert!(err_3d.to_string().contains("volumetric"));
}

#[test]
fn test_binary_onnx_conv_transpose_eval_and_codegen() {
    // ConvTranspose: X [1, 2, 2, 2], W [2, 1, 2, 2] (group=2 -> C_out=2), strides=[2,2],
    // output_padding=[1,1], bias=[0.5, -0.5] -> Y [1, 2, 5, 5]
    // Channel 0: X0 = [[1, 2], [3, 4]], W0 = [[1, 0], [0, 1]]
    // Channel 1: X1 = [[1, 1], [1, 1]], W1 = [[2, 2], [2, 2]]
    let w = enc_tensor_f32(
        "w",
        &[2, 1, 2, 2],
        &[1.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0],
    );
    let b = enc_tensor_f32("b", &[2], &[0.5, -0.5]);
    let ct_node = enc_node(
        "ConvTranspose",
        "ct0",
        &["x", "w", "b"],
        &["y"],
        &[
            enc_attr_i64("group", 2),
            enc_attr_ints("strides", &[2, 2]),
            enc_attr_ints("output_padding", &[1, 1]),
        ],
    );
    let ct_bytes = enc_model(
        "conv_transpose_test",
        &[enc_value_info("x", 1, &[1, 2, 2, 2])],
        &[enc_value_info("y", 1, &[1, 2, 5, 5])],
        &[w, b],
        &[ct_node],
    );
    let ct_mod = import_onnx_bytes(&ct_bytes).expect("import ConvTranspose");
    assert!(ct_mod.verify_strict().is_ok());
    let x = vec![1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0];
    let out = castforge::codegen::evaluate_module(&ct_mod, &[x]).expect("eval ConvTranspose");
    assert_eq!(out[0].len(), 50);
    // Channel 0 (5x5): (0,0)=1.5, (1,1)=1.5, (0,2)=2.5, (3,3)=4.5, (4,4)=0.5
    assert!((out[0][0] - 1.5).abs() < 1e-5, "got {}", out[0][0]);
    assert!((out[0][6] - 1.5).abs() < 1e-5, "got {}", out[0][6]);
    assert!((out[0][2] - 2.5).abs() < 1e-5, "got {}", out[0][2]);
    assert!((out[0][18] - 4.5).abs() < 1e-5, "got {}", out[0][18]);
    assert!((out[0][24] - 0.5).abs() < 1e-5, "got {}", out[0][24]);
    // Channel 1 (5x5): top-left 4x4 are all 2.0 - 0.5 = 1.5; last row/col (output_padding) = -0.5
    assert!((out[0][25] - 1.5).abs() < 1e-5, "got {}", out[0][25]);
    assert!((out[0][29] - (-0.5)).abs() < 1e-5, "got {}", out[0][29]);
    assert_c_and_rust_compile(&ct_mod, "ConvTranspose");
}

#[test]
fn test_binary_onnx_resize_nearest_and_bilinear_eval_and_codegen() {
    // 1. Nearest-neighbor 2x upsampling via scales (asymmetric)
    let scales = enc_tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0]);
    let r_near = enc_node(
        "Resize",
        "r0",
        &["x", "", "scales"],
        &["y"],
        &[
            enc_attr_str("mode", "nearest"),
            enc_attr_str("coordinate_transformation_mode", "asymmetric"),
            enc_attr_str("nearest_mode", "floor"),
        ],
    );
    let near_bytes = enc_model(
        "resize_nearest",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 4, 4])],
        &[scales],
        &[r_near],
    );
    let near_mod = import_onnx_bytes(&near_bytes).expect("import Resize nearest");
    assert!(near_mod.verify_strict().is_ok());
    let near_out = castforge::codegen::evaluate_module(&near_mod, &[vec![1.0, 2.0, 3.0, 4.0]])
        .expect("eval Resize nearest");
    assert_eq!(
        near_out[0],
        vec![
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
        ]
    );
    assert_c_and_rust_codegen(&near_mod, "Resize nearest");

    // 2. Bilinear upsampling via sizes (align_corners) on 1x1x2x2 -> 1x1x3x3
    let sizes = enc_tensor_i64("sizes", &[4], &[1, 1, 3, 3]);
    let r_lin = enc_node(
        "Resize",
        "r1",
        &["x", "", "", "sizes"],
        &["y"],
        &[
            enc_attr_str("mode", "linear"),
            enc_attr_str("coordinate_transformation_mode", "align_corners"),
        ],
    );
    let lin_bytes = enc_model(
        "resize_bilinear",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 3, 3])],
        &[sizes],
        &[r_lin],
    );
    let lin_mod = import_onnx_bytes(&lin_bytes).expect("import Resize bilinear");
    assert!(lin_mod.verify_strict().is_ok());
    let lin_out = castforge::codegen::evaluate_module(&lin_mod, &[vec![0.0, 2.0, 4.0, 6.0]])
        .expect("eval Resize bilinear");
    let expected = vec![0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
    for (a, b) in lin_out[0].iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-5, "bilinear mismatch: {a} vs {b}");
    }
    assert_c_and_rust_compile(&lin_mod, "Resize bilinear");

    // 3. Cubic mode is now supported
    let cubic_node = enc_node(
        "Resize",
        "r_cubic",
        &["x", "", "scales"],
        &["y"],
        &[enc_attr_str("mode", "cubic")],
    );
    let cubic_bytes = enc_model(
        "resize_cubic",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 4, 4])],
        &[enc_tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0])],
        &[cubic_node],
    );
    let cubic_mod = import_onnx_bytes(&cubic_bytes).expect("cubic Resize should succeed");
    assert!(cubic_mod.verify_strict().is_ok());

    // 4. Reject dynamic spatial dimensions explicitly
    let dyn_node = enc_node(
        "Resize",
        "r_dyn",
        &["x", "", "scales"],
        &["y"],
        &[enc_attr_str("mode", "nearest")],
    );
    let dyn_bytes = enc_model(
        "resize_dyn",
        &[enc_value_info("x", 1, &[1, 1, -1, 2])],
        &[enc_value_info("y", 1, &[1, 1, -1, 4])],
        &[enc_tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0])],
        &[dyn_node],
    );
    let err_dyn = import_onnx_bytes(&dyn_bytes).expect_err("dynamic Resize must fail");
    assert!(err_dyn.to_string().contains("static input dimensions"));
}

#[test]
fn test_binary_onnx_mini_resnet_and_mini_mobilenet_end_to_end() {
    // 1. Synthetic mini-ResNet:
    //    Conv(SAME_UPPER) -> BatchNormalization -> Relu -> MaxPool(2x2, s=2)
    //    -> residual Conv(SAME_UPPER) + Add -> Relu -> GlobalAveragePool
    let resnet_bytes = enc_model(
        "mini_resnet",
        &[enc_value_info("x", 1, &[1, 2, 8, 8])],
        &[enc_value_info("y", 1, &[1, 4, 1, 1])],
        &[
            enc_tensor_f32("w1", &[4, 2, 3, 3], &[0.1; 72]),
            enc_tensor_f32("b1", &[4], &[0.0; 4]),
            enc_tensor_f32("bn_s", &[4], &[1.0; 4]),
            enc_tensor_f32("bn_b", &[4], &[0.0; 4]),
            enc_tensor_f32("bn_m", &[4], &[0.0; 4]),
            enc_tensor_f32("bn_v", &[4], &[1.0; 4]),
            enc_tensor_f32("w2", &[4, 4, 3, 3], &[0.05; 144]),
        ],
        &[
            enc_node(
                "Conv",
                "stem_conv",
                &["x", "w1", "b1"],
                &["c1"],
                &[enc_attr_str("auto_pad", "SAME_UPPER")],
            ),
            enc_node(
                "BatchNormalization",
                "stem_bn",
                &["c1", "bn_s", "bn_b", "bn_m", "bn_v"],
                &["bn1"],
                &[],
            ),
            enc_node("Relu", "stem_relu", &["bn1"], &["r1"], &[]),
            enc_node(
                "MaxPool",
                "stem_pool",
                &["r1"],
                &["p1"],
                &[
                    enc_attr_ints("kernel_shape", &[2, 2]),
                    enc_attr_ints("strides", &[2, 2]),
                ],
            ),
            enc_node(
                "Conv",
                "res_conv",
                &["p1", "w2"],
                &["c2"],
                &[enc_attr_str("auto_pad", "SAME_UPPER")],
            ),
            enc_node("Add", "res_add", &["p1", "c2"], &["a1"], &[]),
            enc_node("Relu", "res_relu", &["a1"], &["r2"], &[]),
            enc_node("GlobalAveragePool", "gap", &["r2"], &["y"], &[]),
        ],
    );
    let resnet_mod = import_onnx_bytes(&resnet_bytes).expect("import mini-ResNet");
    assert!(resnet_mod.verify_strict().is_ok());
    let resnet_in: Vec<f32> = (0..128).map(|i| (i % 7) as f32 * 0.1).collect();
    let resnet_out =
        castforge::codegen::evaluate_module(&resnet_mod, &[resnet_in]).expect("eval mini-ResNet");
    assert_eq!(resnet_out[0].len(), 4);
    assert!(resnet_out[0].iter().all(|v| v.is_finite() && *v >= 0.0));
    assert_c_and_rust_compile(&resnet_mod, "mini-ResNet");

    // 2. Synthetic mini-MobileNet:
    //    Depthwise Conv(group=4, SAME_UPPER) -> Relu -> Pointwise 1x1 Conv -> Relu -> AveragePool
    let mobilenet_bytes = enc_model(
        "mini_mobilenet",
        &[enc_value_info("x", 1, &[1, 4, 6, 6])],
        &[enc_value_info("y", 1, &[1, 6, 3, 3])],
        &[
            enc_tensor_f32("dw_w", &[4, 1, 3, 3], &[0.1; 36]),
            enc_tensor_f32("pw_w", &[6, 4, 1, 1], &[0.2; 24]),
            enc_tensor_f32("pw_b", &[6], &[0.05; 6]),
        ],
        &[
            enc_node(
                "Conv",
                "dw_conv",
                &["x", "dw_w"],
                &["dw"],
                &[
                    enc_attr_i64("group", 4),
                    enc_attr_str("auto_pad", "SAME_UPPER"),
                ],
            ),
            enc_node("Relu", "dw_relu", &["dw"], &["dw_r"], &[]),
            enc_node("Conv", "pw_conv", &["dw_r", "pw_w", "pw_b"], &["pw"], &[]),
            enc_node("Relu", "pw_relu", &["pw"], &["pw_r"], &[]),
            enc_node(
                "AveragePool",
                "avg_pool",
                &["pw_r"],
                &["y"],
                &[
                    enc_attr_ints("kernel_shape", &[2, 2]),
                    enc_attr_ints("strides", &[2, 2]),
                ],
            ),
        ],
    );
    let mobilenet_mod = import_onnx_bytes(&mobilenet_bytes).expect("import mini-MobileNet");
    assert!(mobilenet_mod.verify_strict().is_ok());
    let mob_in: Vec<f32> = (0..144).map(|i| (i % 5) as f32 * 0.2).collect();
    let mob_out = castforge::codegen::evaluate_module(&mobilenet_mod, &[mob_in])
        .expect("eval mini-MobileNet");
    assert_eq!(mob_out[0].len(), 54);
    assert!(mob_out[0].iter().all(|v| v.is_finite() && *v >= 0.0));
    assert_c_and_rust_compile(&mobilenet_mod, "mini-MobileNet");
}

fn run_c99_1in_1out(
    module: &castforge::ir::Module,
    in_c_ty: &str,
    out_c_ty: &str,
    input: &[f32],
    out_len: usize,
    tag: &str,
) -> Vec<f32> {
    let c_src = castforge::codegen::emit_c_module(module)
        .expect("emit C99")
        .replace("void main(", "void cf_entry(")
        .replace("    main(", "    cf_entry(");
    let dir = std::env::temp_dir().join(format!("castforge_rne_c_{}_{}", std::process::id(), tag));
    std::fs::create_dir_all(&dir).expect("mkdir c test dir");
    let c_file = dir.join("test.c");
    let bin_file = dir.join("test_bin");
    let in_vals = input
        .iter()
        .map(|v| {
            if in_c_ty == "float" {
                format!("{v:.8e}f")
            } else {
                format!("({in_c_ty}){}", *v as i64)
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    // Set FE_TOWARDZERO before invoking the kernel to verify determinism independent of fegetround.
    let driver = format!(
        "#include <fenv.h>\n#include <stdio.h>\n{c_src}\n\
         int main(void) {{\n\
             fesetround(FE_TOWARDZERO);\n\
             {in_c_ty} inp[{in_len}] = {{ {in_vals} }};\n\
             {out_c_ty} out[{out_len}] = {{ 0 }};\n\
             cf_entry(inp, out);\n\
             for (int i = 0; i < {out_len}; ++i) printf(\"%.6f\\n\", (double)out[i]);\n\
             return 0;\n\
         }}\n",
        in_len = input.len()
    );
    std::fs::write(&c_file, driver).expect("write c driver");
    let status = Command::new("cc")
        .args(["-std=c99", "-O2", "-o"])
        .arg(&bin_file)
        .arg(&c_file)
        .arg("-lm")
        .status()
        .expect("invoke cc");
    assert!(status.success(), "cc failed for {tag}");
    let out = Command::new(&bin_file)
        .output()
        .expect("run compiled C99 binary");
    assert!(out.status.success(), "C99 binary failed for {tag}");
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8(out.stdout)
        .expect("utf8 stdout")
        .lines()
        .map(|l| l.trim().parse::<f32>().expect("parse f32"))
        .collect()
}

fn run_rust_1in_1out(
    module: &castforge::ir::Module,
    in_rs_ty: &str,
    out_rs_ty: &str,
    input: &[f32],
    out_len: usize,
    tag: &str,
) -> Vec<f32> {
    let rs_src = castforge::codegen::emit_rust_module(module)
        .expect("emit Rust")
        .replace("pub fn main(", "pub fn cf_entry(");
    let dir = std::env::temp_dir().join(format!("castforge_rne_rs_{}_{}", std::process::id(), tag));
    std::fs::create_dir_all(&dir).expect("mkdir rs test dir");
    let rs_file = dir.join("test.rs");
    let bin_file = dir.join("test_bin");
    let in_vals = input
        .iter()
        .map(|v| {
            if in_rs_ty == "f32" {
                format!("{v:.8e}_f32")
            } else {
                format!("{}_{in_rs_ty}", *v as i64)
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let driver = format!(
        "{rs_src}\n\
         fn main() {{\n\
             let inp: [{in_rs_ty}; {in_len}] = [{in_vals}];\n\
             let out: [{out_rs_ty}; {out_len}] = cf_entry(&inp);\n\
             for v in out {{ println!(\"{{:.6}}\", v as f32); }}\n\
         }}\n",
        in_len = input.len()
    );
    std::fs::write(&rs_file, driver).expect("write rs driver");
    let status = Command::new("rustc")
        .args(["--edition", "2024", "-O", "-o"])
        .arg(&bin_file)
        .arg(&rs_file)
        .status()
        .expect("invoke rustc");
    assert!(status.success(), "rustc failed for {tag}");
    let out = Command::new(&bin_file)
        .output()
        .expect("run compiled Rust binary");
    assert!(out.status.success(), "Rust binary failed for {tag}");
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8(out.stdout)
        .expect("utf8 stdout")
        .lines()
        .map(|l| l.trim().parse::<f32>().expect("parse f32"))
        .collect()
}

#[test]
fn test_quantized_ops_round_nearest_even_across_all_backends() {
    // Expected ties-to-even results for [1.5, 2.5, 1.8, -1.8, -1.5, -2.5]
    let x_vals = vec![1.5_f32, 2.5, 1.8, -1.8, -1.5, -2.5];
    let expected_6 = vec![2.0_f32, 2.0, 2.0, -2.0, -2.0, -2.0];

    // 1. Standard QuantizeLinear (INT8)
    let ql_bytes = enc_model(
        "ql_rne_std",
        &[enc_value_info("x", 1, &[6])],
        &[enc_value_info("y", 3, &[6])],
        &[
            enc_tensor_f32("sc", &[1], &[1.0]),
            enc_tensor_raw("zp", 3, &[1], &[0u8]),
        ],
        &[enc_node(
            "QuantizeLinear",
            "ql0",
            &["x", "sc", "zp"],
            &["y"],
            &[],
        )],
    );
    let ql_mod = import_onnx_bytes(&ql_bytes).expect("import QuantizeLinear");
    ql_mod.verify_strict().expect("verify QuantizeLinear");
    let eval_ql = castforge::codegen::evaluate_module(&ql_mod, std::slice::from_ref(&x_vals))
        .expect("eval QuantizeLinear");
    assert_approx_eq(&eval_ql[0], &expected_6, 1e-5, "eval QuantizeLinear RNE");
    let c_ql = run_c99_1in_1out(&ql_mod, "float", "int8_t", &x_vals, 6, "ql_std");
    assert_approx_eq(&c_ql, &expected_6, 1e-5, "C99 QuantizeLinear RNE");
    let rs_ql = run_rust_1in_1out(&ql_mod, "f32", "i8", &x_vals, 6, "ql_std");
    assert_approx_eq(&rs_ql, &expected_6, 1e-5, "Rust QuantizeLinear RNE");
    let wgsl_ql = castforge::codegen::emit_wgsl_module(&ql_mod).expect("emit WGSL QL");
    assert!(wgsl_ql.contains("round("), "WGSL must emit round()");
    assert!(
        wgsl_ql.contains("trunc("),
        "WGSL must emit integer-clamped trunc()"
    );

    // 2. Blocked opset-21 QuantizeLinear (block_size = 2, INT8)
    let x_blk = vec![1.5_f32, 2.5, 1.8, -1.8];
    let expected_4 = vec![2.0_f32, 2.0, 2.0, -2.0];
    let ql_blk_bytes = enc_model(
        "ql_rne_blk",
        &[enc_value_info("x", 1, &[4])],
        &[enc_value_info("y", 3, &[4])],
        &[
            enc_tensor_f32("sc", &[2], &[1.0, 1.0]),
            enc_tensor_raw("zp", 3, &[2], &[0u8, 0u8]),
        ],
        &[enc_node(
            "QuantizeLinear",
            "ql_blk",
            &["x", "sc", "zp"],
            &["y"],
            &[enc_attr_i64("axis", 0), enc_attr_i64("block_size", 2)],
        )],
    );
    let ql_blk_mod = import_onnx_bytes(&ql_blk_bytes).expect("import blocked QL");
    ql_blk_mod.verify_strict().expect("verify blocked QL");
    let eval_blk = castforge::codegen::evaluate_module(&ql_blk_mod, std::slice::from_ref(&x_blk))
        .expect("eval blocked QL");
    assert_approx_eq(&eval_blk[0], &expected_4, 1e-5, "eval blocked QL RNE");
    let c_blk = run_c99_1in_1out(&ql_blk_mod, "float", "int8_t", &x_blk, 4, "ql_blk");
    assert_approx_eq(&c_blk, &expected_4, 1e-5, "C99 blocked QL RNE");
    let rs_blk = run_rust_1in_1out(&ql_blk_mod, "f32", "i8", &x_blk, 4, "ql_blk");
    assert_approx_eq(&rs_blk, &expected_4, 1e-5, "Rust blocked QL RNE");
    let wgsl_blk = castforge::codegen::emit_wgsl_module(&ql_blk_mod).expect("emit WGSL blocked");
    assert!(
        wgsl_blk.contains("round("),
        "WGSL blocked must emit round()"
    );

    // 3. QLinearMatMul: a (INT8 [1,1] = 1, a_scale = 0.1) * b (INT8 [1,4] = [15, 25, 18, -18],
    //    b_scale = 1.0) / y_scale(1.0) -> [1.5, 2.5, 1.8, -1.8] -> [2, 2, 2, -2].
    let qlmm_bytes = enc_model(
        "qlmm_rne",
        &[enc_value_info("a", 3, &[1, 1])],
        &[enc_value_info("y", 3, &[1, 4])],
        &[
            enc_tensor_f32("a_sc", &[1], &[0.1]),
            enc_tensor_raw("a_zp", 3, &[1], &[0u8]),
            enc_tensor_raw("b", 3, &[1, 4], &[15u8, 25u8, 18u8, (-18i8) as u8]),
            enc_tensor_f32("b_sc", &[1], &[1.0]),
            enc_tensor_raw("b_zp", 3, &[1], &[0u8]),
            enc_tensor_f32("y_sc", &[1], &[1.0]),
            enc_tensor_raw("y_zp", 3, &[1], &[0u8]),
        ],
        &[enc_node(
            "QLinearMatMul",
            "qlmm0",
            &["a", "a_sc", "a_zp", "b", "b_sc", "b_zp", "y_sc", "y_zp"],
            &["y"],
            &[],
        )],
    );
    let qlmm_mod = import_onnx_bytes(&qlmm_bytes).expect("import QLinearMatMul");
    qlmm_mod.verify_strict().expect("verify QLinearMatMul");
    let a_in = vec![1.0_f32];
    let eval_mm = castforge::codegen::evaluate_module(&qlmm_mod, std::slice::from_ref(&a_in))
        .expect("eval QLinearMatMul");
    assert_approx_eq(&eval_mm[0], &expected_4, 1e-5, "eval QLinearMatMul RNE");
    let c_mm = run_c99_1in_1out(&qlmm_mod, "int8_t", "int8_t", &a_in, 4, "qlmm");
    assert_approx_eq(&c_mm, &expected_4, 1e-5, "C99 QLinearMatMul RNE");
    let rs_mm = run_rust_1in_1out(&qlmm_mod, "i8", "i8", &a_in, 4, "qlmm");
    assert_approx_eq(&rs_mm, &expected_4, 1e-5, "Rust QLinearMatMul RNE");
    let wgsl_mm = castforge::codegen::emit_wgsl_module(&qlmm_mod).expect("emit WGSL QLMM");
    assert!(wgsl_mm.contains("round("), "WGSL QLMM must emit round()");

    // 4. QLinearConv: 1x1 conv with x=[15, 25, 18, -18] (x_scale=0.1), w=[1] (w_scale=1.0),
    //    y_scale=1.0 -> [1.5, 2.5, 1.8, -1.8] -> [2, 2, 2, -2].
    let qlc_bytes = enc_model(
        "qlc_rne",
        &[enc_value_info("x", 3, &[1, 1, 1, 4])],
        &[enc_value_info("y", 3, &[1, 1, 1, 4])],
        &[
            enc_tensor_f32("x_sc", &[1], &[0.1]),
            enc_tensor_raw("x_zp", 3, &[1], &[0u8]),
            enc_tensor_raw("w", 3, &[1, 1, 1, 1], &[1u8]),
            enc_tensor_f32("w_sc", &[1], &[1.0]),
            enc_tensor_raw("w_zp", 3, &[1], &[0u8]),
            enc_tensor_f32("y_sc", &[1], &[1.0]),
            enc_tensor_raw("y_zp", 3, &[1], &[0u8]),
        ],
        &[enc_node(
            "QLinearConv",
            "qlc0",
            &["x", "x_sc", "x_zp", "w", "w_sc", "w_zp", "y_sc", "y_zp"],
            &["y"],
            &[],
        )],
    );
    let qlc_mod = import_onnx_bytes(&qlc_bytes).expect("import QLinearConv");
    qlc_mod.verify_strict().expect("verify QLinearConv");
    let x_conv = vec![15.0_f32, 25.0, 18.0, -18.0];
    let eval_conv = castforge::codegen::evaluate_module(&qlc_mod, std::slice::from_ref(&x_conv))
        .expect("eval QLinearConv");
    assert_approx_eq(&eval_conv[0], &expected_4, 1e-5, "eval QLinearConv RNE");
    let c_conv = run_c99_1in_1out(&qlc_mod, "int8_t", "int8_t", &x_conv, 4, "qlc");
    assert_approx_eq(&c_conv, &expected_4, 1e-5, "C99 QLinearConv RNE");
    let rs_conv = run_rust_1in_1out(&qlc_mod, "i8", "i8", &x_conv, 4, "qlc");
    assert_approx_eq(&rs_conv, &expected_4, 1e-5, "Rust QLinearConv RNE");
    let wgsl_conv = castforge::codegen::emit_wgsl_module(&qlc_mod).expect("emit WGSL QLC");
    assert!(wgsl_conv.contains("round("), "WGSL QLC must emit round()");
}

#[test]
fn test_quantize_linear_inferred_uint4_clamps_above_15_to_15() {
    // QuantizeLinear WITHOUT output_dtype attribute and WITH UINT4 (code 21) y_zero_point.
    // Values > 15 must clamp to 15 (not 255).
    let model = enc_model(
        "ql_inferred_u4",
        &[enc_value_info("x", 1, &[6])],
        &[enc_value_info("y", 21, &[6])],
        &[
            enc_tensor_f32("sc", &[1], &[1.0]),
            enc_tensor_raw("zp", 21, &[1], &[0x00]),
        ],
        &[enc_node(
            "QuantizeLinear",
            "ql_u4_inferred",
            &["x", "sc", "zp"],
            &["y"],
            &[],
        )],
    );
    let module = import_onnx_bytes(&model).expect("import inferred UINT4 QuantizeLinear");
    module.verify_strict().expect("verify inferred UINT4 QL");
    let mlir_text = print_mlir(&module);
    assert!(
        mlir_text.contains("tensor<6xui4>"),
        "expected inferred ui4 output type in MLIR:\n{mlir_text}"
    );

    let x_vals = vec![-5.0_f32, 0.5, 1.5, 15.0, 20.0, 200.0];
    let expected = vec![0.0_f32, 0.0, 2.0, 15.0, 15.0, 15.0];
    let eval_out = castforge::codegen::evaluate_module(&module, std::slice::from_ref(&x_vals))
        .expect("eval inferred UINT4 QL");
    assert_approx_eq(&eval_out[0], &expected, 1e-5, "eval inferred UINT4 clamp");
    let c_out = run_c99_1in_1out(&module, "float", "uint8_t", &x_vals, 6, "inferred_u4");
    assert_approx_eq(&c_out, &expected, 1e-5, "C99 inferred UINT4 clamp");
    let rs_out = run_rust_1in_1out(&module, "f32", "u8", &x_vals, 6, "inferred_u4");
    assert_approx_eq(&rs_out, &expected, 1e-5, "Rust inferred UINT4 clamp");
    let wgsl_out = castforge::codegen::emit_wgsl_module(&module).expect("emit WGSL UINT4");
    assert!(
        wgsl_out.contains("trunc(") && wgsl_out.contains("15.0"),
        "WGSL must clamp ui4 Convert to 15.0:\n{wgsl_out}"
    );
}

#[test]
fn test_round_nearest_even_mlir_bytecode_cse_and_onnx_roundtrip() {
    let mlir = r#"
module @rne_pipeline {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xui4> {
    %r1 = stablehlo.round_nearest_even %x : tensor<4xf32>
    %r2 = stablehlo.round_nearest_even %x : tensor<4xf32>
    %sum = stablehlo.add %r1, %r2 : tensor<4xf32>
    %q = stablehlo.convert %sum : (tensor<4xf32>) -> tensor<4xui4>
    func.return %q : tensor<4xui4>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("parse round_nearest_even + ui4 MLIR");
    module.verify_strict().expect("verify_strict");

    // Printer round-trip
    let printed = print_mlir(&module);
    assert!(printed.contains("stablehlo.round_nearest_even"));
    assert!(printed.contains("tensor<4xui4>"));
    let reparsed = parse_mlir(&printed).expect("reparse printed MLIR");
    reparsed.verify_strict().expect("verify reparsed");

    // Bytecode round-trip
    let bc = castforge::ir::bytecode::write_mlir_bytecode(&module).expect("write bytecode");
    let from_bc = castforge::ir::bytecode::parse_mlir_bytecode(&bc).expect("read bytecode");
    from_bc.verify_strict().expect("verify from bytecode");
    let bc_text = print_mlir(&from_bc);
    assert!(bc_text.contains("stablehlo.round_nearest_even"));
    assert!(bc_text.contains("tensor<4xui4>"));

    // CSE deduplicates duplicate round_nearest_even
    let registry = castforge::passes::PassRegistry::with_builtin_passes();
    let mut pm =
        castforge::passes::PassManager::from_pipeline_str(&registry, "cse").expect("build cse pm");
    pm.run(&mut module).expect("run CSE");
    let rne_count = module
        .live_ops()
        .into_iter()
        .filter(|&id| module.ops[id].is_op("stablehlo", "round_nearest_even"))
        .count();
    assert_eq!(rne_count, 1, "CSE should deduplicate round_nearest_even");

    // Binary ONNX export & re-import round-trip (Round + Cast to UINT4)
    let onnx_bytes = export_onnx_bytes(&module).expect("export ONNX Round + UINT4");
    let reimported = import_onnx_bytes(&onnx_bytes).expect("reimport ONNX Round + UINT4");
    reimported.verify_strict().expect("verify reimported ONNX");
    let x = vec![1.5_f32, 2.5, 4.4, 9.0];
    let eval_orig =
        castforge::codegen::evaluate_module(&module, std::slice::from_ref(&x)).expect("eval orig");
    let eval_rt = castforge::codegen::evaluate_module(&reimported, std::slice::from_ref(&x))
        .expect("eval roundtrip");
    // round([1.5, 2.5, 4.4, 9.0]) = [2, 2, 4, 9]; *2 = [4, 4, 8, 18]; clamp ui4 -> [4, 4, 8, 15]
    let expected = vec![4.0_f32, 4.0, 8.0, 15.0];
    assert_approx_eq(&eval_orig[0], &expected, 1e-5, "eval orig RNE+ui4");
    assert_approx_eq(&eval_rt[0], &expected, 1e-5, "eval ONNX roundtrip RNE+ui4");
}

#[test]
fn test_pr237_review_hardening_and_edge_cases() {
    // 1. AveragePool ceil_mode=1 clamping: in=3, k=2, s=2, pads=[1,1] => out_d=2 (not 3), no NaN.
    let avg_ceil_bytes = enc_model(
        "avg_ceil_clamp",
        &[enc_value_info("x", 1, &[1, 1, 3, 3])],
        &[enc_value_info("y", 1, &[1, 1, 2, 2])],
        &[],
        &[enc_node(
            "AveragePool",
            "ap",
            &["x"],
            &["y"],
            &[
                enc_attr_ints("kernel_shape", &[2, 2]),
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_ints("pads", &[1, 1, 1, 1]),
                enc_attr_i64("ceil_mode", 1),
                enc_attr_i64("count_include_pad", 0),
            ],
        )],
    );
    let avg_ceil_mod = import_onnx_bytes(&avg_ceil_bytes).expect("import avg ceil clamp");
    assert!(avg_ceil_mod.verify_strict().is_ok());
    let avg_in: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let avg_out = castforge::codegen::evaluate_module(&avg_ceil_mod, &[avg_in]).expect("eval");
    assert_eq!(avg_out[0].len(), 4);
    assert!(avg_out[0].iter().all(|v| v.is_finite()));

    // 2. AveragePool with explicit all-padding window avoids 0/0 = NaN.
    let avg_allpad_bytes = enc_model(
        "avg_allpad",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 3, 3])],
        &[],
        &[enc_node(
            "AveragePool",
            "ap_pad",
            &["x"],
            &["y"],
            &[
                enc_attr_ints("kernel_shape", &[2, 2]),
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_ints("pads", &[2, 2, 2, 2]),
                enc_attr_i64("count_include_pad", 0),
            ],
        )],
    );
    let avg_allpad_mod = import_onnx_bytes(&avg_allpad_bytes).expect("import avg allpad");
    assert!(avg_allpad_mod.verify_strict().is_ok());
    let allpad_out =
        castforge::codegen::evaluate_module(&avg_allpad_mod, &[vec![1.0, 2.0, 3.0, 4.0]])
            .expect("eval allpad");
    assert!(allpad_out[0].iter().all(|v| v.is_finite()));
    assert_eq!(allpad_out[0][0], 0.0);

    // 3. MaxPool preserves -f32::MAX (init is -inf, not -3.402823e38).
    let max_neg_bytes = enc_model(
        "max_neg_extreme",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 1, 1])],
        &[],
        &[enc_node(
            "MaxPool",
            "mp",
            &["x"],
            &["y"],
            &[enc_attr_ints("kernel_shape", &[2, 2])],
        )],
    );
    let max_neg_mod = import_onnx_bytes(&max_neg_bytes).expect("import max neg");
    let max_neg_out =
        castforge::codegen::evaluate_module(&max_neg_mod, &[vec![-f32::MAX; 4]]).expect("eval");
    assert_eq!(max_neg_out[0], vec![-f32::MAX]);

    // 4. Reject AveragePool/GlobalAveragePool on integer dtype and ceil_mode+SAME_UPPER.
    let avg_int_bytes = enc_model(
        "avg_int",
        &[enc_value_info("x", 6, &[1, 1, 2, 2])],
        &[enc_value_info("y", 6, &[1, 1, 1, 1])],
        &[],
        &[enc_node(
            "AveragePool",
            "ap_i32",
            &["x"],
            &["y"],
            &[enc_attr_ints("kernel_shape", &[2, 2])],
        )],
    );
    assert!(import_onnx_bytes(&avg_int_bytes).is_err());
    let gap_int_bytes = enc_model(
        "gap_int",
        &[enc_value_info("x", 6, &[1, 1, 2, 2])],
        &[enc_value_info("y", 6, &[1, 1, 1, 1])],
        &[],
        &[enc_node("GlobalAveragePool", "gap", &["x"], &["y"], &[])],
    );
    assert!(import_onnx_bytes(&gap_int_bytes).is_err());
    let ceil_same_bytes = enc_model(
        "ceil_same",
        &[enc_value_info("x", 1, &[1, 1, 3, 3])],
        &[enc_value_info("y", 1, &[1, 1, 2, 2])],
        &[],
        &[enc_node(
            "MaxPool",
            "mp_cs",
            &["x"],
            &["y"],
            &[
                enc_attr_ints("kernel_shape", &[2, 2]),
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_str("auto_pad", "SAME_UPPER"),
                enc_attr_i64("ceil_mode", 1),
            ],
        )],
    );
    assert!(import_onnx_bytes(&ceil_same_bytes).is_err());

    // 5. ConvTranspose SAME_UPPER with total_pad < 0 (in=4, k=1, s=2 -> out=8).
    let ct_w1 = enc_tensor_f32("w", &[1, 1, 1, 1], &[2.0]);
    let ct_same_bytes = enc_model(
        "ct_same_neg_pad",
        &[enc_value_info("x", 1, &[1, 1, 4, 4])],
        &[enc_value_info("y", 1, &[1, 1, 8, 8])],
        &[ct_w1],
        &[enc_node(
            "ConvTranspose",
            "ct0",
            &["x", "w"],
            &["y"],
            &[
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_str("auto_pad", "SAME_UPPER"),
            ],
        )],
    );
    let ct_same_mod = import_onnx_bytes(&ct_same_bytes).expect("import ct SAME_UPPER neg pad");
    assert!(ct_same_mod.verify_strict().is_ok());
    let ct_same_out =
        castforge::codegen::evaluate_module(&ct_same_mod, &[vec![1.0; 16]]).expect("eval");
    assert_eq!(ct_same_out[0].len(), 64);

    // 6. ConvTranspose non-depthwise group > 1 (c_in=4, c_out=4, group=2 => c_in_g=2, w_out_g=2).
    // W shape [4, 2, 1, 1]: group 0 maps in[0,1]->out[0,1], group 1 maps in[2,3]->out[2,3].
    let ct_gw_vals = vec![
        1.0, 2.0, // in 0 -> out 0, 1
        3.0, 4.0, // in 1 -> out 0, 1
        5.0, 6.0, // in 2 -> out 2, 3
        7.0, 8.0, // in 3 -> out 2, 3
    ];
    let ct_gw = enc_tensor_f32("gw", &[4, 2, 1, 1], &ct_gw_vals);
    let ct_grp_bytes = enc_model(
        "ct_group2",
        &[enc_value_info("x", 1, &[1, 4, 1, 1])],
        &[enc_value_info("y", 1, &[1, 4, 1, 1])],
        &[ct_gw],
        &[enc_node(
            "ConvTranspose",
            "ctg",
            &["x", "gw"],
            &["y"],
            &[enc_attr_i64("group", 2)],
        )],
    );
    let ct_grp_mod = import_onnx_bytes(&ct_grp_bytes).expect("import non-depthwise group>1 CT");
    assert!(ct_grp_mod.verify_strict().is_ok());
    // x = [1, 2, 3, 4]
    // out[0] = 1*1 + 2*3 = 7, out[1] = 1*2 + 2*4 = 10
    // out[2] = 3*5 + 4*7 = 43, out[3] = 3*6 + 4*8 = 50
    let ct_grp_out = castforge::codegen::evaluate_module(&ct_grp_mod, &[vec![1.0, 2.0, 3.0, 4.0]])
        .expect("eval group>1 CT");
    assert_approx_eq(&ct_grp_out[0], &[7.0, 10.0, 43.0, 50.0], 1e-5, "group>1 CT");
    assert_c_and_rust_codegen(&ct_grp_mod, "group>1 CT");

    // 7. Resize half_pixel_symmetric formula + DoS caps + unsupported attr rejections.
    let sc_hps = enc_tensor_f32("sc_hps", &[4], &[1.0, 1.0, 1.0, 2.0]);
    let rsz_hps_bytes = enc_model(
        "rsz_hps",
        &[enc_value_info("x", 1, &[1, 1, 1, 4])],
        &[enc_value_info("y", 1, &[1, 1, 1, 8])],
        &[sc_hps],
        &[enc_node(
            "Resize",
            "r0",
            &["x", "", "sc_hps"],
            &["y"],
            &[
                enc_attr_str("mode", "linear"),
                enc_attr_str("coordinate_transformation_mode", "half_pixel_symmetric"),
            ],
        )],
    );
    let rsz_hps_mod = import_onnx_bytes(&rsz_hps_bytes).expect("import half_pixel_symmetric");
    let rsz_hps_out =
        castforge::codegen::evaluate_module(&rsz_hps_mod, &[vec![0.0, 1.0, 2.0, 3.0]])
            .expect("eval half_pixel_symmetric");
    // For 4 -> 8 with scale=2.0, adjustment = 8/(4*2) = 1.0, offset = 0.0 (same as half_pixel).
    assert_approx_eq(
        &rsz_hps_out[0],
        &[0.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.0],
        1e-5,
        "half_pixel_symmetric",
    );

    // Huge scale OOM guard
    let sc_huge = enc_tensor_f32("sc_huge", &[4], &[1.0, 1.0, 1e30, 1.0]);
    let rsz_oom_bytes = enc_model(
        "rsz_oom",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 2, 2])],
        &[sc_huge],
        &[enc_node(
            "Resize",
            "r_oom",
            &["x", "", "sc_huge"],
            &["y"],
            &[],
        )],
    );
    assert!(import_onnx_bytes(&rsz_oom_bytes).is_err());

    // Unsupported mode="bilinear" and antialias=1 rejected
    let sc_ok = enc_tensor_f32("sc_ok", &[4], &[1.0, 1.0, 2.0, 2.0]);
    let rsz_bilin_bytes = enc_model(
        "rsz_bilin",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 4, 4])],
        std::slice::from_ref(&sc_ok),
        &[enc_node(
            "Resize",
            "r_b",
            &["x", "", "sc_ok"],
            &["y"],
            &[enc_attr_str("mode", "bilinear")],
        )],
    );
    assert!(import_onnx_bytes(&rsz_bilin_bytes).is_err());
    let rsz_aa_bytes = enc_model(
        "rsz_aa",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 4, 4])],
        &[sc_ok],
        &[enc_node(
            "Resize",
            "r_aa",
            &["x", "", "sc_ok"],
            &["y"],
            &[enc_attr_i64("antialias", 1)],
        )],
    );
    let rsz_aa_mod = import_onnx_bytes(&rsz_aa_bytes).expect("Resize antialias=1 should succeed");
    assert!(rsz_aa_mod.verify_strict().is_ok());

    // 8. Non-4D Conv rejected, invalid Conv bias rejected.
    let w_3d = enc_tensor_f32("w3", &[2, 1, 3], &[1.0; 6]);
    let conv_3d_bytes = enc_model(
        "conv_3d",
        &[enc_value_info("x", 1, &[1, 1, 5])],
        &[enc_value_info("y", 1, &[1, 2, 3])],
        &[w_3d],
        &[enc_node("Conv", "c3", &["x", "w3"], &["y"], &[])],
    );
    assert!(import_onnx_bytes(&conv_3d_bytes).is_err());

    let w_4d = enc_tensor_f32("w4", &[2, 1, 1, 1], &[1.0, 2.0]);
    let bad_bias = enc_tensor_f32("bb", &[3], &[0.0, 0.0, 0.0]);
    let conv_bad_bias_bytes = enc_model(
        "conv_bad_bias",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 2, 2, 2])],
        &[w_4d, bad_bias],
        &[enc_node("Conv", "cb", &["x", "w4", "bb"], &["y"], &[])],
    );
    assert!(
        import_onnx_bytes(&conv_bad_bias_bytes).is_err(),
        "Conv must reject mismatched bias shape"
    );

    // 8b. ConvTranspose negative total_pad on explicit output_shape, output_shape+VALID mismatch,
    //     SAME_LOWER k=1 s=2 pixel anchoring, Resize identity+invalid coord_mode, fractional
    //     half_pixel_symmetric, and export_onnx_bytes negative pad / non-positive attr rejections.
    let ct_w_os = enc_tensor_f32("w_os", &[1, 1, 2, 2], &[1.0; 4]);
    let ct_oversized_os = enc_model(
        "ct_oversized_os",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 10, 10])],
        std::slice::from_ref(&ct_w_os),
        &[enc_node(
            "ConvTranspose",
            "ct_os",
            &["x", "w_os"],
            &["y"],
            &[
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_ints("output_shape", &[10, 10]),
            ],
        )],
    );
    assert!(
        import_onnx_bytes(&ct_oversized_os).is_err(),
        "ConvTranspose must reject oversized explicit output_shape"
    );

    let ct_valid_os = enc_model(
        "ct_valid_os",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 3, 3])],
        &[ct_w_os],
        &[enc_node(
            "ConvTranspose",
            "ct_vos",
            &["x", "w_os"],
            &["y"],
            &[
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_str("auto_pad", "VALID"),
                enc_attr_ints("output_shape", &[3, 3]),
            ],
        )],
    );
    assert!(
        import_onnx_bytes(&ct_valid_os).is_err(),
        "ConvTranspose must reject VALID auto_pad when output_shape requires padding"
    );

    let ct_sl_w = enc_tensor_f32("w_sl", &[1, 1, 1, 1], &[3.0]);
    let ct_same_lower = enc_model(
        "ct_same_lower_k1_s2",
        &[enc_value_info("x", 1, &[1, 1, 1, 2])],
        &[enc_value_info("y", 1, &[1, 1, 2, 4])],
        &[ct_sl_w],
        &[enc_node(
            "ConvTranspose",
            "ct_sl",
            &["x", "w_sl"],
            &["y"],
            &[
                enc_attr_ints("strides", &[2, 2]),
                enc_attr_str("auto_pad", "SAME_LOWER"),
            ],
        )],
    );
    let ct_sl_mod = import_onnx_bytes(&ct_same_lower).expect("import SAME_LOWER k=1 s=2");
    assert!(ct_sl_mod.verify_strict().is_ok());
    let ct_sl_out = castforge::codegen::evaluate_module(&ct_sl_mod, &[vec![1.0, 2.0]]).unwrap();
    // Anchored at index 0 (no left shift): row 0 = [3, 0, 6, 0], row 1 = [0, 0, 0, 0].
    assert_approx_eq(
        &ct_sl_out[0],
        &[3.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        1e-5,
        "SAME_LOWER k=1 s=2 anchored",
    );

    let sc_id = enc_tensor_f32("sc_id", &[4], &[1.0, 1.0, 1.0, 1.0]);
    let rsz_id_bad_mode = enc_model(
        "rsz_id_bad_mode",
        &[enc_value_info("x", 1, &[1, 1, 2, 2])],
        &[enc_value_info("y", 1, &[1, 1, 2, 2])],
        &[sc_id],
        &[enc_node(
            "Resize",
            "r_bad",
            &["x", "", "sc_id"],
            &["y"],
            &[enc_attr_str(
                "coordinate_transformation_mode",
                "tf_crop_and_resize",
            )],
        )],
    );
    assert!(
        import_onnx_bytes(&rsz_id_bad_mode).is_err(),
        "Resize must validate coord_mode even when scales are identity"
    );

    // Fractional scale half_pixel_symmetric (in=3, scale=1.5 -> out=4, adj=4/4.5 != 1.0).
    let sc_hps_frac = enc_tensor_f32("sc_hps_frac", &[4], &[1.0, 1.0, 1.0, 1.5]);
    let rsz_hps_frac = enc_model(
        "rsz_hps_frac",
        &[enc_value_info("x", 1, &[1, 1, 1, 3])],
        &[enc_value_info("y", 1, &[1, 1, 1, 4])],
        &[sc_hps_frac],
        &[enc_node(
            "Resize",
            "r_hpsf",
            &["x", "", "sc_hps_frac"],
            &["y"],
            &[
                enc_attr_str("mode", "linear"),
                enc_attr_str("coordinate_transformation_mode", "half_pixel_symmetric"),
            ],
        )],
    );
    let rsz_frac_mod = import_onnx_bytes(&rsz_hps_frac).expect("import fractional hps resize");
    let rsz_frac_out =
        castforge::codegen::evaluate_module(&rsz_frac_mod, &[vec![10.0, 20.0, 30.0]]).unwrap();
    let expected_frac: Vec<f32> = (0..4)
        .map(|i| {
            let adj = 4.0_f64 / (3.0 * 1.5);
            let offset = 1.5 * (1.0 - adj);
            let x = (offset + (f64::from(i) + 0.5) / 1.5 - 0.5).clamp(0.0, 2.0);
            let lo = x.floor() as usize;
            let hi = (lo + 1).min(2);
            let t = x - lo as f64;
            let vals = [10.0_f64, 20.0, 30.0];
            (vals[lo] * (1.0 - t) + vals[hi] * t) as f32
        })
        .collect();
    assert_approx_eq(
        &rsz_frac_out[0],
        &expected_frac,
        1e-4,
        "fractional half_pixel_symmetric",
    );

    // 9. LoopIR + WGSL handle standard ReduceWindow, direct WGSL fails closed when LoopIR
    //    rejects base_dilations != 1, ONNX exporter rejects non-identity init_value, and
    //    verifier rejects wrong-typed optional attributes.
    let rw_mlir = concat!(
        "module @rw_test {\n",
        "  func.func @main(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x2x2xf32> {\n",
        "    %init = stablehlo.constant dense<-inf> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.maximum {",
        "window_dimensions = [1, 1, 2, 2], window_strides = [1, 1, 2, 2], ",
        "padding = [0, 0, 0, 0, 0, 0, 0, 0]} : ",
        "(tensor<1x1x4x4xf32>, tensor<f32>) -> tensor<1x1x2x2xf32>\n",
        "    return %y : tensor<1x1x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_mod = parse_mlir(rw_mlir).expect("parse rw_mlir");
    assert!(rw_mod.verify_strict().is_ok());
    let loop_mod = castforge::passes::try_lower_to_loop_ir(
        &rw_mod,
        &castforge::codegen::TargetConfig::default(),
    )
    .expect("LoopIR strict lowering of ReduceWindow");
    assert_eq!(loop_mod.kernels.len(), 1);
    assert!(
        castforge::codegen::emit_wgsl_module(&rw_mod).is_ok(),
        "WGSL via LoopIR should succeed on standard ReduceWindow"
    );
    // dense<-inf> roundtrips cleanly through both MLIR bytecode and ONNX export/re-import.
    let rw_bc = castforge::ir::write_mlir_bytecode(&rw_mod).expect("write rw bytecode");
    let rw_bc_mod = castforge::ir::parse_mlir_bytecode(&rw_bc).expect("read rw bytecode");
    assert!(rw_bc_mod.verify_strict().is_ok());
    let rw_onnx = export_onnx_bytes(&rw_mod).expect("export dense<-inf> maxpool ONNX");
    let rw_reimported = import_onnx_bytes(&rw_onnx).expect("reimport dense<-inf> maxpool ONNX");
    assert!(rw_reimported.verify_strict().is_ok());
    let rw_in: Vec<f32> = (0..16)
        .map(|i| if i == 0 { -f32::MAX } else { i as f32 })
        .collect();
    let rw_orig_out =
        castforge::codegen::evaluate_module(&rw_mod, std::slice::from_ref(&rw_in)).unwrap();
    let rw_bc_out =
        castforge::codegen::evaluate_module(&rw_bc_mod, std::slice::from_ref(&rw_in)).unwrap();
    let rw_re_out = castforge::codegen::evaluate_module(&rw_reimported, &[rw_in]).unwrap();
    assert_approx_eq(
        &rw_bc_out[0],
        &rw_orig_out[0],
        1e-5,
        "rw bytecode roundtrip",
    );
    assert_approx_eq(&rw_re_out[0], &rw_orig_out[0], 1e-5, "rw onnx roundtrip");

    // Negative padding and non-positive window/stride are rejected by ONNX pooling export.
    let rw_neg_pad_mlir = concat!(
        "module @rw_neg_pad {\n",
        "  func.func @main(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x1x2xf32> {\n",
        "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.add {",
        "window_dimensions = [1, 1, 2, 2], window_strides = [1, 1, 2, 2], ",
        "padding = [0, 0, 0, 0, -1, 0, 0, 0]} : ",
        "(tensor<1x1x4x4xf32>, tensor<f32>) -> tensor<1x1x1x2xf32>\n",
        "    return %y : tensor<1x1x1x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_neg_pad = parse_mlir(rw_neg_pad_mlir).expect("parse rw_neg_pad");
    assert!(
        export_onnx_bytes(&rw_neg_pad).is_err(),
        "ONNX export must reject negative reduce_window padding"
    );
    let rw_zero_win_mlir = concat!(
        "module @rw_zero_win {\n",
        "  func.func @main(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x2x2xf32> {\n",
        "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.add {",
        "window_dimensions = [1, 1, 0, 2], window_strides = [1, 1, 2, 2], ",
        "padding = [0, 0, 0, 0, 0, 0, 0, 0]} : ",
        "(tensor<1x1x4x4xf32>, tensor<f32>) -> tensor<1x1x2x2xf32>\n",
        "    return %y : tensor<1x1x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_zero_win = parse_mlir(rw_zero_win_mlir).expect("parse rw_zero_win");
    assert!(
        export_onnx_bytes(&rw_zero_win).is_err(),
        "ONNX export must reject non-positive reduce_window window dimension"
    );

    let rw_bdil_mlir = concat!(
        "module @rw_bdil {\n",
        "  func.func @main(%x: tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32> {\n",
        "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.add {",
        "window_dimensions = [1, 1, 2, 1], window_strides = [1, 1, 1, 1], ",
        "base_dilations = [1, 1, 2, 1], padding = [0, 0, 0, 0, 0, 0, 0, 0]} : ",
        "(tensor<1x1x2x2xf32>, tensor<f32>) -> tensor<1x1x2x2xf32>\n",
        "    return %y : tensor<1x1x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_bdil = parse_mlir(rw_bdil_mlir).expect("parse rw_bdil");
    assert!(rw_bdil.verify_strict().is_ok());
    assert!(
        castforge::codegen::emit_wgsl_module(&rw_bdil).is_err(),
        "WGSL must fail closed on ReduceWindow falling through LoopIR"
    );

    let rw_bad_init_mlir = concat!(
        "module @rw_bad_init {\n",
        "  func.func @main(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x2x2xf32> {\n",
        "    %init = stablehlo.constant dense<5.0> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.add {",
        "window_dimensions = [1, 1, 2, 2], window_strides = [1, 1, 2, 2], ",
        "padding = [0, 0, 0, 0, 0, 0, 0, 0]} : ",
        "(tensor<1x1x4x4xf32>, tensor<f32>) -> tensor<1x1x2x2xf32>\n",
        "    return %y : tensor<1x1x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_bad_init = parse_mlir(rw_bad_init_mlir).expect("parse bad init");
    assert!(
        export_onnx_bytes(&rw_bad_init).is_err(),
        "ONNX export must reject non-identity init_value"
    );

    let rw_bad_attr_mlir = concat!(
        "module @rw_bad_attr {\n",
        "  func.func @main(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x2x2xf32> {\n",
        "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.add {",
        "window_dimensions = [1, 1, 2, 2], window_strides = \"bad\"} : ",
        "(tensor<1x1x4x4xf32>, tensor<f32>) -> tensor<1x1x2x2xf32>\n",
        "    return %y : tensor<1x1x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_bad_attr = parse_mlir(rw_bad_attr_mlir).expect("parse bad attr");
    assert!(
        rw_bad_attr.verify_strict().is_err(),
        "verifier must reject wrong-typed optional attribute"
    );

    // 10. ReduceWindow with non-zero batch high padding uses general N-D fallback in C99/Rust.
    let rw_bpad_mlir = concat!(
        "module @rw_bpad {\n",
        "  func.func @main(%x: tensor<1x1x2x2xf32>) -> tensor<2x1x2x2xf32> {\n",
        "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %y = stablehlo.reduce_window(%x init: %init) applies stablehlo.add {",
        "window_dimensions = [1, 1, 1, 1], window_strides = [1, 1, 1, 1], ",
        "padding = [0, 1, 0, 0, 0, 0, 0, 0]} : ",
        "(tensor<1x1x2x2xf32>, tensor<f32>) -> tensor<2x1x2x2xf32>\n",
        "    return %y : tensor<2x1x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rw_bpad = parse_mlir(rw_bpad_mlir).expect("parse rw_bpad");
    assert!(rw_bpad.verify_strict().is_ok());
    let bpad_eval =
        castforge::codegen::evaluate_module(&rw_bpad, &[vec![1.0, 2.0, 3.0, 4.0]]).expect("eval");
    assert_approx_eq(
        &bpad_eval[0],
        &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        1e-5,
        "batch high pad",
    );
    assert_c_and_rust_compile(&rw_bpad, "reduce_window batch high pad");
}

#[test]
fn test_export_interior_pad_and_conv_transpose_roundtrip_eval_parity() {
    // 1. Direct stablehlo.pad with interior_padding + positive and negative edge padding.
    // Input [2, 3]: [[1, 2, 3], [4, 5, 6]], fill = -1.0
    // interior = [1, 1] -> [3, 5]:
    //   [1, -1, 2, -1, 3]
    //   [-1, -1, -1, -1, -1]
    //   [4, -1, 5, -1, 6]
    // edge_low = [1, -1], edge_high = [0, 1] -> [4, 5]:
    //   row 0 (pad): [-1, -1, -1, -1, -1]
    //   row 1:       [-1,  2, -1,  3, -1]
    //   row 2:       [-1, -1, -1, -1, -1]
    //   row 3:       [-1,  5, -1,  6, -1]
    let pad_mlir = concat!(
        "module @pad_rt {\n",
        "  func.func @main(%x: tensor<2x3xf32>) -> tensor<4x5xf32> {\n",
        "    %pv = stablehlo.constant dense<-1.0> : tensor<f32>\n",
        "    %y = stablehlo.pad %x, %pv {edge_padding_low = [1, -1], ",
        "edge_padding_high = [0, 1], interior_padding = [1, 1]} : ",
        "(tensor<2x3xf32>, tensor<f32>) -> tensor<4x5xf32>\n",
        "    return %y : tensor<4x5xf32>\n",
        "  }\n",
        "}\n",
    );
    let pad_mod = parse_mlir(pad_mlir).expect("parse pad_rt");
    assert!(pad_mod.verify_strict().is_ok());
    let x_pad = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let expected_pad = castforge::codegen::evaluate_module(&pad_mod, std::slice::from_ref(&x_pad))
        .expect("eval original pad_rt");
    let pad_onnx = export_onnx_bytes(&pad_mod).expect("export pad_rt to onnx");
    let pad_reimp = import_onnx_bytes(&pad_onnx).expect("reimport pad_rt");
    assert!(pad_reimp.verify_strict().is_ok());
    let got_pad =
        castforge::codegen::evaluate_module(&pad_reimp, &[x_pad]).expect("eval reimported pad_rt");
    assert_approx_eq(&got_pad[0], &expected_pad[0], 1e-5, "interior+edge pad rt");

    // 2. Strided grouped 2D ConvTranspose with output_padding round-trip.
    let w = enc_tensor_f32(
        "w",
        &[2, 1, 2, 2],
        &[1.0, 0.5, -0.5, 2.0, 2.0, 1.0, 0.25, -1.0],
    );
    let b = enc_tensor_f32("b", &[2], &[0.5, -0.5]);
    let ct_node = enc_node(
        "ConvTranspose",
        "ct_rt",
        &["x", "w", "b"],
        &["y"],
        &[
            enc_attr_i64("group", 2),
            enc_attr_ints("strides", &[2, 2]),
            enc_attr_ints("output_padding", &[1, 1]),
        ],
    );
    let ct_bytes = enc_model(
        "conv_transpose_rt",
        &[enc_value_info("x", 1, &[1, 2, 2, 2])],
        &[enc_value_info("y", 1, &[1, 2, 5, 5])],
        &[w, b],
        &[ct_node],
    );
    let ct_mod = import_onnx_bytes(&ct_bytes).expect("import grouped ConvTranspose");
    assert!(ct_mod.verify_strict().is_ok());
    let x_ct = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5];
    let expected_ct = castforge::codegen::evaluate_module(&ct_mod, std::slice::from_ref(&x_ct))
        .expect("eval imported ConvTranspose");
    let exported_ct = export_onnx_bytes(&ct_mod).expect("export ConvTranspose to onnx");
    let reimp_ct = import_onnx_bytes(&exported_ct).expect("reimport ConvTranspose");
    assert!(reimp_ct.verify_strict().is_ok());
    let got_ct = castforge::codegen::evaluate_module(&reimp_ct, &[x_ct])
        .expect("eval round-tripped ConvTranspose");
    assert_eq!(got_ct[0].len(), 50);
    assert_approx_eq(
        &got_ct[0],
        &expected_ct[0],
        1e-5,
        "grouped ConvTranspose rt",
    );

    // 3. Strided 2D ConvTranspose with asymmetric strides [2, 3] and asymmetric pads [1, 0, 0, 1].
    let w_asym = enc_tensor_f32(
        "w",
        &[1, 2, 3, 2],
        &[
            1.0, 2.0, -1.0, 0.5, 0.25, -0.75, 0.5, -1.5, 2.0, 1.0, -0.25, 0.75,
        ],
    );
    let ct_asym = enc_node(
        "ConvTranspose",
        "ct_asym",
        &["x", "w"],
        &["y"],
        &[
            enc_attr_ints("strides", &[2, 3]),
            enc_attr_ints("pads", &[1, 0, 0, 1]),
        ],
    );
    // H_out = (2-1)*2 + 3 - 1 - 0 = 4; W_out = (3-1)*3 + 2 - 0 - 1 = 7
    let ct_asym_bytes = enc_model(
        "conv_transpose_asym_rt",
        &[enc_value_info("x", 1, &[1, 1, 2, 3])],
        &[enc_value_info("y", 1, &[1, 2, 4, 7])],
        &[w_asym],
        &[ct_asym],
    );
    let ct_asym_mod = import_onnx_bytes(&ct_asym_bytes).expect("import asym ConvTranspose");
    assert!(ct_asym_mod.verify_strict().is_ok());
    let x_asym = vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0];
    let expected_asym =
        castforge::codegen::evaluate_module(&ct_asym_mod, std::slice::from_ref(&x_asym))
            .expect("eval imported asym ConvTranspose");
    let exported_asym = export_onnx_bytes(&ct_asym_mod).expect("export asym ConvTranspose");
    let reimp_asym = import_onnx_bytes(&exported_asym).expect("reimport asym ConvTranspose");
    assert!(reimp_asym.verify_strict().is_ok());
    let got_asym = castforge::codegen::evaluate_module(&reimp_asym, &[x_asym])
        .expect("eval round-tripped asym ConvTranspose");
    assert_eq!(got_asym[0].len(), 2 * 4 * 7);
    assert_approx_eq(
        &got_asym[0],
        &expected_asym[0],
        1e-5,
        "asym ConvTranspose rt",
    );
}

#[test]
fn test_binary_onnx_pad_opset18_axes_legacy_value_and_hardening() {
    // 1. Opset-18 Pad with `axes` including negative axis (-1 -> axis 2) and constant_value.
    // Input [1, 2, 2], axes = [-1, 0], pads = [1, 0, 2, 1]
    // -> axis 2 gets (low=1, high=2), axis 0 gets (low=0, high=1), axis 1 gets (0, 0)
    // -> output shape [2, 2, 5].
    let pads = enc_tensor_i64("pads", &[4], &[1, 0, 2, 1]);
    let cval = enc_tensor_f32("cval", &[], &[9.0]);
    let axes = enc_tensor_i64("axes", &[2], &[-1, 0]);
    let pad_node = enc_node("Pad", "p_axes", &["x", "pads", "cval", "axes"], &["y"], &[]);
    let model_bytes = enc_model(
        "pad_opset18_axes",
        &[enc_value_info("x", 1, &[1, 2, 2])],
        &[enc_value_info("y", 1, &[2, 2, 5])],
        &[pads, cval, axes],
        &[pad_node],
    );
    let m = import_onnx_bytes(&model_bytes).expect("import opset-18 Pad with axes");
    assert!(m.verify_strict().is_ok());
    let mlir = print_mlir(&m);
    assert!(
        mlir.contains("edge_padding_low = array<i64: 0, 0, 1>"),
        "expected scattered low pads in MLIR:\n{mlir}"
    );
    assert!(
        mlir.contains("edge_padding_high = array<i64: 1, 0, 2>"),
        "expected scattered high pads in MLIR:\n{mlir}"
    );
    let out = castforge::codegen::evaluate_module(&m, &[vec![1.0, 2.0, 3.0, 4.0]])
        .expect("eval opset-18 Pad");
    assert_eq!(
        out[0],
        vec![
            9.0, 1.0, 2.0, 9.0, 9.0, // batch 0, row 0
            9.0, 3.0, 4.0, 9.0, 9.0, // batch 0, row 1
            9.0, 9.0, 9.0, 9.0, 9.0, // batch 1, row 0
            9.0, 9.0, 9.0, 9.0, 9.0, // batch 1, row 1
        ]
    );

    // 2. Legacy opset-10 Pad using `pads` and `value` attributes (no input 1 or input 2).
    let legacy_node = enc_node(
        "Pad",
        "p_legacy",
        &["x"],
        &["y"],
        &[
            enc_attr_ints("pads", &[1, 0, 0, 1]),
            enc_attr_f32("value", -2.5),
        ],
    );
    let legacy_bytes = enc_model(
        "pad_opset10_value",
        &[enc_value_info("x", 1, &[2, 2])],
        &[enc_value_info("y", 1, &[3, 3])],
        &[],
        &[legacy_node],
    );
    let m_legacy = import_onnx_bytes(&legacy_bytes).expect("import legacy opset-10 Pad");
    assert!(m_legacy.verify_strict().is_ok());
    let out_legacy = castforge::codegen::evaluate_module(&m_legacy, &[vec![1.0, 2.0, 3.0, 4.0]])
        .expect("eval legacy Pad");
    assert_approx_eq(
        &out_legacy[0],
        &[-2.5, -2.5, -2.5, 1.0, 2.0, -2.5, 3.0, 4.0, -2.5],
        1e-5,
        "legacy opset-10 Pad value",
    );

    // 3. Reject dynamic `pads` input (error must include node index 0).
    let dyn_pads_node = enc_node("Pad", "p_dyn", &["x", "dyn_pads"], &["y"], &[]);
    let dyn_pads_bytes = enc_model(
        "pad_dyn_pads",
        &[
            enc_value_info("x", 1, &[2, 2]),
            enc_value_info("dyn_pads", 7, &[4]),
        ],
        &[enc_value_info("y", 1, &[2, 2])],
        &[],
        &[dyn_pads_node],
    );
    let err_dyn_pads = import_onnx_bytes(&dyn_pads_bytes).expect_err("must reject dynamic pads");
    let msg = err_dyn_pads.to_string();
    assert!(
        msg.contains("node 0") && msg.contains("pads"),
        "expected node index and pads in error, got: {msg}"
    );

    // 4. Reject missing `pads` (no input 1 and no `pads` attribute).
    let missing_pads_node = enc_node("Pad", "p_miss", &["x"], &["y"], &[]);
    let missing_pads_bytes = enc_model(
        "pad_missing_pads",
        &[enc_value_info("x", 1, &[2, 2])],
        &[enc_value_info("y", 1, &[2, 2])],
        &[],
        &[missing_pads_node],
    );
    let err_missing = import_onnx_bytes(&missing_pads_bytes).expect_err("must reject missing pads");
    assert!(
        err_missing.to_string().contains("node 0"),
        "unexpected error: {err_missing}"
    );

    // 5. Reject dynamic `axes` input (error must include node index 0).
    let const_pads = enc_tensor_i64("pads", &[2], &[1, 1]);
    let dyn_axes_node = enc_node(
        "Pad",
        "p_dyn_ax",
        &["x", "pads", "", "dyn_axes"],
        &["y"],
        &[],
    );
    let dyn_axes_bytes = enc_model(
        "pad_dyn_axes",
        &[
            enc_value_info("x", 1, &[2, 2]),
            enc_value_info("dyn_axes", 7, &[1]),
        ],
        &[enc_value_info("y", 1, &[4, 2])],
        &[const_pads],
        &[dyn_axes_node],
    );
    let err_dyn_axes = import_onnx_bytes(&dyn_axes_bytes).expect_err("must reject dynamic axes");
    let msg_ax = err_dyn_axes.to_string();
    assert!(
        msg_ax.contains("node 0") && msg_ax.contains("axes"),
        "expected node index and axes in error, got: {msg_ax}"
    );

    // 6. Reject duplicate `axes` (e.g. [1, -1] on rank 2 both refer to axis 1).
    let dup_pads = enc_tensor_i64("pads", &[4], &[1, 1, 1, 1]);
    let dup_axes = enc_tensor_i64("axes", &[2], &[1, -1]);
    let dup_node = enc_node("Pad", "p_dup_ax", &["x", "pads", "", "axes"], &["y"], &[]);
    let dup_bytes = enc_model(
        "pad_dup_axes",
        &[enc_value_info("x", 1, &[2, 2])],
        &[enc_value_info("y", 1, &[2, 4])],
        &[dup_pads, dup_axes],
        &[dup_node],
    );
    let err_dup = import_onnx_bytes(&dup_bytes).expect_err("must reject duplicate axes");
    assert!(
        err_dup.to_string().contains("duplicate"),
        "unexpected error: {err_dup}"
    );
}

#[test]
fn test_binary_onnx_tile_hardening_rejects_missing_dynamic_and_wrong_rank_repeats() {
    // 1. Valid constant Tile still succeeds.
    let reps_ok = enc_tensor_i64("reps", &[2], &[2, 3]);
    let tile_ok = enc_node("Tile", "t_ok", &["x", "reps"], &["y"], &[]);
    let bytes_ok = enc_model(
        "tile_ok",
        &[enc_value_info("x", 1, &[1, 2])],
        &[enc_value_info("y", 1, &[2, 6])],
        &[reps_ok],
        &[tile_ok],
    );
    let m_ok = import_onnx_bytes(&bytes_ok).expect("import valid Tile");
    assert!(m_ok.verify_strict().is_ok());

    // 2. Reject missing `repeats` input.
    let tile_miss = enc_node("Tile", "t_miss", &["x"], &["y"], &[]);
    let bytes_miss = enc_model(
        "tile_miss",
        &[enc_value_info("x", 1, &[2, 2])],
        &[enc_value_info("y", 1, &[2, 2])],
        &[],
        &[tile_miss],
    );
    let err_miss = import_onnx_bytes(&bytes_miss).expect_err("must reject missing repeats");
    assert!(
        err_miss.to_string().contains("node 0") && err_miss.to_string().contains("repeats"),
        "unexpected error: {err_miss}"
    );

    // 3. Reject dynamic `repeats` input.
    let tile_dyn = enc_node("Tile", "t_dyn", &["x", "dyn_reps"], &["y"], &[]);
    let bytes_dyn = enc_model(
        "tile_dyn",
        &[
            enc_value_info("x", 1, &[2, 2]),
            enc_value_info("dyn_reps", 7, &[2]),
        ],
        &[enc_value_info("y", 1, &[4, 4])],
        &[],
        &[tile_dyn],
    );
    let err_dyn = import_onnx_bytes(&bytes_dyn).expect_err("must reject dynamic repeats");
    assert!(
        err_dyn.to_string().contains("node 0") && err_dyn.to_string().contains("repeats"),
        "unexpected error: {err_dyn}"
    );

    // 4. Reject wrong-rank `repeats` (length 3 for rank-2 input).
    let reps_bad = enc_tensor_i64("reps", &[3], &[1, 2, 1]);
    let tile_bad = enc_node("Tile", "t_bad", &["x", "reps"], &["y"], &[]);
    let bytes_bad = enc_model(
        "tile_bad_rank",
        &[enc_value_info("x", 1, &[2, 2])],
        &[enc_value_info("y", 1, &[2, 4])],
        &[reps_bad],
        &[tile_bad],
    );
    let err_bad = import_onnx_bytes(&bytes_bad).expect_err("must reject wrong-rank repeats");
    assert!(
        err_bad.to_string().contains("node 0") && err_bad.to_string().contains("rank"),
        "unexpected error: {err_bad}"
    );
}

#[test]
fn test_pr289_floor_ceil_and_bitwise_logical_eval_and_codegen() {
    use castforge::codegen::{emit_wgsl_module, evaluate_module};
    use castforge::ir::parse_mlir;

    // 1. Floor and Ceil on f32
    let fc_mlir = "module @fc_ops {\n\
        func.func @forward(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {\n\
            %f = stablehlo.floor %x : tensor<4xf32>\n\
            %c = stablehlo.ceil %x : tensor<4xf32>\n\
            func.return %f, %c : tensor<4xf32>, tensor<4xf32>\n\
        }\n\
    }\n";
    let fc_mod = parse_mlir(fc_mlir).expect("parse floor/ceil MLIR");
    assert!(fc_mod.verify_strict().is_ok());
    let fc_outs = evaluate_module(&fc_mod, &[vec![-1.7, -0.2, 0.3, 2.9]]).expect("eval floor/ceil");
    assert_eq!(fc_outs[0], vec![-2.0, -1.0, 0.0, 2.0]);
    assert_eq!(fc_outs[1], vec![-1.0, 0.0, 1.0, 3.0]);
    assert_c_and_rust_compile(&fc_mod, "floor/ceil");
    let fc_wgsl = emit_wgsl_module(&fc_mod).expect("emit WGSL floor/ceil");
    assert!(fc_wgsl.contains("floor(") && fc_wgsl.contains("ceil("));

    // 2. Boolean Not / And / Or / Xor on i1
    let bool_mlir = "module @bool_ops {\n\
        func.func @forward(%a: tensor<4xi1>, %b: tensor<4xi1>) \
            -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {\n\
            %n = stablehlo.not %a : tensor<4xi1>\n\
            %an = stablehlo.and %a, %b : tensor<4xi1>\n\
            %or = stablehlo.or %a, %b : tensor<4xi1>\n\
            %xr = stablehlo.xor %a, %b : tensor<4xi1>\n\
            func.return %n, %an, %or, %xr \
                : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>\n\
        }\n\
    }\n";
    let bool_mod = parse_mlir(bool_mlir).expect("parse i1 logic MLIR");
    assert!(bool_mod.verify_strict().is_ok());
    let bool_outs = evaluate_module(
        &bool_mod,
        &[vec![0.0, 0.0, 1.0, 1.0], vec![0.0, 1.0, 0.0, 1.0]],
    )
    .expect("eval i1 logic");
    assert_eq!(bool_outs[0], vec![1.0, 1.0, 0.0, 0.0]);
    assert_eq!(bool_outs[1], vec![0.0, 0.0, 0.0, 1.0]);
    assert_eq!(bool_outs[2], vec![0.0, 1.0, 1.0, 1.0]);
    assert_eq!(bool_outs[3], vec![0.0, 1.0, 1.0, 0.0]);
    assert_c_and_rust_compile(&bool_mod, "i1 logic");
    let bool_wgsl = emit_wgsl_module(&bool_mod).expect("emit WGSL i1 logic");
    assert!(bool_wgsl.contains("select(0u, 1u") || bool_wgsl.contains("select(0.0, 1.0"));

    // 3. Bitwise Not / And / Or / Xor on i32
    let bit_mlir = "module @bit_ops {\n\
        func.func @forward(%a: tensor<4xi32>, %b: tensor<4xi32>) \
            -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {\n\
            %n = stablehlo.not %a : tensor<4xi32>\n\
            %an = stablehlo.and %a, %b : tensor<4xi32>\n\
            %or = stablehlo.or %a, %b : tensor<4xi32>\n\
            %xr = stablehlo.xor %a, %b : tensor<4xi32>\n\
            func.return %n, %an, %or, %xr \
                : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>\n\
        }\n\
    }\n";
    let bit_mod = parse_mlir(bit_mlir).expect("parse i32 bitwise MLIR");
    assert!(bit_mod.verify_strict().is_ok());
    let bit_outs = evaluate_module(
        &bit_mod,
        &[vec![0.0, 5.0, 6.0, 12.0], vec![3.0, 3.0, 10.0, 10.0]],
    )
    .expect("eval i32 bitwise");
    assert_eq!(bit_outs[0], vec![-1.0, -6.0, -7.0, -13.0]);
    assert_eq!(bit_outs[1], vec![0.0, 1.0, 2.0, 8.0]);
    assert_eq!(bit_outs[2], vec![3.0, 7.0, 14.0, 14.0]);
    assert_eq!(bit_outs[3], vec![3.0, 6.0, 12.0, 6.0]);
    assert_c_and_rust_compile(&bit_mod, "i32 bitwise");
    let bit_wgsl = emit_wgsl_module(&bit_mod).expect("emit WGSL i32 bitwise");
    assert!(
        (bit_wgsl.contains("~(") || bit_wgsl.contains("f32(~i32(")) && bit_wgsl.contains(" & "),
        "unexpected WGSL bitwise output:\n{bit_wgsl}"
    );
}

fn run_c_gather_parity(
    c_src: &str,
    tag: &str,
    fn_name: &str,
    data: &[f32],
    idx_i64: Option<&[i64]>,
    idx_f32: Option<&[f32]>,
    out_len: usize,
) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!("cf_gather_c_{tag}_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let c_path = dir.join("harness.c");
    let bin_path = dir.join("harness");

    let data_init: String = data
        .iter()
        .map(|v| format!("{v:.6}f"))
        .collect::<Vec<_>>()
        .join(", ");
    let (idx_decl, idx_arg) = if let Some(ii) = idx_i64 {
        let init: String = ii
            .iter()
            .map(|v| format!("{v}LL"))
            .collect::<Vec<_>>()
            .join(", ");
        (format!("int64_t idx[{}] = {{{init}}};", ii.len()), "idx")
    } else if let Some(ff) = idx_f32 {
        let init: String = ff
            .iter()
            .map(|v| format!("{v:.6}f"))
            .collect::<Vec<_>>()
            .join(", ");
        (format!("float idx[{}] = {{{init}}};", ff.len()), "idx")
    } else {
        panic!("expected idx_i64 or idx_f32");
    };

    let (patched_src, call_name) = if fn_name == "main" {
        (
            c_src
                .replacen("void main(", "void cf_entry(", 1)
                .replace("    main(", "    cf_entry("),
            "cf_entry",
        )
    } else {
        (c_src.to_string(), fn_name)
    };
    let harness = format!(
        "{patched_src}\n\
         #include <stdio.h>\n\
         int main(void) {{\n\
             float data[{}] = {{{data_init}}};\n\
             {idx_decl}\n\
             float out[{out_len}] = {{0}};\n\
             {call_name}(data, {idx_arg}, out);\n\
             for (int i = 0; i < {out_len}; ++i) printf(\"%.6f\\n\", out[i]);\n\
             return 0;\n\
         }}\n",
        data.len()
    );
    std::fs::write(&c_path, harness).expect("write C gather harness");
    let cc_out = Command::new("cc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-pragmas",
        ])
        .arg(&c_path)
        .arg("-lm")
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "C compile failed for {tag}:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&bin_path)
        .output()
        .expect("run C gather binary");
    assert!(run_out.status.success(), "C run failed for {tag}");
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&run_out.stdout)
        .lines()
        .map(|l| l.trim().parse::<f32>().expect("parse C float output"))
        .collect()
}

fn run_rust_gather_parity(
    rs_src: &str,
    tag: &str,
    fn_name: &str,
    data: &[f32],
    idx_i64: Option<&[i64]>,
    idx_f32: Option<&[f32]>,
) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!("cf_gather_rs_{tag}_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let rs_path = dir.join("harness.rs");
    let bin_path = dir.join("harness");

    let data_init: String = data
        .iter()
        .map(|v| format!("{v:.6}_f32"))
        .collect::<Vec<_>>()
        .join(", ");
    let idx_decl = if let Some(ii) = idx_i64 {
        let init: String = ii
            .iter()
            .map(|v| format!("{v}_i64"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("let idx: [i64; {}] = [{init}];", ii.len())
    } else if let Some(ff) = idx_f32 {
        let init: String = ff
            .iter()
            .map(|v| format!("{v:.6}_f32"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("let idx: [f32; {}] = [{init}];", ff.len())
    } else {
        panic!("expected idx_i64 or idx_f32");
    };

    let (patched_src, call_name) = if fn_name == "main" {
        (
            rs_src.replacen("pub fn main(", "pub fn cf_entry(", 1),
            "cf_entry",
        )
    } else {
        (rs_src.to_string(), fn_name)
    };
    let harness = format!(
        "#![allow(unused_variables, unused_mut, unused_parens, clippy::all)]\n\
         {patched_src}\n\
         fn main() {{\n\
             let data: [f32; {}] = [{data_init}];\n\
             {idx_decl}\n\
             let out = {call_name}(&data, &idx);\n\
             for v in out {{ println!(\"{{v:.6}}\"); }}\n\
         }}\n",
        data.len()
    );
    std::fs::write(&rs_path, harness).expect("write Rust gather harness");
    let rc_out = Command::new("rustc")
        .args(["--edition", "2024", "-O"])
        .arg(&rs_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("invoke rustc");
    assert!(
        rc_out.status.success(),
        "rustc failed for {tag}:\n{}",
        String::from_utf8_lossy(&rc_out.stderr)
    );
    let run_out = Command::new(&bin_path)
        .output()
        .expect("run Rust gather binary");
    assert!(run_out.status.success(), "Rust run failed for {tag}");
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&run_out.stdout)
        .lines()
        .map(|l| l.trim().parse::<f32>().expect("parse Rust float output"))
        .collect()
}

#[test]
fn test_gather_elements_and_gather_nd_full_backend_parity() {
    use castforge::codegen::{
        TargetConfig, emit_c_from_loop_ir, emit_c_module, emit_rust_from_loop_ir, emit_rust_module,
        emit_wgsl_module, evaluate_module, try_lower_to_loop_ir,
    };
    use castforge::ir::{import_onnx_bytes, parse_mlir};
    use castforge::passes::{AutodiffPass, Pass};

    let data_3x4: Vec<f32> = (1..=12).map(|v| v as f32).collect();

    // 1. ONNX GatherElements (axis = 1, with negative indices)
    let ge_ax1_bytes = enc_model(
        "ge_ax1",
        &[
            enc_value_info("data", 1, &[3, 4]),
            enc_value_info("idx", 7, &[3, 2]),
        ],
        &[enc_value_info("y", 1, &[3, 2])],
        &[],
        &[enc_node(
            "GatherElements",
            "ge1",
            &["data", "idx"],
            &["y"],
            &[enc_attr_i64("axis", 1)],
        )],
    );
    let ge_ax1_mod = import_onnx_bytes(&ge_ax1_bytes).expect("import GatherElements axis=1");
    assert!(ge_ax1_mod.verify_strict().is_ok());
    // idx = [[3, -4], [-1, 1], [0, -2]] -> col indices [[3, 0], [3, 1], [0, 2]]
    // data rows: [1,2,3,4], [5,6,7,8], [9,10,11,12] -> [4, 1, 8, 6, 9, 11]
    let ge_ax1_idx_i64 = vec![3i64, -4, -1, 1, 0, -2];
    let ge_ax1_idx_f32: Vec<f32> = ge_ax1_idx_i64.iter().map(|&v| v as f32).collect();
    let ge_ax1_expected = vec![4.0, 1.0, 8.0, 6.0, 9.0, 11.0];
    let eval_out = evaluate_module(&ge_ax1_mod, &[data_3x4.clone(), ge_ax1_idx_f32])
        .expect("eval GatherElements axis=1");
    assert_eq!(eval_out[0], ge_ax1_expected);
    let cfg = TargetConfig::default();
    let lm = try_lower_to_loop_ir(&ge_ax1_mod, &cfg).expect("loop_ir GatherElements axis=1");
    let c_src = emit_c_from_loop_ir(&lm).expect("C LoopIR GatherElements axis=1");
    let rs_src = emit_rust_from_loop_ir(&lm).expect("Rust LoopIR GatherElements axis=1");
    let wgsl_src = emit_wgsl_module(&ge_ax1_mod).expect("WGSL GatherElements axis=1");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "ge_ax1",
            "main",
            &data_3x4,
            Some(&ge_ax1_idx_i64),
            None,
            6
        ),
        ge_ax1_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "ge_ax1",
            "main",
            &data_3x4,
            Some(&ge_ax1_idx_i64),
            None,
        ),
        ge_ax1_expected
    );

    // 2. ONNX GatherElements (axis = 0, with negative indices)
    let ge_ax0_bytes = enc_model(
        "ge_ax0",
        &[
            enc_value_info("data", 1, &[3, 4]),
            enc_value_info("idx", 7, &[2, 4]),
        ],
        &[enc_value_info("y", 1, &[2, 4])],
        &[],
        &[enc_node(
            "GatherElements",
            "ge0",
            &["data", "idx"],
            &["y"],
            &[enc_attr_i64("axis", 0)],
        )],
    );
    let ge_ax0_mod = import_onnx_bytes(&ge_ax0_bytes).expect("import GatherElements axis=0");
    assert!(ge_ax0_mod.verify_strict().is_ok());
    // row indices: [[2, -1, 0, 1], [-3, 1, -2, 2]] -> [[2, 2, 0, 1], [0, 1, 1, 2]]
    let ge_ax0_idx_i64 = vec![2i64, -1, 0, 1, -3, 1, -2, 2];
    let ge_ax0_idx_f32: Vec<f32> = ge_ax0_idx_i64.iter().map(|&v| v as f32).collect();
    let ge_ax0_expected = vec![9.0, 10.0, 3.0, 8.0, 1.0, 6.0, 7.0, 12.0];
    let eval_out = evaluate_module(&ge_ax0_mod, &[data_3x4.clone(), ge_ax0_idx_f32])
        .expect("eval GatherElements axis=0");
    assert_eq!(eval_out[0], ge_ax0_expected);
    let c_src = emit_c_module(&ge_ax0_mod).expect("C GatherElements axis=0");
    let rs_src = emit_rust_module(&ge_ax0_mod).expect("Rust GatherElements axis=0");
    let wgsl_src = emit_wgsl_module(&ge_ax0_mod).expect("WGSL GatherElements axis=0");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "ge_ax0",
            "main",
            &data_3x4,
            Some(&ge_ax0_idx_i64),
            None,
            8
        ),
        ge_ax0_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "ge_ax0",
            "main",
            &data_3x4,
            Some(&ge_ax0_idx_i64),
            None,
        ),
        ge_ax0_expected
    );

    // 3. ONNX GatherND (batch_dims = 0, vector slices, negative indices)
    let data_2x3x4: Vec<f32> = (1..=24).map(|v| v as f32).collect();
    let gnd0_vec_bytes = enc_model(
        "gnd0_vec",
        &[
            enc_value_info("data", 1, &[2, 3, 4]),
            enc_value_info("idx", 7, &[3, 2]),
        ],
        &[enc_value_info("y", 1, &[3, 4])],
        &[],
        &[enc_node("GatherND", "gnd0v", &["data", "idx"], &["y"], &[])],
    );
    let gnd0_vec_mod = import_onnx_bytes(&gnd0_vec_bytes).expect("import GatherND b=0 vec");
    assert!(gnd0_vec_mod.verify_strict().is_ok());
    // idx = [[0, 2], [-1, 0], [1, -1]] -> slices (0,2,*), (1,0,*), (1,2,*)
    let gnd0_vec_idx_i64 = vec![0i64, 2, -1, 0, 1, -1];
    let gnd0_vec_idx_f32: Vec<f32> = gnd0_vec_idx_i64.iter().map(|&v| v as f32).collect();
    let gnd0_vec_expected = vec![
        9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 21.0, 22.0, 23.0, 24.0,
    ];
    let eval_out = evaluate_module(&gnd0_vec_mod, &[data_2x3x4.clone(), gnd0_vec_idx_f32])
        .expect("eval GatherND b=0 vec");
    assert_eq!(eval_out[0], gnd0_vec_expected);
    let c_src = emit_c_module(&gnd0_vec_mod).expect("C GatherND b=0 vec");
    let rs_src = emit_rust_module(&gnd0_vec_mod).expect("Rust GatherND b=0 vec");
    let wgsl_src = emit_wgsl_module(&gnd0_vec_mod).expect("WGSL GatherND b=0 vec");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "gnd0_vec",
            "main",
            &data_2x3x4,
            Some(&gnd0_vec_idx_i64),
            None,
            12,
        ),
        gnd0_vec_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "gnd0_vec",
            "main",
            &data_2x3x4,
            Some(&gnd0_vec_idx_i64),
            None,
        ),
        gnd0_vec_expected
    );

    // 4. ONNX GatherND (batch_dims = 0, scalar slices)
    let gnd0_sc_bytes = enc_model(
        "gnd0_sc",
        &[
            enc_value_info("data", 1, &[2, 3, 4]),
            enc_value_info("idx", 7, &[3, 3]),
        ],
        &[enc_value_info("y", 1, &[3])],
        &[],
        &[enc_node("GatherND", "gnd0s", &["data", "idx"], &["y"], &[])],
    );
    let gnd0_sc_mod = import_onnx_bytes(&gnd0_sc_bytes).expect("import GatherND b=0 scalar");
    assert!(gnd0_sc_mod.verify_strict().is_ok());
    // idx = [[0, 1, 2], [1, 2, -1], [-1, -3, 0]] -> data[0,1,2]=7, data[1,2,3]=24, data[1,0,0]=13
    let gnd0_sc_idx_i64 = vec![0i64, 1, 2, 1, 2, -1, -1, -3, 0];
    let gnd0_sc_idx_f32: Vec<f32> = gnd0_sc_idx_i64.iter().map(|&v| v as f32).collect();
    let gnd0_sc_expected = vec![7.0, 24.0, 13.0];
    let eval_out = evaluate_module(&gnd0_sc_mod, &[data_2x3x4.clone(), gnd0_sc_idx_f32])
        .expect("eval GatherND b=0 scalar");
    assert_eq!(eval_out[0], gnd0_sc_expected);
    let c_src = emit_c_module(&gnd0_sc_mod).expect("C GatherND b=0 scalar");
    let rs_src = emit_rust_module(&gnd0_sc_mod).expect("Rust GatherND b=0 scalar");
    let wgsl_src = emit_wgsl_module(&gnd0_sc_mod).expect("WGSL GatherND b=0 scalar");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "gnd0_sc",
            "main",
            &data_2x3x4,
            Some(&gnd0_sc_idx_i64),
            None,
            3,
        ),
        gnd0_sc_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "gnd0_sc",
            "main",
            &data_2x3x4,
            Some(&gnd0_sc_idx_i64),
            None,
        ),
        gnd0_sc_expected
    );

    // 5. ONNX GatherND (batch_dims = 1, vector slices, negative indices)
    let gnd1_vec_bytes = enc_model(
        "gnd1_vec",
        &[
            enc_value_info("data", 1, &[2, 3, 4]),
            enc_value_info("idx", 7, &[2, 2, 1]),
        ],
        &[enc_value_info("y", 1, &[2, 2, 4])],
        &[],
        &[enc_node(
            "GatherND",
            "gnd1v",
            &["data", "idx"],
            &["y"],
            &[enc_attr_i64("batch_dims", 1)],
        )],
    );
    let gnd1_vec_mod = import_onnx_bytes(&gnd1_vec_bytes).expect("import GatherND b=1 vec");
    assert!(gnd1_vec_mod.verify_strict().is_ok());
    // batch 0: idx [2, -3] -> rows (0,2,*), (0,0,*)
    // batch 1: idx [-1, 1] -> rows (1,2,*), (1,1,*)
    let gnd1_vec_idx_i64 = vec![2i64, -3, -1, 1];
    let gnd1_vec_idx_f32: Vec<f32> = gnd1_vec_idx_i64.iter().map(|&v| v as f32).collect();
    let gnd1_vec_expected = vec![
        9.0, 10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 4.0, 21.0, 22.0, 23.0, 24.0, 17.0, 18.0, 19.0, 20.0,
    ];
    let eval_out = evaluate_module(&gnd1_vec_mod, &[data_2x3x4.clone(), gnd1_vec_idx_f32])
        .expect("eval GatherND b=1 vec");
    assert_eq!(eval_out[0], gnd1_vec_expected);
    let c_src = emit_c_module(&gnd1_vec_mod).expect("C GatherND b=1 vec");
    let rs_src = emit_rust_module(&gnd1_vec_mod).expect("Rust GatherND b=1 vec");
    let wgsl_src = emit_wgsl_module(&gnd1_vec_mod).expect("WGSL GatherND b=1 vec");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "gnd1_vec",
            "main",
            &data_2x3x4,
            Some(&gnd1_vec_idx_i64),
            None,
            16,
        ),
        gnd1_vec_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "gnd1_vec",
            "main",
            &data_2x3x4,
            Some(&gnd1_vec_idx_i64),
            None,
        ),
        gnd1_vec_expected
    );

    // 6. ONNX GatherND (batch_dims = 1, scalar slices)
    let gnd1_sc_bytes = enc_model(
        "gnd1_sc",
        &[
            enc_value_info("data", 1, &[2, 3, 4]),
            enc_value_info("idx", 7, &[2, 2, 2]),
        ],
        &[enc_value_info("y", 1, &[2, 2])],
        &[],
        &[enc_node(
            "GatherND",
            "gnd1s",
            &["data", "idx"],
            &["y"],
            &[enc_attr_i64("batch_dims", 1)],
        )],
    );
    let gnd1_sc_mod = import_onnx_bytes(&gnd1_sc_bytes).expect("import GatherND b=1 scalar");
    assert!(gnd1_sc_mod.verify_strict().is_ok());
    // batch 0: (0,1,3)=8, (0,2,0)=9; batch 1: (1,0,2)=15, (1,2,3)=24
    let gnd1_sc_idx_i64 = vec![1i64, -1, 2, 0, 0, 2, -1, -1];
    let gnd1_sc_idx_f32: Vec<f32> = gnd1_sc_idx_i64.iter().map(|&v| v as f32).collect();
    let gnd1_sc_expected = vec![8.0, 9.0, 15.0, 24.0];
    let eval_out = evaluate_module(&gnd1_sc_mod, &[data_2x3x4.clone(), gnd1_sc_idx_f32])
        .expect("eval GatherND b=1 scalar");
    assert_eq!(eval_out[0], gnd1_sc_expected);
    let c_src = emit_c_module(&gnd1_sc_mod).expect("C GatherND b=1 scalar");
    let rs_src = emit_rust_module(&gnd1_sc_mod).expect("Rust GatherND b=1 scalar");
    let wgsl_src = emit_wgsl_module(&gnd1_sc_mod).expect("WGSL GatherND b=1 scalar");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "gnd1_sc",
            "main",
            &data_2x3x4,
            Some(&gnd1_sc_idx_i64),
            None,
            4,
        ),
        gnd1_sc_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "gnd1_sc",
            "main",
            &data_2x3x4,
            Some(&gnd1_sc_idx_i64),
            None,
        ),
        gnd1_sc_expected
    );

    // 7. General f32-signature stablehlo.gather (exercises direct C99, Rust, and WGSL codegen
    //    paths with non-trailing offset_dims, slice_sizes > 1, batching dims, and OOB clamping)
    let direct_mlir = r#"
module @direct_general_gather {
  func.func @forward(%d: tensor<2x3x4xf32>, %i: tensor<2x2x1xf32>) -> tensor<2x2x2xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [2],
      collapsed_slice_dims = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1],
      index_vector_dim = 2,
      slice_sizes = [1, 1, 2]
      : (tensor<2x3x4xf32>, tensor<2x2x1xf32>) -> tensor<2x2x2xf32>
    func.return %y : tensor<2x2x2xf32>
  }
}
"#;
    let direct_mod = parse_mlir(direct_mlir).expect("parse direct general gather");
    assert!(direct_mod.verify_strict().is_ok());
    // OOB indices: -5 clamps to 0, 99 clamps to 2
    let direct_idx = vec![-5.0_f32, 99.0, 1.0, 2.0];
    // (0,0,0..2)=[1,2], (0,2,0..2)=[9,10], (1,1,0..2)=[17,18], (1,2,0..2)=[21,22]
    let direct_expected = vec![1.0, 2.0, 9.0, 10.0, 17.0, 18.0, 21.0, 22.0];
    let eval_out = evaluate_module(&direct_mod, &[data_2x3x4.clone(), direct_idx.clone()])
        .expect("eval direct general gather");
    assert_eq!(eval_out[0], direct_expected);
    let c_src = emit_c_module(&direct_mod).expect("C direct general gather");
    let rs_src = emit_rust_module(&direct_mod).expect("Rust direct general gather");
    let wgsl_src = emit_wgsl_module(&direct_mod).expect("WGSL direct general gather");
    assert!(wgsl_src.contains("clamp("));
    assert_eq!(
        run_c_gather_parity(
            &c_src,
            "direct_gen",
            "forward",
            &data_2x3x4,
            None,
            Some(&direct_idx),
            8
        ),
        direct_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_src,
            "direct_gen",
            "forward",
            &data_2x3x4,
            None,
            Some(&direct_idx),
        ),
        direct_expected
    );

    // 8. Multi-function module exercises direct StableHloOp::Gather codegen paths
    //    across C99, Rust, and WGSL
    let wgsl_direct_mlir = r#"
module @wgsl_direct_gather {
  func.func @helper(%d: tensor<2x3x4xf32>, %i: tensor<2x2x1xf32>) -> tensor<2x2x2xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [2],
      collapsed_slice_dims = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1],
      index_vector_dim = 2,
      slice_sizes = [1, 1, 2]
      : (tensor<2x3x4xf32>, tensor<2x2x1xf32>) -> tensor<2x2x2xf32>
    func.return %y : tensor<2x2x2xf32>
  }
  func.func @forward(%d: tensor<2x3x4xf32>, %i: tensor<2x2x1xf32>) -> tensor<2x2x2xf32> {
    %r = func.call @helper(%d, %i)
      : (tensor<2x3x4xf32>, tensor<2x2x1xf32>) -> tensor<2x2x2xf32>
    func.return %r : tensor<2x2x2xf32>
  }
}
"#;
    let wgsl_direct_mod = parse_mlir(wgsl_direct_mlir).expect("parse wgsl direct gather");
    assert!(wgsl_direct_mod.verify_strict().is_ok());
    let c_direct_src = emit_c_module(&wgsl_direct_mod).expect("emit C direct gather");
    let rs_direct_src = emit_rust_module(&wgsl_direct_mod).expect("emit Rust direct gather");
    let wgsl_direct_src = emit_wgsl_module(&wgsl_direct_mod).expect("emit WGSL direct gather");
    assert!(wgsl_direct_src.contains("clamp(i32(round(") && wgsl_direct_src.contains("op_idx"));
    assert_eq!(
        run_c_gather_parity(
            &c_direct_src,
            "direct_mf",
            "forward",
            &data_2x3x4,
            None,
            Some(&direct_idx),
            8,
        ),
        direct_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &rs_direct_src,
            "direct_mf",
            "forward",
            &data_2x3x4,
            None,
            Some(&direct_idx),
        ),
        direct_expected
    );

    // 9. Asymmetric non-trailing offset_dims = [1] on tensor<2x2x3xf32> output
    //    (tested via both LoopIR single-function and direct multi-function codegen)
    let nontrail_idx = vec![0.0_f32, 2.0, -3.0, 1.0, 99.0, 0.0];
    let nontrail_expected = vec![
        1.0, 9.0, 1.0, 2.0, 10.0, 2.0, 17.0, 21.0, 13.0, 18.0, 22.0, 14.0,
    ];
    let nontrail_single_mlir = r#"
module @nontrail_gather_single {
  func.func @forward(%d: tensor<2x3x4xf32>, %i: tensor<2x3x1xf32>) -> tensor<2x2x3xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1],
      collapsed_slice_dims = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1],
      index_vector_dim = 2,
      slice_sizes = [1, 1, 2]
      : (tensor<2x3x4xf32>, tensor<2x3x1xf32>) -> tensor<2x2x3xf32>
    func.return %y : tensor<2x2x3xf32>
  }
}
"#;
    let nontrail_single_mod =
        parse_mlir(nontrail_single_mlir).expect("parse non-trailing gather single");
    assert!(nontrail_single_mod.verify_strict().is_ok());
    let eval_out = evaluate_module(
        &nontrail_single_mod,
        &[data_2x3x4.clone(), nontrail_idx.clone()],
    )
    .expect("eval non-trailing gather");
    assert_eq!(eval_out[0], nontrail_expected);
    let nt_lm = try_lower_to_loop_ir(&nontrail_single_mod, &cfg).expect("loop_ir non-trailing");
    let nt_c_loop = emit_c_from_loop_ir(&nt_lm).expect("C LoopIR non-trailing");
    let nt_rs_loop = emit_rust_from_loop_ir(&nt_lm).expect("Rust LoopIR non-trailing");
    assert_eq!(
        run_c_gather_parity(
            &nt_c_loop,
            "nontrail_loop",
            "forward",
            &data_2x3x4,
            None,
            Some(&nontrail_idx),
            12,
        ),
        nontrail_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &nt_rs_loop,
            "nontrail_loop",
            "forward",
            &data_2x3x4,
            None,
            Some(&nontrail_idx),
        ),
        nontrail_expected
    );

    let nontrail_mf_mlir = r#"
module @nontrail_gather_mf {
  func.func @helper(%d: tensor<2x3x4xf32>, %i: tensor<2x3x1xf32>) -> tensor<2x2x3xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1],
      collapsed_slice_dims = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1],
      index_vector_dim = 2,
      slice_sizes = [1, 1, 2]
      : (tensor<2x3x4xf32>, tensor<2x3x1xf32>) -> tensor<2x2x3xf32>
    func.return %y : tensor<2x2x3xf32>
  }
  func.func @forward(%d: tensor<2x3x4xf32>, %i: tensor<2x3x1xf32>) -> tensor<2x2x3xf32> {
    %r = func.call @helper(%d, %i)
      : (tensor<2x3x4xf32>, tensor<2x3x1xf32>) -> tensor<2x2x3xf32>
    func.return %r : tensor<2x2x3xf32>
  }
}
"#;
    let nontrail_mf_mod = parse_mlir(nontrail_mf_mlir).expect("parse non-trailing gather mf");
    assert!(nontrail_mf_mod.verify_strict().is_ok());
    let nt_c_mf = emit_c_module(&nontrail_mf_mod).expect("C direct non-trailing");
    let nt_rs_mf = emit_rust_module(&nontrail_mf_mod).expect("Rust direct non-trailing");
    let nt_wgsl_mf = emit_wgsl_module(&nontrail_mf_mod).expect("WGSL direct non-trailing");
    assert!(nt_wgsl_mf.contains("clamp(i32(round(") && nt_wgsl_mf.contains("op_idx"));
    assert_eq!(
        run_c_gather_parity(
            &nt_c_mf,
            "nontrail_mf",
            "forward",
            &data_2x3x4,
            None,
            Some(&nontrail_idx),
            12,
        ),
        nontrail_expected
    );
    assert_eq!(
        run_rust_gather_parity(
            &nt_rs_mf,
            "nontrail_mf",
            "forward",
            &data_2x3x4,
            None,
            Some(&nontrail_idx),
        ),
        nontrail_expected
    );

    // 10. Autodiff explicitly rejects multi-dimensional stablehlo.gather
    let mut ad_bad_mod = direct_mod;
    let mut ad = AutodiffPass::default();
    let ad_err = ad
        .run(&mut ad_bad_mod)
        .expect_err("autodiff must reject multi-dimensional stablehlo.gather");
    assert!(
        ad_err.to_string().contains("multi-dimensional"),
        "unexpected autodiff error: {ad_err}"
    );
}

#[test]
fn test_quantize_passes_qdq_binary_onnx_export_and_roundtrip() {
    use castforge::ir::{export_onnx_bytes_with_options, import_onnx_file};
    use castforge::passes::{CalibrateQuantizePass, Pass, QuantizeWeightsPass};

    let base_mlir = concat!(
        "module @qdq_e2e {\n",
        "  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x3xf32> {\n",
        "    %w = stablehlo.constant dense<[[0.5, -0.25, 0.75], [-0.5, 0.25, -0.75], ",
        "[1.0, -1.0, 0.5], [0.25, 0.5, -0.25]]> : tensor<4x3xf32>\n",
        "    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : ",
        "(tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>\n",
        "    func.return %y : tensor<2x3xf32>\n",
        "  }\n",
        "}\n",
    );

    // 1. CalibrateQuantizePass (INT8 and INT4) -> binary ONNX -> round-trip import.
    for (bits, expected_opset) in [(8u8, 18i64), (4u8, 21i64)] {
        let mut m = parse_mlir(base_mlir).expect("parse base_mlir");
        let res = CalibrateQuantizePass {
            bits,
            num_samples: 2,
            ..Default::default()
        }
        .run(&mut m)
        .expect("run CalibrateQuantizePass");
        assert!(res.changed, "CalibrateQuantizePass bits={bits} must change");

        let bytes = export_onnx_bytes(&m).expect("export calibrated model");
        let reimp = import_onnx_bytes(&bytes).expect("reimport calibrated ONNX");
        assert!(reimp.verify_strict().is_ok());

        let exact_opts = OnnxExportOptions {
            target_opset: Some(expected_opset),
            ..Default::default()
        };
        assert!(export_onnx_bytes_with_options(&m, &exact_opts).is_ok());

        let too_low_opts = OnnxExportOptions {
            target_opset: Some(expected_opset - 1),
            ..Default::default()
        };
        assert!(export_onnx_bytes_with_options(&m, &too_low_opts).is_err());
    }

    // 2. QuantizeWeightsPass (INT8 and INT4) -> inline & sidecar binary ONNX -> round-trip.
    let tmp_dir =
        std::env::temp_dir().join(format!("castforge_qdq_weights_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    for (bits, expected_opset) in [(8u8, 18i64), (4u8, 21i64)] {
        let mut m = parse_mlir(base_mlir).expect("parse base_mlir");
        let res = QuantizeWeightsPass {
            bits,
            min_elements: 4,
            ..Default::default()
        }
        .run(&mut m)
        .expect("run QuantizeWeightsPass");
        assert!(res.changed, "QuantizeWeightsPass bits={bits} must change");

        let bytes = export_onnx_bytes(&m).expect("export weight-quantized model");
        let reimp = import_onnx_bytes(&bytes).expect("reimport weight-quantized ONNX");
        assert!(reimp.verify_strict().is_ok());

        let onnx_path = tmp_dir.join(format!("w{bits}.onnx"));
        let opts = OnnxExportOptions {
            external_data_mode: OnnxExternalDataMode::Always,
            size_threshold_bytes: 1,
            target_opset: Some(expected_opset),
            ..Default::default()
        };
        export_onnx_binary_file_with_options(&m, &onnx_path, &opts)
            .expect("export sidecar weight-quantized ONNX");
        let reimp_file = import_onnx_file(&onnx_path).expect("reimport sidecar ONNX");
        assert!(reimp_file.verify_strict().is_ok());
    }

    // 3. Combined CalibrateQuantizePass + QuantizeWeightsPass -> binary ONNX -> round-trip.
    let mut combined = parse_mlir(base_mlir).expect("parse base_mlir");
    QuantizeWeightsPass {
        bits: 8,
        min_elements: 4,
        ..Default::default()
    }
    .run(&mut combined)
    .expect("run QuantizeWeightsPass");
    CalibrateQuantizePass {
        bits: 8,
        num_samples: 2,
        ..Default::default()
    }
    .run(&mut combined)
    .expect("run CalibrateQuantizePass");
    let combined_bytes = export_onnx_bytes(&combined).expect("export combined QDQ model");
    let combined_reimp = import_onnx_bytes(&combined_bytes).expect("reimport combined QDQ ONNX");
    assert!(combined_reimp.verify_strict().is_ok());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
