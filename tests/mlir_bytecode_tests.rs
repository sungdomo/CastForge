//! Conformance, security-hardening, and CLI end-to-end tests for native MLIR bytecode
//! (`.mlirbc`) support.

use castforge::ir::bytecode::encoding::{
    ALIGNMENT_BYTE, ResourceKind, builtin_attr, builtin_type, emit_section, encode_signed_varint,
    encode_varint, op_mask, stablehlo_attr, stablehlo_type,
};
use castforge::ir::bytecode::{
    BytecodeError, BytecodeWriteOptions, MAX_BYTECODE_VERSION, MIN_BYTECODE_VERSION,
    MLIR_BYTECODE_MAGIC, MlirBytecodeParseTranslator, MlirBytecodeWriteTranslator, SectionId,
    is_mlir_bytecode, parse_mlir_bytecode, parse_mlir_bytecode_with_max_tensor_store,
    write_mlir_bytecode, write_mlir_bytecode_with_options, write_mlir_bytecode_with_report,
};
use castforge::ir::{
    Attribute, DType, Module, OmittedResourceReason, Payload, ResourceEmitPolicy, TensorEntry,
    TensorType, Translator, detect_export_format, detect_import_format, parse_mlir, print_mlir,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Helper to build a minimal valid bytecode header (`ML\xefR` + version + NUL-terminated producer).
fn build_header(version: u64, producer: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MLIR_BYTECODE_MAGIC);
    encode_varint(version, &mut out);
    out.extend_from_slice(producer.as_bytes());
    out.push(0);
    out
}

/// Helper to build a String section from a slice of strings (lengths forward, bytes reversed).
fn build_string_section(strings: &[&str]) -> Vec<u8> {
    let mut payload = Vec::new();
    encode_varint(strings.len() as u64, &mut payload);
    for s in strings {
        encode_varint((s.len() + 1) as u64, &mut payload);
    }
    for s in strings.iter().rev() {
        payload.extend_from_slice(s.as_bytes());
        payload.push(0);
    }
    payload
}

#[test]
fn test_format_detection_recognizes_mlirbc() {
    assert_eq!(detect_import_format("model.mlirbc").ok(), Some("mlirbc"));
    assert_eq!(detect_import_format("MODEL.MLIRBC").ok(), Some("mlirbc"));
    assert_eq!(detect_export_format("out.mlirbc").ok(), Some("mlirbc"));
    assert_eq!(detect_export_format("OUT.MLIRBC").ok(), Some("mlirbc"));
    assert!(is_mlir_bytecode(b"ML\xefR\x06"));
    assert!(!is_mlir_bytecode(b"module {}"));
    assert!(!is_mlir_bytecode(b"ML\xef"));
}

#[test]
fn test_roundtrip_all_versions_with_stablehlo_and_resources() -> TestResult {
    let src = r#"
module @demo {
  func.func @forward(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<2x2xf32>
    %1 = stablehlo.constant dense_resource<w0> : tensor<2x2xf32>
    %2 = stablehlo.multiply %0, %1 : tensor<2x2xf32>
    return %2 : tensor<2x2xf32>
  }
}
"#;
    let mut module = parse_mlir(src)?;
    let vals = vec![1.0f32, 2.0, 3.0, 4.0];
    let ty = TensorType::static_shape(&[2, 2], DType::F32);
    module
        .tensor_store
        .try_insert(TensorEntry::from_f32("w0", ty, vals.clone()))?;

    for version in MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION {
        let opts = BytecodeWriteOptions {
            version,
            producer: format!("CastForge-test-v{version}"),
            ..BytecodeWriteOptions::default()
        };
        let bytes = write_mlir_bytecode_with_options(&module, opts)?;
        assert!(is_mlir_bytecode(&bytes));

        let decoded = parse_mlir_bytecode(&bytes)?;
        let funcs = decoded.functions();
        assert_eq!(funcs.len(), 1);
        assert_eq!(
            decoded.ops[funcs[0]].attributes.get("sym_name"),
            Some(&Attribute::String("forward".to_string()))
        );

        let decoded_tensor = decoded
            .tensor_store
            .get("w0")
            .ok_or("missing w0 resource after roundtrip")?;
        assert_eq!(decoded_tensor.ty.dtype, DType::F32);
        assert_eq!(decoded_tensor.to_f32_vec()?, vals);
    }
    Ok(())
}

#[test]
fn test_roundtrip_multi_region_while_and_custom_dialect_fallback() -> TestResult {
    let src = r#"
module @multi_region {
  func.func @loop_fn(%arg0: tensor<i32>) -> tensor<i32> {
    %0 = "custom_dialect.op"(%arg0) {tag = "hello", flag = true} : (tensor<i32>) -> tensor<i32>
    %1 = "stablehlo.while"(%0) ({
      ^bb0(%iter: tensor<i32>):
        %c = stablehlo.constant dense<10> : tensor<i32>
        %cmp = stablehlo.compare LT, %iter, %c : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%iter: tensor<i32>):
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next = stablehlo.add %iter, %one : tensor<i32>
        stablehlo.return %next : tensor<i32>
    }) : (tensor<i32>) -> tensor<i32>
    return %1 : tensor<i32>
  }
}
"#;
    let module = parse_mlir(src)?;
    let bytes = write_mlir_bytecode(&module)?;
    let decoded = parse_mlir_bytecode(&bytes)?;
    assert_eq!(decoded.functions().len(), 1);

    let printed = print_mlir(&decoded);
    assert!(printed.contains("custom_dialect.op"));
    assert!(printed.contains("stablehlo.while"));
    Ok(())
}

#[test]
fn test_resource_emit_policies_and_inline_byte_budget() -> TestResult {
    let src = r#"
module {
  func.func @main() -> tensor<4xf32> {
    %0 = stablehlo.constant dense_resource<big_w> : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"#;
    let mut module = parse_mlir(src)?;
    let ty = TensorType::static_shape(&[4], DType::F32);
    module
        .tensor_store
        .try_insert(TensorEntry::from_f32("big_w", ty, vec![1.0, 2.0, 3.0, 4.0]))?;

    // Policy::Never omits the binary resource payload.
    let never_opts = BytecodeWriteOptions {
        emit_resources: ResourceEmitPolicy::Never,
        ..BytecodeWriteOptions::default()
    };
    let (never_bytes, never_report) = write_mlir_bytecode_with_report(&module, never_opts)?;
    assert_eq!(never_report.emitted_count, 0);
    assert_eq!(never_report.omitted.len(), 1);
    assert_eq!(
        never_report.omitted[0].reason,
        OmittedResourceReason::PolicyNever
    );
    let never_decoded = parse_mlir_bytecode(&never_bytes)?;
    assert!(never_decoded.tensor_store.get("big_w").is_none());

    // Policy::Auto with tiny budget omits oversized resources.
    let small_budget_opts = BytecodeWriteOptions {
        emit_resources: ResourceEmitPolicy::Auto,
        max_inline_resource_bytes: 4,
        ..BytecodeWriteOptions::default()
    };
    let (_, budget_report) = write_mlir_bytecode_with_report(&module, small_budget_opts)?;
    assert_eq!(budget_report.emitted_count, 0);
    assert_eq!(budget_report.omitted.len(), 1);
    assert_eq!(
        budget_report.omitted[0].reason,
        OmittedResourceReason::ExceedsByteCap
    );

    // Policy::Always emits regardless of budget.
    let always_opts = BytecodeWriteOptions {
        emit_resources: ResourceEmitPolicy::Always,
        max_inline_resource_bytes: 4,
        ..BytecodeWriteOptions::default()
    };
    let (always_bytes, always_report) = write_mlir_bytecode_with_report(&module, always_opts)?;
    assert_eq!(always_report.emitted_count, 1);
    let always_decoded = parse_mlir_bytecode(&always_bytes)?;
    assert!(always_decoded.tensor_store.get("big_w").is_some());
    Ok(())
}

#[test]
fn test_translator_trait_roundtrip() -> TestResult {
    let module = parse_mlir(
        "module { func.func @id(%x: tensor<2xf32>) -> tensor<2xf32> \
         { return %x : tensor<2xf32> } }",
    )?;
    let mut writer = MlirBytecodeWriteTranslator::default();
    let mut reader = MlirBytecodeParseTranslator;
    assert_eq!(writer.name(), "emit-mlirbc");
    assert_eq!(reader.name(), "parse-mlirbc");

    let payload = writer.translate(Payload::Ir(Box::new(module)))?;
    let bytes = match payload {
        Payload::Bytes(b) => b,
        other => return Err(format!("expected Payload::Bytes, got {:?}", other.kind()).into()),
    };
    assert!(is_mlir_bytecode(&bytes));
    let decoded = match reader.translate(Payload::Bytes(bytes))? {
        Payload::Ir(m) => m,
        other => return Err(format!("expected Payload::Ir, got {:?}", other.kind()).into()),
    };
    let funcs = decoded.functions();
    assert_eq!(funcs.len(), 1);
    assert_eq!(
        decoded.ops[funcs[0]].attributes.get("sym_name"),
        Some(&Attribute::String("id".to_string()))
    );
    Ok(())
}

#[test]
fn test_wire_conformance_stablehlo_custom_attrs_and_dialect_versions() -> TestResult {
    // Hand-craft a standards-compliant MLIR v6 bytecode stream with:
    // - DialectVersions section for `stablehlo`
    // - StableHLO custom attributes (ComparisonDirection, Precision, DotDimensionNumbers)
    // - StableHLO custom type (`stablehlo.token`)
    // - Builtin DenseResourceElementsAttr pointing to an aligned blob in Resource section
    // - Third-party dialect assembly fallback type (`!ext.custom<42>`)
    let mut out = build_header(6, "MLIR19.0.0git");

    let strings = [
        "builtin",
        "stablehlo",
        "ext",
        "module",
        "w_blob",
        "dir",
        "prec",
        "dot",
        "res",
        "tok_ty",
        "ext_ty",
        "!ext.custom<42>",
        "v1.0.0",
    ];
    emit_section(
        &mut out,
        SectionId::String,
        &build_string_section(&strings),
        None,
    );

    // Dialect section: 3 dialects (builtin, stablehlo with version, ext), 1 op (builtin.module)
    let mut dialect_sec = Vec::new();
    encode_varint(3, &mut dialect_sec);
    encode_varint(0 << 1, &mut dialect_sec);
    encode_varint((1 << 1) | 1, &mut dialect_sec);
    let mut ver_payload = Vec::new();
    encode_varint(1, &mut ver_payload);
    encode_varint(0, &mut ver_payload);
    encode_varint(0, &mut ver_payload);
    emit_section(
        &mut dialect_sec,
        SectionId::DialectVersions,
        &ver_payload,
        None,
    );
    encode_varint(2 << 1, &mut dialect_sec);
    encode_varint(0, &mut dialect_sec);
    encode_varint(1, &mut dialect_sec);
    encode_varint(3 << 1, &mut dialect_sec);
    emit_section(&mut out, SectionId::Dialect, &dialect_sec, None);

    // Resource section: 0 external resource groups, 1 dialect group (builtin, index 0), 1 blob
    let mut res_data = Vec::new();
    let blob_bytes: Vec<u8> = [5.0f32, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    encode_varint(4, &mut res_data);
    while !res_data.len().is_multiple_of(4) {
        res_data.push(ALIGNMENT_BYTE);
    }
    res_data.extend_from_slice(&blob_bytes);
    let mut res_offset_sec = Vec::new();
    encode_varint(0, &mut res_offset_sec); // 0 external resource groups
    encode_varint(0, &mut res_offset_sec); // dialect 0 (builtin)
    encode_varint(1, &mut res_offset_sec); // 1 resource entry
    encode_varint(4, &mut res_offset_sec); // key = "w_blob"
    encode_varint(res_data.len() as u64, &mut res_offset_sec);
    res_offset_sec.push(ResourceKind::Blob as u8);
    emit_section(&mut out, SectionId::Resource, &res_data, Some(4));
    emit_section(&mut out, SectionId::ResourceOffset, &res_offset_sec, None);

    // AttrType section & AttrTypeOffset section
    let mut at_data = Vec::new();
    let mut at_offsets = Vec::new();
    encode_varint(6, &mut at_offsets);
    encode_varint(4, &mut at_offsets);

    let mut attr_entries: Vec<(bool, Vec<u8>)> = Vec::new();

    // attr 0: UnknownLoc
    let mut a0 = Vec::new();
    encode_varint(builtin_attr::UNKNOWN_LOC, &mut a0);
    attr_entries.push((true, a0));

    // attr 1: DenseResourceElementsAttr (type 1 = tensor<2xf32>, resource 0 = w_blob)
    let mut a1 = Vec::new();
    encode_varint(builtin_attr::DENSE_RESOURCE_ELEMENTS, &mut a1);
    encode_varint(1, &mut a1);
    encode_varint(0, &mut a1);
    attr_entries.push((true, a1));

    // attr 2: DictionaryAttr { dir: attr3, prec: attr4, dot: attr5, res: attr1 }
    let mut a2 = Vec::new();
    encode_varint(builtin_attr::DICTIONARY, &mut a2);
    encode_varint(4, &mut a2);
    encode_varint(5, &mut a2);
    encode_varint(3, &mut a2);
    encode_varint(6, &mut a2);
    encode_varint(4, &mut a2);
    encode_varint(7, &mut a2);
    encode_varint(5, &mut a2);
    encode_varint(8, &mut a2);
    encode_varint(1, &mut a2);
    attr_entries.push((true, a2));

    // attr 3: stablehlo ComparisonDirection (LT = 3)
    let mut a3 = Vec::new();
    encode_varint(stablehlo_attr::COMPARISON_DIRECTION, &mut a3);
    encode_varint(3, &mut a3);
    attr_entries.push((true, a3));

    // attr 4: stablehlo Precision (HIGH = 1)
    let mut a4 = Vec::new();
    encode_varint(stablehlo_attr::PRECISION, &mut a4);
    encode_varint(1, &mut a4);
    attr_entries.push((true, a4));

    // attr 5: stablehlo DotDimensionNumbers
    let mut a5 = Vec::new();
    encode_varint(stablehlo_attr::DOT_DIMENSION_NUMBERS, &mut a5);
    encode_varint(0, &mut a5);
    encode_varint(0, &mut a5);
    encode_varint(1, &mut a5);
    encode_signed_varint(1, &mut a5);
    encode_varint(1, &mut a5);
    encode_signed_varint(0, &mut a5);
    attr_entries.push((true, a5));

    // Attr groups
    encode_varint(0, &mut at_offsets);
    encode_varint(3, &mut at_offsets);
    for (is_custom, blob) in &attr_entries[0..3] {
        encode_varint(
            ((blob.len() as u64) << 1) | u64::from(*is_custom),
            &mut at_offsets,
        );
        at_data.extend_from_slice(blob);
    }
    encode_varint(1, &mut at_offsets);
    encode_varint(3, &mut at_offsets);
    for (is_custom, blob) in &attr_entries[3..6] {
        encode_varint(
            ((blob.len() as u64) << 1) | u64::from(*is_custom),
            &mut at_offsets,
        );
        at_data.extend_from_slice(blob);
    }

    // Types: f32, tensor<2xf32>, !stablehlo.token, !ext.custom<42>
    let mut t0 = Vec::new();
    encode_varint(builtin_type::F32, &mut t0);

    let mut t1 = Vec::new();
    encode_varint(builtin_type::RANKED_TENSOR, &mut t1);
    encode_varint(1, &mut t1);
    encode_signed_varint(2, &mut t1);
    encode_varint(0, &mut t1);

    let mut t2 = Vec::new();
    encode_varint(stablehlo_type::TOKEN, &mut t2);

    let mut t3 = Vec::new();
    t3.extend_from_slice(b"!ext.custom<42>");
    t3.push(0);

    encode_varint(0, &mut at_offsets);
    encode_varint(2, &mut at_offsets);
    for blob in [&t0, &t1] {
        encode_varint(((blob.len() as u64) << 1) | 1, &mut at_offsets);
        at_data.extend_from_slice(blob);
    }
    encode_varint(1, &mut at_offsets);
    encode_varint(1, &mut at_offsets);
    encode_varint(((t2.len() as u64) << 1) | 1, &mut at_offsets);
    at_data.extend_from_slice(&t2);
    encode_varint(2, &mut at_offsets);
    encode_varint(1, &mut at_offsets);
    encode_varint((t3.len() as u64) << 1, &mut at_offsets);
    at_data.extend_from_slice(&t3);

    emit_section(&mut out, SectionId::AttrType, &at_data, None);
    emit_section(&mut out, SectionId::AttrTypeOffset, &at_offsets, None);

    // IR section: single top-level builtin.module op with attr 2 (DictionaryAttr)
    let mut ir_sec = Vec::new();
    encode_varint(0, &mut ir_sec);
    ir_sec.push(op_mask::HAS_ATTRS);
    encode_varint(0, &mut ir_sec);
    encode_varint(2, &mut ir_sec);
    emit_section(&mut out, SectionId::Ir, &ir_sec, None);

    let decoded = parse_mlir_bytecode(&out)?;
    let w = decoded
        .tensor_store
        .get("w_blob")
        .ok_or("expected w_blob resource in tensor_store")?;
    assert_eq!(w.ty.dtype, DType::F32);
    assert_eq!(w.to_f32_vec()?, vec![5.0f32, 6.0]);
    Ok(())
}

#[test]
fn test_security_invalid_magic_and_truncated_header() {
    let err = parse_mlir_bytecode(b"NOPE1234").expect_err("must reject invalid magic");
    assert!(matches!(err, BytecodeError::InvalidMagic { offset: 0 }));

    let err = parse_mlir_bytecode(b"ML\xefR").expect_err("must reject truncated header");
    assert!(matches!(err, BytecodeError::UnexpectedEof { .. }));
}

#[test]
fn test_security_unsupported_version_and_oob_section() {
    let bad_ver = build_header(99, "bad");
    let err = parse_mlir_bytecode(&bad_ver).expect_err("must reject version 99");
    assert!(matches!(
        err,
        BytecodeError::UnsupportedVersion { version: 99, .. }
    ));

    let mut oob = build_header(6, "oob");
    oob.push(SectionId::String as u8);
    encode_varint(100_000, &mut oob);
    let err = parse_mlir_bytecode(&oob).expect_err("must reject OOB section length");
    assert!(matches!(
        err,
        BytecodeError::InvalidSection { .. } | BytecodeError::UnexpectedEof { .. }
    ));
}

#[test]
fn test_security_invalid_alignment() {
    let mut bad_align = build_header(6, "bad_align");
    bad_align.push((SectionId::String as u8) | 0x80);
    encode_varint(4, &mut bad_align);
    encode_varint(3, &mut bad_align);
    bad_align.extend_from_slice(&[0, 0, 0, 0]);
    let err = parse_mlir_bytecode(&bad_align).expect_err("must reject non-power-of-2 alignment");
    assert!(matches!(
        err,
        BytecodeError::InvalidAlignment { alignment: 3, .. }
    ));
}

#[test]
fn test_security_huge_untrusted_varint_count_no_oom() {
    let mut huge = build_header(6, "huge");
    let mut str_sec = Vec::new();
    encode_varint(100_000_000_000, &mut str_sec);
    emit_section(&mut huge, SectionId::String, &str_sec, None);
    let err = parse_mlir_bytecode(&huge).expect_err("must reject huge untrusted count");
    assert!(matches!(
        err,
        BytecodeError::InvalidSection { .. } | BytecodeError::UnexpectedEof { .. }
    ));
}

#[test]
fn test_security_excessive_region_nesting_depth() {
    let depth = 70;
    let mut out = build_header(6, "deep");
    emit_section(
        &mut out,
        SectionId::String,
        &build_string_section(&["builtin", "module"]),
        None,
    );

    let mut dialect_sec = Vec::new();
    encode_varint(1, &mut dialect_sec);
    encode_varint(0 << 1, &mut dialect_sec);
    encode_varint(0, &mut dialect_sec);
    encode_varint(1, &mut dialect_sec);
    encode_varint(1 << 1, &mut dialect_sec);
    emit_section(&mut out, SectionId::Dialect, &dialect_sec, None);

    let mut at_data = Vec::new();
    encode_varint(builtin_attr::UNKNOWN_LOC, &mut at_data);
    let mut at_offsets = Vec::new();
    encode_varint(1, &mut at_offsets);
    encode_varint(0, &mut at_offsets);
    encode_varint(0, &mut at_offsets);
    encode_varint(1, &mut at_offsets);
    encode_varint(((at_data.len() as u64) << 1) | 1, &mut at_offsets);
    emit_section(&mut out, SectionId::AttrType, &at_data, None);
    emit_section(&mut out, SectionId::AttrTypeOffset, &at_offsets, None);

    let mut ir = Vec::new();
    for _ in 0..depth {
        encode_varint(0, &mut ir);
        ir.push(op_mask::HAS_INLINE_REGIONS);
        encode_varint(0, &mut ir);
        encode_varint(1 << 1, &mut ir); // num_regions = 1, isolated = 0
        encode_varint(1, &mut ir);
        encode_varint(0, &mut ir);
        encode_varint(1 << 1, &mut ir);
    }
    encode_varint(0, &mut ir);
    ir.push(0);
    encode_varint(0, &mut ir);
    emit_section(&mut out, SectionId::Ir, &ir, None);

    let err = parse_mlir_bytecode(&out).expect_err("must reject excessive region nesting");
    assert!(matches!(err, BytecodeError::NestingDepthExceeded { .. }));
}

#[test]
fn test_security_cyclic_attr_reference_and_oversized_tensor() {
    // 1) Cyclic ArrayAttr: attr 0 = ArrayAttr([attr 0])
    let mut cyclic = build_header(6, "cyclic");
    emit_section(
        &mut cyclic,
        SectionId::String,
        &build_string_section(&["builtin", "module"]),
        None,
    );
    let mut dialect_sec = Vec::new();
    encode_varint(1, &mut dialect_sec);
    encode_varint(0 << 1, &mut dialect_sec);
    encode_varint(0, &mut dialect_sec);
    encode_varint(1, &mut dialect_sec);
    encode_varint(1 << 1, &mut dialect_sec);
    emit_section(&mut cyclic, SectionId::Dialect, &dialect_sec, None);

    let mut a0 = Vec::new();
    encode_varint(builtin_attr::ARRAY, &mut a0);
    encode_varint(1, &mut a0);
    encode_varint(0, &mut a0);
    let mut at_offsets = Vec::new();
    encode_varint(1, &mut at_offsets);
    encode_varint(0, &mut at_offsets);
    encode_varint(0, &mut at_offsets);
    encode_varint(1, &mut at_offsets);
    encode_varint(((a0.len() as u64) << 1) | 1, &mut at_offsets);
    emit_section(&mut cyclic, SectionId::AttrType, &a0, None);
    emit_section(&mut cyclic, SectionId::AttrTypeOffset, &at_offsets, None);

    let mut ir = Vec::new();
    encode_varint(0, &mut ir);
    ir.push(0);
    encode_varint(0, &mut ir);
    emit_section(&mut cyclic, SectionId::Ir, &ir, None);

    let err = parse_mlir_bytecode(&cyclic).expect_err("must reject cyclic attribute");
    let msg = err.to_string();
    assert!(
        msg.contains("cyclic") || msg.contains("cycle") || msg.contains("depth"),
        "unexpected error: {msg}"
    );

    // 2) Oversized tensor element count (> TensorType::max_tensor_elements())
    let max_elems = TensorType::max_tensor_elements();
    let huge_dim = max_elems.saturating_add(1);
    let mut oversized = build_header(6, "oversized");
    emit_section(
        &mut oversized,
        SectionId::String,
        &build_string_section(&["builtin", "module"]),
        None,
    );
    emit_section(&mut oversized, SectionId::Dialect, &dialect_sec, None);

    let mut loc = Vec::new();
    encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
    let mut f32_t = Vec::new();
    encode_varint(builtin_type::F32, &mut f32_t);
    let mut huge_t = Vec::new();
    encode_varint(builtin_type::RANKED_TENSOR, &mut huge_t);
    encode_varint(1, &mut huge_t);
    encode_signed_varint(huge_dim, &mut huge_t);
    encode_varint(0, &mut huge_t);

    let mut at_data = Vec::new();
    at_data.extend_from_slice(&loc);
    at_data.extend_from_slice(&f32_t);
    at_data.extend_from_slice(&huge_t);

    let mut off = Vec::new();
    encode_varint(1, &mut off);
    encode_varint(2, &mut off);
    encode_varint(0, &mut off);
    encode_varint(1, &mut off);
    encode_varint(((loc.len() as u64) << 1) | 1, &mut off);
    encode_varint(0, &mut off);
    encode_varint(2, &mut off);
    encode_varint(((f32_t.len() as u64) << 1) | 1, &mut off);
    encode_varint(((huge_t.len() as u64) << 1) | 1, &mut off);
    emit_section(&mut oversized, SectionId::AttrType, &at_data, None);
    emit_section(&mut oversized, SectionId::AttrTypeOffset, &off, None);

    let mut ir2 = Vec::new();
    encode_varint(0, &mut ir2);
    ir2.push(op_mask::HAS_RESULTS);
    encode_varint(0, &mut ir2);
    encode_varint(1, &mut ir2);
    encode_varint(1, &mut ir2);
    emit_section(&mut oversized, SectionId::Ir, &ir2, None);

    let err = parse_mlir_bytecode(&oversized).expect_err("must reject oversized tensor");
    let msg = err.to_string();
    assert!(
        msg.contains("element") || msg.contains("tensor") || msg.contains("budget"),
        "unexpected error: {msg}"
    );
}

#[test]
fn test_security_unsupported_custom_dialect_error_is_structured() {
    let mut out = build_header(6, "unknown_dialect");
    emit_section(
        &mut out,
        SectionId::String,
        &build_string_section(&["builtin", "my_custom_dialect", "module"]),
        None,
    );
    let mut dialect_sec = Vec::new();
    encode_varint(2, &mut dialect_sec);
    encode_varint(0 << 1, &mut dialect_sec);
    encode_varint(1 << 1, &mut dialect_sec);
    encode_varint(0, &mut dialect_sec);
    encode_varint(1, &mut dialect_sec);
    encode_varint(2 << 1, &mut dialect_sec);
    emit_section(&mut out, SectionId::Dialect, &dialect_sec, None);

    let mut bad_attr = Vec::new();
    encode_varint(42, &mut bad_attr);
    let mut at_offsets = Vec::new();
    encode_varint(1, &mut at_offsets);
    encode_varint(0, &mut at_offsets);
    encode_varint(1, &mut at_offsets);
    encode_varint(1, &mut at_offsets);
    encode_varint(((bad_attr.len() as u64) << 1) | 1, &mut at_offsets);
    emit_section(&mut out, SectionId::AttrType, &bad_attr, None);
    emit_section(&mut out, SectionId::AttrTypeOffset, &at_offsets, None);

    let mut ir = Vec::new();
    encode_varint(0, &mut ir);
    ir.push(0);
    encode_varint(0, &mut ir);
    emit_section(&mut out, SectionId::Ir, &ir, None);

    let err = parse_mlir_bytecode(&out).expect_err("must reject unknown custom dialect attr");
    let msg = err.to_string();
    assert!(msg.contains("my_custom_dialect"), "missing dialect: {msg}");
    assert!(msg.contains("42"), "missing code: {msg}");
    assert!(msg.contains("v6"), "missing version: {msg}");
}

#[test]
fn test_security_tensor_store_budget_enforced_on_read() -> TestResult {
    let src = r#"
module {
  func.func @main() -> tensor<16xf32> {
    %0 = stablehlo.constant dense_resource<w> : tensor<16xf32>
    return %0 : tensor<16xf32>
  }
}
"#;
    let mut module = parse_mlir(src)?;
    let ty = TensorType::static_shape(&[16], DType::F32);
    module
        .tensor_store
        .try_insert(TensorEntry::from_f32("w", ty, vec![0.0; 16]))?;
    let bc = write_mlir_bytecode(&module)?;

    let err = parse_mlir_bytecode_with_max_tensor_store(&bc, 16)
        .expect_err("must reject tensor resource exceeding memory budget");
    assert!(matches!(err, BytecodeError::MemoryBudgetExceeded { .. }));
    Ok(())
}

#[test]
fn test_empty_module_roundtrip() -> TestResult {
    let m = Module::new(Some("empty".to_string()));
    let bytes = write_mlir_bytecode(&m)?;
    let decoded = parse_mlir_bytecode(&bytes)?;
    assert!(decoded.functions().is_empty());
    Ok(())
}

#[cfg(feature = "cli")]
mod cli_e2e {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};

    fn castforge_bin() -> &'static str {
        env!("CARGO_BIN_EXE_castforge")
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "castforge_mlirbc_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    const SAMPLE_MLIR: &str = r#"
module @cli_test {
  func.func @add(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
}
"#;

    #[test]
    fn test_cli_parse_opt_run_inspect_diff_link_reduce_direct_pass_and_chain() -> TestResult {
        let dir = temp_dir("e2e");
        let text_path = dir.join("model.mlir");
        let bc_path = dir.join("model.mlirbc");
        let opt_bc_path = dir.join("opt.mlirbc");
        let opt_v0_path = dir.join("opt_v0.mlirbc");
        let chain_bc_path = dir.join("chain.mlirbc");
        let direct_bc_path = dir.join("direct.mlirbc");
        let link_bc_path = dir.join("linked.mlirbc");
        let export_bc_path = dir.join("exported.mlirbc");
        let import_txt_path = dir.join("imported.mlir");
        std::fs::write(&text_path, SAMPLE_MLIR)?;

        // 1. parse --emit-bytecode -o model.mlirbc
        let out = Command::new(castforge_bin())
            .args(["parse", "--emit-bytecode", "-o"])
            .arg(&bc_path)
            .arg(&text_path)
            .output()?;
        assert!(
            out.status.success(),
            "parse --emit-bytecode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bc_bytes = std::fs::read(&bc_path)?;
        assert!(is_mlir_bytecode(&bc_bytes));

        // 2. parse model.mlirbc -> textual MLIR
        let out = Command::new(castforge_bin())
            .arg("parse")
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "parse .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed_text = String::from_utf8(out.stdout)?;
        assert!(parsed_text.contains("stablehlo.add"));

        // 3. opt model.mlirbc -p canonicalize --emit-bytecode --bytecode-version 6 -o opt.mlirbc
        let out = Command::new(castforge_bin())
            .args([
                "opt",
                "-p",
                "canonicalize",
                "--emit-bytecode",
                "--bytecode-version",
                "6",
                "-o",
            ])
            .arg(&opt_bc_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "opt --emit-bytecode v6 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&opt_bc_path)?));

        // 4. opt with --bytecode-version 0
        let out = Command::new(castforge_bin())
            .args(["opt", "--emit-bytecode", "--bytecode-version", "0", "-o"])
            .arg(&opt_v0_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "opt --emit-bytecode v0 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&opt_v0_path)?));

        // 5. run model.mlirbc --inputs "1,2;3,4"
        let out = Command::new(castforge_bin())
            .args(["run", "--inputs", "1,2;3,4"])
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "run .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let run_stdout = String::from_utf8(out.stdout)?;
        assert!(run_stdout.contains('4') && run_stdout.contains('6'));

        // 6. inspect model.mlirbc --json
        let out = Command::new(castforge_bin())
            .args(["inspect", "--json"])
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "inspect .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let inspect_json = String::from_utf8(out.stdout)?;
        assert!(inspect_json.contains("\"add\""));

        // 7. diff model.mlir model.mlirbc
        let out = Command::new(castforge_bin())
            .arg("diff")
            .arg(&text_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "diff .mlir .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 8. export model.mlirbc -f mlirbc -o exported.mlirbc
        let out = Command::new(castforge_bin())
            .args(["export", "-f", "mlirbc", "-o"])
            .arg(&export_bc_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "export -f mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&export_bc_path)?));

        // 9. import model.mlirbc -o imported.mlir
        let out = Command::new(castforge_bin())
            .args(["import", "-o"])
            .arg(&import_txt_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "import .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(std::fs::read_to_string(&import_txt_path)?.contains("stablehlo.add"));

        // 10. chain: parse-mlirbc | canonicalize | emit-mlirbc
        let out = Command::new(castforge_bin())
            .args([
                "chain",
                "--stages",
                "parse-mlirbc | canonicalize | emit-mlirbc",
                "-o",
            ])
            .arg(&chain_bc_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "chain parse-mlirbc|emit-mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&chain_bc_path)?));

        // 11. DirectPass: canonicalize model.mlirbc --emit-bytecode -o direct.mlirbc
        let out = Command::new(castforge_bin())
            .args(["canonicalize", "--emit-bytecode", "-o"])
            .arg(&direct_bc_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "direct pass --emit-bytecode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&direct_bc_path)?));

        // 12. link model.mlirbc --emit-bytecode -o linked.mlirbc
        let out = Command::new(castforge_bin())
            .args(["link", "--emit-bytecode", "-o"])
            .arg(&link_bc_path)
            .arg(&bc_path)
            .output()?;
        assert!(
            out.status.success(),
            "link .mlirbc --emit-bytecode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&link_bc_path)?));

        // 13. Piped binary stdin (`ML\xefR`) to `parse`
        let mut child = Command::new(castforge_bin())
            .arg("parse")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&bc_bytes)?;
        }
        let piped_out = child.wait_with_output()?;
        assert!(
            piped_out.status.success(),
            "piped stdin .mlirbc failed: {}",
            String::from_utf8_lossy(&piped_out.stderr)
        );
        assert!(String::from_utf8(piped_out.stdout)?.contains("stablehlo.add"));

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_cli_rejects_unsupported_flag_combinations() -> TestResult {
        let dir = temp_dir("neg");
        let text_path = dir.join("m.mlir");
        let bc_path = dir.join("m.mlirbc");
        let out_path = dir.join("out.mlirbc");
        std::fs::write(&text_path, SAMPLE_MLIR)?;

        let module = parse_mlir(SAMPLE_MLIR)?;
        std::fs::write(&bc_path, write_mlir_bytecode(&module)?)?;

        // 1. --split-input-file on binary .mlirbc
        let out = Command::new(castforge_bin())
            .args(["opt", "--split-input-file"])
            .arg(&bc_path)
            .output()?;
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("split-input-file"),
            "expected split-input-file diagnostic, got: {stderr}"
        );

        // 2. --emit-bytecode with --generic
        let out = Command::new(castforge_bin())
            .args(["opt", "--emit-bytecode", "--generic", "-o"])
            .arg(&out_path)
            .arg(&text_path)
            .output()?;
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("generic"),
            "expected generic conflict diagnostic, got: {stderr}"
        );

        // 3. --emit-bytecode with --split-input-file
        let out = Command::new(castforge_bin())
            .args(["opt", "--emit-bytecode", "--split-input-file", "-o"])
            .arg(&out_path)
            .arg(&text_path)
            .output()?;
        assert!(!out.status.success());

        // 4. --bytecode-version out of range (99)
        let out = Command::new(castforge_bin())
            .args(["opt", "--emit-bytecode", "--bytecode-version", "99", "-o"])
            .arg(&out_path)
            .arg(&text_path)
            .output()?;
        assert!(!out.status.success());

        // 5. Inferred -o out.mlirbc with --generic on opt and parse
        for subcmd in ["opt", "parse"] {
            let out = Command::new(castforge_bin())
                .args([subcmd, "--generic", "-o"])
                .arg(&out_path)
                .arg(&text_path)
                .output()?;
            assert!(
                !out.status.success(),
                "{subcmd} --generic -o out.mlirbc must fail"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("--generic") && stderr.contains(".mlirbc"),
                "expected .mlirbc/--generic conflict diagnostic for {subcmd}, got: {stderr}"
            );
        }

        // 6. Inferred -o out.mlirbc with --split-input-file on opt and parse
        for subcmd in ["opt", "parse"] {
            let out = Command::new(castforge_bin())
                .args([subcmd, "--split-input-file", "-o"])
                .arg(&out_path)
                .arg(&text_path)
                .output()?;
            assert!(
                !out.status.success(),
                "{subcmd} --split-input-file -o out.mlirbc must fail"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("--split-input-file") && stderr.contains(".mlirbc"),
                "expected .mlirbc/--split-input-file conflict for {subcmd}, got: {stderr}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_cli_mlirbc_extension_inference_on_import_and_opt() -> TestResult {
        let dir = temp_dir("infer_ext");
        let text_path = dir.join("model.mlir");
        let onnx_path = dir.join("model.onnx");
        let opt_bc_path = dir.join("opt_inferred.mlirbc");
        let opt_upper_path = dir.join("OPT_UPPER.MLIRBC");
        let import_bc_path = dir.join("import_inferred.mlirbc");
        let reimport_txt_path = dir.join("reimported.mlir");
        std::fs::write(&text_path, SAMPLE_MLIR)?;

        // Export a valid ONNX file to feed `castforge import`.
        let out = Command::new(castforge_bin())
            .args(["export", "-o"])
            .arg(&onnx_path)
            .arg(&text_path)
            .output()?;
        assert!(
            out.status.success(),
            "export onnx failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 1. `opt model.mlir -o opt_inferred.mlirbc` (no --emit-bytecode) writes binary MLIRBC.
        let out = Command::new(castforge_bin())
            .args(["opt", "-o"])
            .arg(&opt_bc_path)
            .arg(&text_path)
            .output()?;
        assert!(
            out.status.success(),
            "opt -o .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let opt_bytes = std::fs::read(&opt_bc_path)?;
        assert!(
            is_mlir_bytecode(&opt_bytes),
            "opt -o .mlirbc must write binary bytecode with ML\\xefR magic"
        );

        // Case-insensitive `.MLIRBC` suffix also emits binary bytecode.
        let out = Command::new(castforge_bin())
            .args(["opt", "-o"])
            .arg(&opt_upper_path)
            .arg(&text_path)
            .output()?;
        assert!(
            out.status.success(),
            "opt -o .MLIRBC failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&opt_upper_path)?));

        // 2. `import model.onnx -o import_inferred.mlirbc` (no --emit-bytecode) writes binary.
        let out = Command::new(castforge_bin())
            .args(["import", "-o"])
            .arg(&import_bc_path)
            .arg(&onnx_path)
            .output()?;
        assert!(
            out.status.success(),
            "import -o .mlirbc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let imp_bytes = std::fs::read(&import_bc_path)?;
        assert!(
            is_mlir_bytecode(&imp_bytes),
            "import -o .mlirbc must write binary bytecode with ML\\xefR magic"
        );

        // 3. Re-importing both inferred `.mlirbc` files succeeds cleanly.
        for bc in [&opt_bc_path, &import_bc_path] {
            let out = Command::new(castforge_bin())
                .args(["import", "-o"])
                .arg(&reimport_txt_path)
                .arg(bc)
                .output()?;
            assert!(
                out.status.success(),
                "re-import of {} failed: {}",
                bc.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(std::fs::read_to_string(&reimport_txt_path)?.contains("stablehlo.add"));
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_cli_export_mlirbc_resource_flags_and_reason_aware_warnings() -> TestResult {
        use castforge::ir::{DType, TensorEntry, TensorStore, TensorType};

        let dir = temp_dir("export_res");
        let model_path = dir.join("model.mlir");
        let weights_path = dir.join("weights.safetensors");
        let saved_weights_path = dir.join("saved.safetensors");
        let out_ext_bc = dir.join("out_ext.mlirbc");
        let out_saved_bc = dir.join("out_saved.mlirbc");

        let ext_model = r#"module @ext_weights {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %w = stablehlo.constant dense_resource<w0> : tensor<4xf32>
    %y = stablehlo.add %x, %w : tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;
        std::fs::write(&model_path, ext_model)?;
        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "w0",
            TensorType::static_shape(&[4], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        store.save_safetensors_file(&weights_path)?;

        // 1. Export with external SafeTensors weights warns naming `MLIR bytecode` and
        //    `external-file`, and does NOT suggest `--emit-resources=always`.
        let out = Command::new(castforge_bin())
            .args(["export", "-w"])
            .arg(&weights_path)
            .arg("-o")
            .arg(&out_ext_bc)
            .arg(&model_path)
            .output()?;
        assert!(
            out.status.success(),
            "export with -w failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(is_mlir_bytecode(&std::fs::read(&out_ext_bc)?));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("MLIR bytecode") && stderr.contains("external-file"),
            "expected MLIR bytecode + external-file warning, got:\n{stderr}"
        );
        assert!(
            stderr.contains("--save-weights"),
            "expected --save-weights guidance, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("--emit-resources=always"),
            "must not suggest --emit-resources=always for external-file omissions:\n{stderr}"
        );

        // 2. Export with --save-weights writes companion safetensors and suppresses warning.
        let out = Command::new(castforge_bin())
            .args(["export", "-w"])
            .arg(&weights_path)
            .arg("--save-weights")
            .arg(&saved_weights_path)
            .arg("-o")
            .arg(&out_saved_bc)
            .arg(&model_path)
            .output()?;
        assert!(
            out.status.success(),
            "export --save-weights failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(saved_weights_path.exists());
        assert!(
            !String::from_utf8_lossy(&out.stderr).contains("omitted"),
            "warning must be suppressed when --save-weights is passed"
        );

        // 3. In-memory weights larger than 16 MiB: default Auto warns with over-byte-cap and
        //    --emit-resources=always; passing --emit-resources=always embeds them with no warning.
        let big_elems: usize = (16 * 1024 * 1024 / 4) + 16; // 16 MiB + 64 bytes
        let big_model_src = format!(
            "module @big_weights {{\n  func.func @main(%x: tensor<{big_elems}xf32>) -> \
             tensor<{big_elems}xf32> {{\n    %w = stablehlo.constant dense_resource<big_w> : \
             tensor<{big_elems}xf32>\n    %y = stablehlo.add %x, %w : \
             tensor<{big_elems}xf32>\n    return %y : tensor<{big_elems}xf32>\n  }}\n}}\n"
        );
        let mut big_mod = parse_mlir(&big_model_src)?;
        big_mod.tensor_store.insert(TensorEntry::from_f32(
            "big_w",
            TensorType::static_shape(&[big_elems as i64], DType::F32),
            vec![0.0; big_elems],
        ));
        let big_in_bc = dir.join("big_in.mlirbc");
        let big_auto_bc = dir.join("big_auto.mlirbc");
        let big_always_bc = dir.join("big_always.mlirbc");
        let seed_bytes = write_mlir_bytecode_with_options(
            &big_mod,
            BytecodeWriteOptions {
                emit_resources: ResourceEmitPolicy::Always,
                ..BytecodeWriteOptions::default()
            },
        )?;
        std::fs::write(&big_in_bc, &seed_bytes)?;

        let auto_out = Command::new(castforge_bin())
            .args(["export", "-o"])
            .arg(&big_auto_bc)
            .arg(&big_in_bc)
            .output()?;
        assert!(
            auto_out.status.success(),
            "export big auto failed: {}",
            String::from_utf8_lossy(&auto_out.stderr)
        );
        let auto_stderr = String::from_utf8_lossy(&auto_out.stderr);
        assert!(
            auto_stderr.contains("MLIR bytecode")
                && auto_stderr.contains("over-byte-cap")
                && auto_stderr.contains("--emit-resources=always")
                && auto_stderr.contains("--max-inline-resource-bytes"),
            "expected over-byte-cap MLIR bytecode warning with inline flags, got:\n{auto_stderr}"
        );

        let always_out = Command::new(castforge_bin())
            .args(["export", "--emit-resources=always", "-o"])
            .arg(&big_always_bc)
            .arg(&big_in_bc)
            .output()?;
        assert!(
            always_out.status.success(),
            "export big always failed: {}",
            String::from_utf8_lossy(&always_out.stderr)
        );
        let always_stderr = String::from_utf8_lossy(&always_out.stderr);
        assert!(
            !always_stderr.contains("omitted"),
            "export --emit-resources=always must not emit omission warning:\n{always_stderr}"
        );
        let reloaded = parse_mlir_bytecode(&std::fs::read(&big_always_bc)?)?;
        let entry = reloaded
            .tensor_store
            .get("big_w")
            .expect("big_w must be embedded in exported .mlirbc");
        assert_eq!(entry.storage_bytes(), big_elems * 4);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}

#[test]
fn test_bytecode_producer_nul_dynamic_kdynamic_and_dos_guards() -> TestResult {
    let base_mod = parse_mlir(
        "module { func.func @dyn(%x: tensor<?x4xf32>) -> tensor<?x4xf32> { \
         return %x : tensor<?x4xf32> } }",
    )?;

    // 1. Producer containing embedded NUL byte must be rejected.
    let bad_opts = BytecodeWriteOptions {
        producer: "bad\0prod".to_string(),
        ..Default::default()
    };
    let err = write_mlir_bytecode_with_options(&base_mod, bad_opts)
        .expect_err("embedded NUL in producer must fail");
    assert!(matches!(err, BytecodeError::EncodeError { .. }));

    // 2. Dim::Dynamic must be encoded as ShapedType::kDynamic (i64::MIN), not -1, and roundtrip.
    let encoded = write_mlir_bytecode(&base_mod)?;
    let mut kdynamic_bytes = Vec::new();
    encode_signed_varint(i64::MIN, &mut kdynamic_bytes);
    assert!(
        encoded
            .windows(kdynamic_bytes.len())
            .any(|w| w == kdynamic_bytes.as_slice()),
        "expected ShapedType::kDynamic (i64::MIN) encoding in dynamic tensor bytecode"
    );
    let decoded = parse_mlir_bytecode(&encoded)?;
    let printed = print_mlir(&decoded);
    assert!(printed.contains("tensor<?x4xf32>"));

    // 3. Crafted huge `num_blocks` in IR section must fail fast without OOM.
    let mut crafted = build_header(6, "Test");
    emit_section(&mut crafted, SectionId::String, &[0], None);
    let mut dialects = Vec::new();
    encode_varint(1, &mut dialects);
    encode_varint(0, &mut dialects); // dialect str id 0
    encode_varint(0, &mut dialects); // op name count
    emit_section(&mut crafted, SectionId::Dialect, &dialects, None);
    let mut attr_types = Vec::new();
    encode_varint(0, &mut attr_types);
    encode_varint(0, &mut attr_types);
    emit_section(&mut crafted, SectionId::AttrTypeOffset, &attr_types, None);
    emit_section(&mut crafted, SectionId::AttrType, &[], None);
    let mut ir = Vec::new();
    encode_varint(1, &mut ir); // 1 op name ref
    encode_varint(1, &mut ir); // mask: has regions
    encode_varint(1, &mut ir); // 1 region
    let mut nested = Vec::new();
    encode_varint(1_000_000_000, &mut nested); // bogus num_blocks
    emit_section(&mut ir, SectionId::Ir, &nested, None);
    emit_section(&mut crafted, SectionId::Ir, &ir, None);
    assert!(
        parse_mlir_bytecode(&crafted).is_err(),
        "crafted huge num_blocks must be rejected cleanly"
    );

    // 4. Truncated I1 dense array blob must be rejected instead of zero-filling OOM loop.
    let mut dsec = Vec::new();
    encode_varint(1, &mut dsec); // 1 dialect
    encode_varint(0, &mut dsec); // name str 0 << 1

    // type 0: i1; attr 0: DENSE_ARRAY of 1024 i1s with 0-byte blob
    let mut t0 = Vec::new();
    encode_varint(builtin_type::INTEGER, &mut t0);
    encode_varint(1 << 2, &mut t0);
    let mut a0 = Vec::new();
    encode_varint(builtin_attr::DENSE_ARRAY, &mut a0);
    encode_varint(0, &mut a0); // elem type 0 (i1)
    encode_varint(1024, &mut a0); // count = 1024 (needs 128 bytes)
    encode_varint(0, &mut a0); // blob len = 0 (truncated!)

    let mut i1_mod = build_header(6, "Test");
    let mut s_sec = Vec::new();
    encode_varint(2, &mut s_sec);
    let a = b"builtin\0";
    let b = b"bad\0";
    encode_varint(a.len() as u64, &mut s_sec);
    encode_varint(b.len() as u64, &mut s_sec);
    s_sec.extend_from_slice(a);
    s_sec.extend_from_slice(b);
    emit_section(&mut i1_mod, SectionId::String, &s_sec, None);
    emit_section(&mut i1_mod, SectionId::Dialect, &dsec, None);
    let mut a1 = Vec::new();
    encode_varint(builtin_attr::DICTIONARY, &mut a1);
    encode_varint(1, &mut a1); // 1 kv
    encode_varint(1, &mut a1); // key str 1
    encode_varint(0, &mut a1); // value attr 0 (truncated dense i1 array)
    let mut at_d = Vec::new();
    at_d.extend_from_slice(&a0);
    at_d.extend_from_slice(&a1);
    at_d.extend_from_slice(&t0);
    let mut at_o = Vec::new();
    encode_varint(2, &mut at_o); // 2 attrs
    encode_varint(1, &mut at_o); // 1 type
    encode_varint(0, &mut at_o); // dialect 0
    encode_varint(2, &mut at_o); // 2 attrs
    encode_varint((a0.len() as u64) << 1, &mut at_o);
    encode_varint((a1.len() as u64) << 1, &mut at_o);
    encode_varint(0, &mut at_o); // dialect 0
    encode_varint(1, &mut at_o); // 1 type
    encode_varint((t0.len() as u64) << 1, &mut at_o);
    emit_section(&mut i1_mod, SectionId::AttrType, &at_d, None);
    emit_section(&mut i1_mod, SectionId::AttrTypeOffset, &at_o, None);
    let mut ir3 = Vec::new();
    encode_varint(0, &mut ir3);
    ir3.push(op_mask::HAS_ATTRS);
    encode_varint(1, &mut ir3);
    emit_section(&mut i1_mod, SectionId::Ir, &ir3, None);
    assert!(
        parse_mlir_bytecode(&i1_mod).is_err(),
        "truncated I1 dense array blob must be rejected"
    );
    Ok(())
}

#[test]
fn test_security_ranked_tensor_rank_limit_returns_invalid_ir() {
    for &rank in &[TensorType::MAX_TENSOR_RANK as u64 + 1, 50_001u64] {
        let mut dialect_sec = Vec::new();
        encode_varint(1, &mut dialect_sec);
        encode_varint(0 << 1, &mut dialect_sec);
        encode_varint(0, &mut dialect_sec);
        encode_varint(1, &mut dialect_sec);
        encode_varint(1 << 1, &mut dialect_sec);

        let mut crafted = build_header(6, "high_rank");
        emit_section(
            &mut crafted,
            SectionId::String,
            &build_string_section(&["builtin", "module"]),
            None,
        );
        emit_section(&mut crafted, SectionId::Dialect, &dialect_sec, None);

        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        let mut f32_t = Vec::new();
        encode_varint(builtin_type::F32, &mut f32_t);
        // Emit only RANKED_TENSOR code + excessive rank varint (no dim bytes);
        // reader must reject with InvalidIr before reading dims or allocating shape.
        let mut high_rank_t = Vec::new();
        encode_varint(builtin_type::RANKED_TENSOR, &mut high_rank_t);
        encode_varint(rank, &mut high_rank_t);

        let mut at_data = Vec::new();
        at_data.extend_from_slice(&loc);
        at_data.extend_from_slice(&f32_t);
        at_data.extend_from_slice(&high_rank_t);

        let mut off = Vec::new();
        encode_varint(1, &mut off);
        encode_varint(2, &mut off);
        encode_varint(0, &mut off);
        encode_varint(1, &mut off);
        encode_varint(((loc.len() as u64) << 1) | 1, &mut off);
        encode_varint(0, &mut off);
        encode_varint(2, &mut off);
        encode_varint(((f32_t.len() as u64) << 1) | 1, &mut off);
        encode_varint(((high_rank_t.len() as u64) << 1) | 1, &mut off);
        emit_section(&mut crafted, SectionId::AttrType, &at_data, None);
        emit_section(&mut crafted, SectionId::AttrTypeOffset, &off, None);

        let mut ir = Vec::new();
        encode_varint(0, &mut ir);
        ir.push(op_mask::HAS_RESULTS);
        encode_varint(0, &mut ir);
        encode_varint(1, &mut ir);
        encode_varint(1, &mut ir);
        emit_section(&mut crafted, SectionId::Ir, &ir, None);

        let err = parse_mlir_bytecode(&crafted)
            .expect_err("must reject RANKED_TENSOR exceeding MAX_TENSOR_RANK");
        assert!(
            matches!(err, BytecodeError::InvalidIr { ref message, .. }
                if message.contains("MAX_TENSOR_RANK")),
            "expected BytecodeError::InvalidIr mentioning MAX_TENSOR_RANK, got: {err:?}"
        );
    }
}

#[test]
fn dense_literals_roundtrip_all_ranks_and_dtypes() -> Result<(), Box<dyn std::error::Error>> {
    let mlir = r#"
module @dense_roundtrip {
  func.func @main() -> tensor<2x2xf32> {
    %c0d_f32 = stablehlo.constant dense<3.5> : tensor<f32>
    %c0d_i32 = stablehlo.constant dense<-42> : tensor<i32>
    %c1d_f32 = stablehlo.constant dense<[0.0, -0.0, 1.0, 1.5, 0.00001, 1e-7]> : tensor<6xf32>
    %c2d_f32 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
    %c3d_f32 = stablehlo.constant dense<[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]>
      : tensor<2x2x2xf32>
    %csplat_f32 = stablehlo.constant dense<2.0> : tensor<2x3xf32>
    %c2d_f64 = stablehlo.constant dense<[[1.0, -2.5], [0.0, 100.0]]> : tensor<2x2xf64>
    %c2d_f16 = stablehlo.constant dense<[[1.0, -2.0], [0.5, 4.0]]> : tensor<2x2xf16>
    %c2d_bf16 = stablehlo.constant dense<[[1.0, -2.0], [0.5, 4.0]]> : tensor<2x2xbf16>
    %c2d_i1_splat = stablehlo.constant dense<true> : tensor<2x2xi1>
    %i1 = stablehlo.constant dense<[[true, false, true], [false, true, false], [true, true, false]]>
      : tensor<3x3xi1>
    %c2d_i8 = stablehlo.constant dense<[[-128, -1], [0, 127]]> : tensor<2x2xi8>
    %c2d_u8 = stablehlo.constant dense<[[0, 1], [128, 255]]> : tensor<2x2xui8>
    %c2d_i16 = stablehlo.constant dense<[[-32768, 0], [42, 32767]]> : tensor<2x2xi16>
    %c2d_u16 = stablehlo.constant dense<[[0, 1], [1000, 65535]]> : tensor<2x2xui16>
    %c2d_i32 = stablehlo.constant dense<[[-100000, 0], [1, 100000]]> : tensor<2x2xi32>
    %c2d_u32 = stablehlo.constant dense<[[0, 1], [42, 4294967295]]> : tensor<2x2xui32>
    %c2d_i64 = stablehlo.constant dense<[[-9999999999, 0], [1, 9999999999]]> : tensor<2x2xi64>
    %c2d_u64 = stablehlo.constant dense<[[0, 1], [42, 9999999999]]> : tensor<2x2xui64>
    func.return %c2d_f32 : tensor<2x2xf32>
  }
}
"#;
    let parsed = parse_mlir(mlir)?;
    let bc = write_mlir_bytecode(&parsed)?;
    let decoded = parse_mlir_bytecode(&bc)?;

    // Collect DenseElements raw_literals from both modules and verify exact parity
    let collect_dense = |m: &Module| -> Vec<(String, String)> {
        let mut out = Vec::new();
        for op_id in m.live_ops() {
            if let Some(op) = m.ops.get(op_id)
                && let Some(Attribute::DenseElements { raw_literal, ty }) =
                    op.attributes.get("value")
            {
                out.push((ty.to_string(), raw_literal.to_string()));
            }
        }
        out
    };

    let expected = collect_dense(&parsed);
    let actual = collect_dense(&decoded);
    assert_eq!(actual.len(), expected.len());
    for ((exp_ty, exp_lit), (act_ty, act_lit)) in expected.iter().zip(actual.iter()) {
        assert_eq!(act_ty, exp_ty);
        assert_eq!(
            act_lit, exp_lit,
            "mismatch for {exp_ty}: decoded `{act_lit}` vs text `{exp_lit}`"
        );
    }

    // Re-printing and re-parsing the decoded module must succeed cleanly
    let reprinted = print_mlir(&decoded);
    let reparsed = parse_mlir(&reprinted)?;
    assert_eq!(collect_dense(&reparsed), actual);
    Ok(())
}
