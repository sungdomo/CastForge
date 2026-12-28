//! Pure-Rust MLIR bytecode (`.mlirbc`) writer and [`MlirBytecodeWriteTranslator`]
//! (`castforge_ir::bytecode::writer`).

use super::encoding::{
    BytecodeError, BytecodeWriteOptions, MAX_BYTECODE_VERSION, MIN_BYTECODE_VERSION,
    MLIR_BYTECODE_MAGIC, ResourceKind, SectionId, builtin_attr, builtin_type, emit_section,
    encode_signed_varint, encode_varint, op_mask,
};
use crate::{
    Attribute, BlockId, DType, Dim, Location, MAX_INLINE_DENSE_ELEMENTS, Module, OmittedResource,
    OmittedResourceReason, OpId, Payload, RegionId, ResourceEmitPolicy, ResourcePrintReport,
    TensorBacking, TensorEntry, TensorType, Translator, Type, ValueId, f32_to_bf16_bits,
    f32_to_f16_bits, parse_dense_f32_literal,
};
use anyhow::Result;
use indexmap::IndexMap;
use std::collections::HashMap;

/// Serializes a CastForge [`Module`] into binary MLIR bytecode (`.mlirbc`) using default options.
pub fn write_mlir_bytecode(module: &Module) -> Result<Vec<u8>, BytecodeError> {
    write_mlir_bytecode_with_options(module, BytecodeWriteOptions::default())
}

/// Serializes a CastForge [`Module`] into binary MLIR bytecode (`.mlirbc`) with custom options.
pub fn write_mlir_bytecode_with_options(
    module: &Module,
    options: BytecodeWriteOptions,
) -> Result<Vec<u8>, BytecodeError> {
    let (bytes, _) = write_mlir_bytecode_with_report(module, options)?;
    Ok(bytes)
}

/// Serializes a CastForge [`Module`] into binary MLIR bytecode (`.mlirbc`) with custom options,
/// also returning a [`ResourcePrintReport`] summarizing emitted and omitted `TensorStore`
/// resources.
pub fn write_mlir_bytecode_with_report(
    module: &Module,
    options: BytecodeWriteOptions,
) -> Result<(Vec<u8>, ResourcePrintReport), BytecodeError> {
    if !(MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION).contains(&options.version) {
        return Err(BytecodeError::UnsupportedVersion {
            offset: 0,
            version: options.version,
            min: MIN_BYTECODE_VERSION,
            max: MAX_BYTECODE_VERSION,
        });
    }
    if options.producer.as_bytes().contains(&0) {
        return Err(BytecodeError::EncodeError {
            message: "producer string must not contain embedded NUL bytes".to_string(),
        });
    }
    let mut writer = MlirBytecodeWriter::new(module, options);
    writer.encode()
}

/// Composable A-to-B [`Translator`] stage that encodes a [`Module`] to binary MLIR bytecode
/// (`ir -> bytes`).
#[derive(Debug, Clone, Default)]
pub struct MlirBytecodeWriteTranslator {
    pub options: BytecodeWriteOptions,
}

impl Translator for MlirBytecodeWriteTranslator {
    fn name(&self) -> &str {
        "emit-mlirbc"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "bytes"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let module = input.into_ir()?;
        let bytes = write_mlir_bytecode_with_options(&module, self.options.clone())?;
        Ok(Payload::Bytes(bytes))
    }
}

struct EncodedEntry {
    bytes: Vec<u8>,
    has_custom_encoding: bool,
}

struct ResourceRecord {
    key_str_id: u64,
    kind: ResourceKind,
    payload: Vec<u8>,
}

/// Stateful pure-Rust MLIR bytecode writer.
pub struct MlirBytecodeWriter<'a> {
    module: &'a Module,
    options: BytecodeWriteOptions,
    strings: IndexMap<String, u64>,
    dialects: IndexMap<String, u64>,
    op_names: IndexMap<(u64, String), u64>,
    types: Vec<EncodedEntry>,
    type_dedup: HashMap<(bool, Vec<u8>), u64>,
    attrs: Vec<EncodedEntry>,
    attr_dedup: HashMap<(bool, Vec<u8>), u64>,
    resource_handles: IndexMap<String, u64>,
    resource_records: Vec<ResourceRecord>,
    resource_report: ResourcePrintReport,
}

impl<'a> MlirBytecodeWriter<'a> {
    /// Creates a new bytecode writer for `module`.
    pub fn new(module: &'a Module, options: BytecodeWriteOptions) -> Self {
        Self {
            module,
            options,
            strings: IndexMap::new(),
            dialects: IndexMap::new(),
            op_names: IndexMap::new(),
            types: Vec::new(),
            type_dedup: HashMap::new(),
            attrs: Vec::new(),
            attr_dedup: HashMap::new(),
            resource_handles: IndexMap::new(),
            resource_records: Vec::new(),
            resource_report: ResourcePrintReport::default(),
        }
    }

    /// Encodes the module and returns `(bytecode_bytes, resource_report)`.
    pub fn encode(&mut self) -> Result<(Vec<u8>, ResourcePrintReport), BytecodeError> {
        // Always intern "builtin" at dialect index 0.
        self.intern_dialect("builtin");
        self.intern_op_name("builtin", "module");

        // Prepare referenced TensorStore resources honoring emit_resources and byte cap.
        self.prepare_resources();

        // Encode the IR section (this interns all referenced strings, dialects, op names,
        // attributes, locations, and types).
        let ir_bytes = self.encode_ir_section()?;

        // Build all metadata sections.
        let dialect_bytes = self.encode_dialect_section();
        let (res_off_bytes, res_bytes) = self.encode_resource_sections();
        let (attr_type_off_bytes, attr_type_bytes) = self.encode_attr_type_sections();
        let string_bytes = self.encode_string_section();

        // Assemble final bytecode file.
        let mut out = Vec::with_capacity(
            64 + string_bytes.len()
                + dialect_bytes.len()
                + res_off_bytes.len()
                + res_bytes.len()
                + attr_type_off_bytes.len()
                + attr_type_bytes.len()
                + ir_bytes.len(),
        );
        out.extend_from_slice(&MLIR_BYTECODE_MAGIC);
        encode_varint(self.options.version, &mut out);
        out.extend_from_slice(self.options.producer.as_bytes());
        out.push(0);

        emit_section(&mut out, SectionId::String, &string_bytes, None);
        emit_section(&mut out, SectionId::Dialect, &dialect_bytes, None);
        if !self.resource_records.is_empty() {
            emit_section(&mut out, SectionId::ResourceOffset, &res_off_bytes, None);
            emit_section(&mut out, SectionId::Resource, &res_bytes, None);
        }
        emit_section(&mut out, SectionId::AttrType, &attr_type_bytes, None);
        emit_section(
            &mut out,
            SectionId::AttrTypeOffset,
            &attr_type_off_bytes,
            None,
        );
        emit_section(&mut out, SectionId::Ir, &ir_bytes, None);

        let report = std::mem::take(&mut self.resource_report);
        Ok((out, report))
    }

    fn intern_string(&mut self, s: &str) -> u64 {
        if let Some(&id) = self.strings.get(s) {
            return id;
        }
        let id = self.strings.len() as u64;
        self.strings.insert(s.to_string(), id);
        id
    }

    fn intern_dialect(&mut self, name: &str) -> u64 {
        if let Some(&id) = self.dialects.get(name) {
            return id;
        }
        self.intern_string(name);
        let id = self.dialects.len() as u64;
        self.dialects.insert(name.to_string(), id);
        id
    }

    fn intern_op_name(&mut self, dialect: &str, name: &str) -> u64 {
        let did = self.intern_dialect(dialect);
        let key = (did, name.to_string());
        if let Some(&id) = self.op_names.get(&key) {
            return id;
        }
        self.intern_string(name);
        let id = self.op_names.len() as u64;
        self.op_names.insert(key, id);
        id
    }

    fn prepare_resources(&mut self) {
        let mut referenced: IndexMap<String, TensorType> = IndexMap::new();
        collect_tensor_refs_in_block(self.module, self.module.body_block(), &mut referenced);
        if referenced.is_empty() {
            return;
        }
        for (key, _ty) in referenced {
            let key_str_id = self.intern_string(&key);
            let handle_id = self.resource_records.len() as u64;
            self.resource_handles.insert(key.clone(), handle_id);

            let Some(entry) = self.module.tensor_store.get(&key) else {
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Empty,
                    payload: Vec::new(),
                });
                continue;
            };

            if self.options.emit_resources == ResourceEmitPolicy::Never {
                self.resource_report.omitted.push(OmittedResource {
                    key,
                    byte_len: entry.storage_bytes(),
                    reason: OmittedResourceReason::PolicyNever,
                });
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Empty,
                    payload: Vec::new(),
                });
                continue;
            }

            let maybe_blob = match &entry.backing {
                TensorBacking::ExternalFile { .. } => {
                    self.resource_report.omitted.push(OmittedResource {
                        key,
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::ExternalFile,
                    });
                    None
                }
                TensorBacking::Symbolic => {
                    self.resource_report.omitted.push(OmittedResource {
                        key,
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::Symbolic,
                    });
                    None
                }
                TensorBacking::QuantizedBlocks { .. } => {
                    self.resource_report.omitted.push(OmittedResource {
                        key,
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::QuantizedBlocks,
                    });
                    None
                }
                TensorBacking::InMemory(_)
                | TensorBacking::F32Data(_)
                | TensorBacking::SplatF32(_)
                | TensorBacking::QuantizedI8 { .. } => {
                    if let Some(raw) = serialize_tensor_entry_bytes(entry) {
                        let within_cap = match self.options.emit_resources {
                            ResourceEmitPolicy::Auto => self
                                .resource_report
                                .emitted_bytes
                                .checked_add(raw.len())
                                .is_some_and(|t| t <= self.options.max_inline_resource_bytes),
                            ResourceEmitPolicy::Always => true,
                            ResourceEmitPolicy::Never => false,
                        };
                        if within_cap {
                            self.resource_report.emitted_count += 1;
                            self.resource_report.emitted_bytes += raw.len();
                            Some(raw)
                        } else {
                            self.resource_report.omitted.push(OmittedResource {
                                key,
                                byte_len: raw.len(),
                                reason: OmittedResourceReason::ExceedsByteCap,
                            });
                            None
                        }
                    } else {
                        self.resource_report.omitted.push(OmittedResource {
                            key,
                            byte_len: entry.storage_bytes(),
                            reason: OmittedResourceReason::ExceedsByteCap,
                        });
                        None
                    }
                }
            };

            if let Some(blob) = maybe_blob {
                let mut payload = Vec::with_capacity(blob.len() + 2);
                // Alignment = 1 (power of two, requires no position-dependent padding).
                encode_varint(1, &mut payload);
                payload.extend_from_slice(&blob);
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Blob,
                    payload,
                });
            } else {
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Empty,
                    payload: Vec::new(),
                });
            }
        }
    }

    fn intern_type_entry(&mut self, bytes: Vec<u8>, has_custom_encoding: bool) -> u64 {
        let key = (has_custom_encoding, bytes);
        if let Some(&id) = self.type_dedup.get(&key) {
            return id;
        }
        let id = self.types.len() as u64;
        self.types.push(EncodedEntry {
            bytes: key.1.clone(),
            has_custom_encoding,
        });
        self.type_dedup.insert(key, id);
        id
    }

    fn intern_attr_entry(&mut self, bytes: Vec<u8>, has_custom_encoding: bool) -> u64 {
        let key = (has_custom_encoding, bytes);
        if let Some(&id) = self.attr_dedup.get(&key) {
            return id;
        }
        let id = self.attrs.len() as u64;
        self.attrs.push(EncodedEntry {
            bytes: key.1.clone(),
            has_custom_encoding,
        });
        self.attr_dedup.insert(key, id);
        id
    }

    fn intern_dtype(&mut self, dtype: &DType) -> u64 {
        let mut buf = Vec::new();
        match dtype {
            DType::I1 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint(1 << 2, &mut buf);
            }
            DType::I4 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint(4 << 2, &mut buf);
            }
            DType::I8 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint(8 << 2, &mut buf);
            }
            DType::I16 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint(16 << 2, &mut buf);
            }
            DType::I32 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint(32 << 2, &mut buf);
            }
            DType::I64 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint(64 << 2, &mut buf);
            }
            DType::U4 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint((4 << 2) | 2, &mut buf);
            }
            DType::U8 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint((8 << 2) | 2, &mut buf);
            }
            DType::U16 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint((16 << 2) | 2, &mut buf);
            }
            DType::U32 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint((32 << 2) | 2, &mut buf);
            }
            DType::U64 => {
                encode_varint(builtin_type::INTEGER, &mut buf);
                encode_varint((64 << 2) | 2, &mut buf);
            }
            DType::F8E5M2 => encode_varint(builtin_type::F8E5M2, &mut buf),
            DType::F8E4M3FN => encode_varint(builtin_type::F8E4M3FN, &mut buf),
            DType::F16 => encode_varint(builtin_type::F16, &mut buf),
            DType::BF16 => encode_varint(builtin_type::BF16, &mut buf),
            DType::F32 => encode_varint(builtin_type::F32, &mut buf),
            DType::F64 => encode_varint(builtin_type::F64, &mut buf),
            DType::Index => encode_varint(builtin_type::INDEX, &mut buf),
            DType::QuantUniform { .. } => {
                let mut asm = dtype.to_string().into_bytes();
                asm.push(0);
                return self.intern_type_entry(asm, false);
            }
        }
        self.intern_type_entry(buf, true)
    }

    fn intern_type(&mut self, ty: &Type) -> u64 {
        match ty {
            Type::Scalar(dt) => self.intern_dtype(dt),
            Type::Tensor(t) => self.intern_tensor_type(t),
            Type::Tuple(elems) => {
                let elem_ids: Vec<u64> = elems.iter().map(|e| self.intern_type(e)).collect();
                let mut buf = Vec::new();
                encode_varint(builtin_type::TUPLE, &mut buf);
                encode_varint(elem_ids.len() as u64, &mut buf);
                for id in elem_ids {
                    encode_varint(id, &mut buf);
                }
                self.intern_type_entry(buf, true)
            }
            Type::Function { inputs, results } => {
                let in_ids: Vec<u64> = inputs.iter().map(|t| self.intern_type(t)).collect();
                let res_ids: Vec<u64> = results.iter().map(|t| self.intern_type(t)).collect();
                let mut buf = Vec::new();
                encode_varint(builtin_type::FUNCTION, &mut buf);
                encode_varint(in_ids.len() as u64, &mut buf);
                for id in in_ids {
                    encode_varint(id, &mut buf);
                }
                encode_varint(res_ids.len() as u64, &mut buf);
                for id in res_ids {
                    encode_varint(id, &mut buf);
                }
                self.intern_type_entry(buf, true)
            }
            Type::Opaque(raw) => {
                let mut asm = raw.as_bytes().to_vec();
                asm.push(0);
                self.intern_type_entry(asm, false)
            }
        }
    }

    fn intern_tensor_type(&mut self, t: &TensorType) -> u64 {
        // Symbolic dimensions or QuantUniform element types fall back to assembly text so they
        // round-trip losslessly.
        let has_symbolic = t.shape.iter().any(|d| matches!(d, Dim::Symbolic(_)));
        if has_symbolic || matches!(t.dtype, DType::QuantUniform { .. }) {
            let mut asm = t.to_string().into_bytes();
            asm.push(0);
            return self.intern_type_entry(asm, false);
        }
        let elem_tid = self.intern_dtype(&t.dtype);
        let enc_aid = t
            .encoding
            .as_ref()
            .map(|enc| self.intern_attr(&Attribute::Opaque(enc.clone())));
        let mut buf = Vec::new();
        if enc_aid.is_some() {
            encode_varint(builtin_type::RANKED_TENSOR_WITH_ENCODING, &mut buf);
        } else {
            encode_varint(builtin_type::RANKED_TENSOR, &mut buf);
        }
        encode_varint(t.shape.len() as u64, &mut buf);
        for d in &t.shape {
            match d {
                Dim::Static(n) => encode_signed_varint(*n, &mut buf),
                Dim::Dynamic | Dim::Symbolic(_) => encode_signed_varint(i64::MIN, &mut buf),
            }
        }
        encode_varint(elem_tid, &mut buf);
        if let Some(aid) = enc_aid {
            encode_varint(aid, &mut buf);
        }
        self.intern_type_entry(buf, true)
    }

    fn intern_location(&mut self, loc: &Location) -> u64 {
        let mut buf = Vec::new();
        match loc {
            Location::Unknown => {
                encode_varint(builtin_attr::UNKNOWN_LOC, &mut buf);
            }
            Location::Named(name) => {
                let name_id = self.intern_string(name);
                let child_id = self.intern_location(&Location::Unknown);
                encode_varint(builtin_attr::NAME_LOC, &mut buf);
                encode_varint(name_id, &mut buf);
                encode_varint(child_id, &mut buf);
            }
            Location::FileLineCol { file, line, col } => {
                let file_id = self.intern_string(file);
                encode_varint(builtin_attr::FILE_LINE_COL_LOC, &mut buf);
                encode_varint(file_id, &mut buf);
                encode_varint(u64::from(*line), &mut buf);
                encode_varint(u64::from(*col), &mut buf);
            }
        }
        self.intern_attr_entry(buf, true)
    }

    fn intern_attr(&mut self, attr: &Attribute) -> u64 {
        let mut buf = Vec::new();
        match attr {
            Attribute::Bool(b) => {
                let tid = self.intern_dtype(&DType::I1);
                encode_varint(builtin_attr::INTEGER, &mut buf);
                encode_varint(tid, &mut buf);
                buf.push(u8::from(*b));
                self.intern_attr_entry(buf, true)
            }
            Attribute::Int(v) => {
                let tid = self.intern_dtype(&DType::I64);
                encode_varint(builtin_attr::INTEGER, &mut buf);
                encode_varint(tid, &mut buf);
                encode_signed_varint(*v, &mut buf);
                self.intern_attr_entry(buf, true)
            }
            Attribute::Float(v) => {
                let tid = self.intern_dtype(&DType::F64);
                encode_varint(builtin_attr::FLOAT, &mut buf);
                encode_varint(tid, &mut buf);
                encode_signed_varint(v.to_bits() as i64, &mut buf);
                self.intern_attr_entry(buf, true)
            }
            Attribute::String(s) => {
                let sid = self.intern_string(s);
                encode_varint(builtin_attr::STRING, &mut buf);
                encode_varint(sid, &mut buf);
                self.intern_attr_entry(buf, true)
            }
            Attribute::SymbolRef(s) => {
                let sid = self.intern_string(s);
                encode_varint(builtin_attr::FLAT_SYMBOL_REF, &mut buf);
                encode_varint(sid, &mut buf);
                self.intern_attr_entry(buf, true)
            }
            Attribute::Type(ty) => {
                let tid = self.intern_type(ty);
                encode_varint(builtin_attr::TYPE, &mut buf);
                encode_varint(tid, &mut buf);
                self.intern_attr_entry(buf, true)
            }
            Attribute::Array(items) => {
                let ids: Vec<u64> = items.iter().map(|a| self.intern_attr(a)).collect();
                encode_varint(builtin_attr::ARRAY, &mut buf);
                encode_varint(ids.len() as u64, &mut buf);
                for id in ids {
                    encode_varint(id, &mut buf);
                }
                self.intern_attr_entry(buf, true)
            }
            Attribute::DenseIntArray(vals) => {
                let tid = self.intern_dtype(&DType::I64);
                encode_varint(builtin_attr::DENSE_ARRAY, &mut buf);
                encode_varint(tid, &mut buf);
                encode_varint(vals.len() as u64, &mut buf);
                encode_varint((vals.len() * 8) as u64, &mut buf);
                for &v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                self.intern_attr_entry(buf, true)
            }
            Attribute::DenseF64Array(vals) => {
                let tid = self.intern_dtype(&DType::F64);
                encode_varint(builtin_attr::DENSE_ARRAY, &mut buf);
                encode_varint(tid, &mut buf);
                encode_varint(vals.len() as u64, &mut buf);
                encode_varint((vals.len() * 8) as u64, &mut buf);
                for &v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                self.intern_attr_entry(buf, true)
            }
            Attribute::DenseElements { ty, raw_literal } => {
                if let Some(blob) = encode_dense_elements_blob(ty, raw_literal) {
                    let tid = self.intern_tensor_type(ty);
                    encode_varint(builtin_attr::DENSE_INT_OR_FP_ELEMENTS, &mut buf);
                    encode_varint(tid, &mut buf);
                    encode_varint(blob.len() as u64, &mut buf);
                    buf.extend_from_slice(&blob);
                    self.intern_attr_entry(buf, true)
                } else {
                    let mut asm = attr.to_string().into_bytes();
                    asm.push(0);
                    self.intern_attr_entry(asm, false)
                }
            }
            Attribute::TensorRef { key, ty } => {
                let handle = if let Some(&h) = self.resource_handles.get(key) {
                    h
                } else {
                    let key_str_id = self.intern_string(key);
                    let h = self.resource_records.len() as u64;
                    self.resource_handles.insert(key.clone(), h);
                    self.resource_records.push(ResourceRecord {
                        key_str_id,
                        kind: ResourceKind::Empty,
                        payload: Vec::new(),
                    });
                    h
                };
                let tid = self.intern_tensor_type(ty);
                encode_varint(builtin_attr::DENSE_RESOURCE_ELEMENTS, &mut buf);
                encode_varint(tid, &mut buf);
                encode_varint(handle, &mut buf);
                self.intern_attr_entry(buf, true)
            }
            Attribute::Dictionary(map) => self.intern_attr_dict(map),
            Attribute::Opaque(raw) => {
                let mut asm = raw.as_bytes().to_vec();
                asm.push(0);
                self.intern_attr_entry(asm, false)
            }
        }
    }

    fn intern_attr_dict(&mut self, map: &IndexMap<String, Attribute>) -> u64 {
        let mut pairs = Vec::with_capacity(map.len());
        for (k, v) in map {
            let kid = self.intern_string(k);
            let vid = self.intern_attr(v);
            pairs.push((kid, vid));
        }
        let mut buf = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut buf);
        encode_varint(pairs.len() as u64, &mut buf);
        for (kid, vid) in pairs {
            encode_varint(kid, &mut buf);
            encode_varint(vid, &mut buf);
        }
        self.intern_attr_entry(buf, true)
    }

    fn encode_ir_section(&mut self) -> Result<Vec<u8>, BytecodeError> {
        let mut out = Vec::new();
        let mod_op_id = self.intern_op_name("builtin", "module");
        encode_varint(mod_op_id, &mut out);

        let mut mask = op_mask::HAS_INLINE_REGIONS;
        let mod_attrs_id = if let Some(name) = &self.module.name {
            mask |= op_mask::HAS_ATTRS;
            let mut map = IndexMap::new();
            map.insert("sym_name".to_string(), Attribute::String(name.clone()));
            Some(self.intern_attr_dict(&map))
        } else {
            None
        };
        out.push(mask);

        let loc_id = self.intern_location(&Location::Unknown);
        encode_varint(loc_id, &mut out);
        if let Some(aid) = mod_attrs_id {
            encode_varint(aid, &mut out);
        }

        // 1 region, isolated from above.
        encode_varint((1u64 << 1) | 1, &mut out);

        let mut reg_buf = Vec::new();
        let mut val_map = HashMap::new();
        self.encode_region(self.module.root_region, &mut reg_buf, &mut val_map)?;

        if self.options.version >= 1 {
            emit_section(&mut out, SectionId::Ir, &reg_buf, None);
        } else {
            out.extend_from_slice(&reg_buf);
        }
        Ok(out)
    }

    fn encode_region(
        &mut self,
        region_id: RegionId,
        out: &mut Vec<u8>,
        val_map: &mut HashMap<ValueId, u64>,
    ) -> Result<(), BytecodeError> {
        let region =
            self.module
                .regions
                .get(region_id)
                .ok_or_else(|| BytecodeError::EncodeError {
                    message: "dangling RegionId during bytecode encoding".to_string(),
                })?;
        encode_varint(region.blocks.len() as u64, out);
        if region.blocks.is_empty() {
            return Ok(());
        }
        let num_values = count_region_values(self.module, region_id);
        encode_varint(num_values as u64, out);
        for &blk_id in &region.blocks {
            self.encode_block(blk_id, out, val_map)?;
        }
        Ok(())
    }

    fn encode_block(
        &mut self,
        blk_id: BlockId,
        out: &mut Vec<u8>,
        val_map: &mut HashMap<ValueId, u64>,
    ) -> Result<(), BytecodeError> {
        let block = self
            .module
            .blocks
            .get(blk_id)
            .ok_or_else(|| BytecodeError::EncodeError {
                message: "dangling BlockId during bytecode encoding".to_string(),
            })?;
        let has_args = !block.arguments.is_empty();
        let header = ((block.ops.len() as u64) << 1) | u64::from(has_args);
        encode_varint(header, out);
        if has_args {
            encode_varint(block.arguments.len() as u64, out);
            let unk_loc = self.intern_location(&Location::Unknown);
            for &arg_id in &block.arguments {
                let arg =
                    self.module
                        .values
                        .get(arg_id)
                        .ok_or_else(|| BytecodeError::EncodeError {
                            message: "dangling block argument ValueId".to_string(),
                        })?;
                let tid = self.intern_type(&arg.ty);
                encode_varint(tid, out);
                encode_varint(unk_loc, out);
                let vid = val_map.len() as u64;
                val_map.insert(arg_id, vid);
            }
        }
        for &op_id in &block.ops {
            self.encode_operation(op_id, out, val_map)?;
        }
        Ok(())
    }

    fn encode_operation(
        &mut self,
        op_id: OpId,
        out: &mut Vec<u8>,
        val_map: &mut HashMap<ValueId, u64>,
    ) -> Result<(), BytecodeError> {
        let op = self
            .module
            .ops
            .get(op_id)
            .ok_or_else(|| BytecodeError::EncodeError {
                message: "dangling OpId during bytecode encoding".to_string(),
            })?;
        let op_name_id = self.intern_op_name(&op.name.dialect, &op.name.name);
        encode_varint(op_name_id, out);

        let mut mask = 0u8;
        if !op.attributes.is_empty() {
            mask |= op_mask::HAS_ATTRS;
        }
        if !op.results.is_empty() {
            mask |= op_mask::HAS_RESULTS;
        }
        if !op.operands.is_empty() {
            mask |= op_mask::HAS_OPERANDS;
        }
        if !op.regions.is_empty() {
            mask |= op_mask::HAS_INLINE_REGIONS;
        }
        out.push(mask);

        let loc_id = self.intern_location(&op.location);
        encode_varint(loc_id, out);

        if !op.attributes.is_empty() {
            let aid = self.intern_attr_dict(&op.attributes);
            encode_varint(aid, out);
        }

        if !op.results.is_empty() {
            encode_varint(op.results.len() as u64, out);
            for &res_id in &op.results {
                let val =
                    self.module
                        .values
                        .get(res_id)
                        .ok_or_else(|| BytecodeError::EncodeError {
                            message: "dangling op result ValueId".to_string(),
                        })?;
                let tid = self.intern_type(&val.ty);
                encode_varint(tid, out);
            }
        }

        if !op.operands.is_empty() {
            encode_varint(op.operands.len() as u64, out);
            for &operand_id in &op.operands {
                let &vid = val_map
                    .get(&operand_id)
                    .ok_or_else(|| BytecodeError::EncodeError {
                        message: format!(
                            "undefined SSA operand in operation `{}`",
                            op.name.full_name()
                        ),
                    })?;
                encode_varint(vid, out);
            }
        }

        // Register results in value map after operands (matching MLIR numbering).
        for &res_id in &op.results {
            let vid = val_map.len() as u64;
            val_map.insert(res_id, vid);
        }

        if !op.regions.is_empty() {
            let is_isolated = op.is_isolated_from_above();
            let raw = ((op.regions.len() as u64) << 1) | u64::from(is_isolated);
            encode_varint(raw, out);
            if is_isolated {
                let mut inner_buf = Vec::new();
                let mut inner_vals = HashMap::new();
                for &reg_id in &op.regions {
                    self.encode_region(reg_id, &mut inner_buf, &mut inner_vals)?;
                }
                if self.options.version >= 1 {
                    emit_section(out, SectionId::Ir, &inner_buf, None);
                } else {
                    out.extend_from_slice(&inner_buf);
                }
            } else {
                for &reg_id in &op.regions {
                    let mut scoped_vals = val_map.clone();
                    self.encode_region(reg_id, out, &mut scoped_vals)?;
                }
            }
        }
        Ok(())
    }

    fn encode_string_section(&self) -> Vec<u8> {
        let mut out = Vec::new();
        encode_varint(self.strings.len() as u64, &mut out);
        for s in self.strings.keys() {
            encode_varint((s.len() + 1) as u64, &mut out);
        }
        for s in self.strings.keys().rev() {
            out.extend_from_slice(s.as_bytes());
            out.push(0);
        }
        out
    }

    fn encode_dialect_section(&self) -> Vec<u8> {
        let mut out = Vec::new();
        encode_varint(self.dialects.len() as u64, &mut out);
        for dname in self.dialects.keys() {
            let str_id = self.strings.get(dname).copied().unwrap_or(0);
            if self.options.version >= 4 {
                encode_varint(str_id << 1, &mut out);
            } else {
                encode_varint(str_id, &mut out);
            }
        }
        // Emit op names in contiguous runs by dialect so IDs match `self.op_names`.
        let entries: Vec<(u64, &str)> = self
            .op_names
            .keys()
            .map(|(did, name)| (*did, name.as_str()))
            .collect();
        let mut i = 0;
        while i < entries.len() {
            let did = entries[i].0;
            let mut j = i + 1;
            while j < entries.len() && entries[j].0 == did {
                j += 1;
            }
            encode_varint(did, &mut out);
            encode_varint((j - i) as u64, &mut out);
            for &(_, name) in &entries[i..j] {
                let str_id = self.strings.get(name).copied().unwrap_or(0);
                if self.options.version >= 6 {
                    // `isRegistered = 0` so downstream readers use standard DictionaryAttr.
                    encode_varint(str_id << 1, &mut out);
                } else {
                    encode_varint(str_id, &mut out);
                }
            }
            i = j;
        }
        out
    }

    fn encode_resource_sections(&self) -> (Vec<u8>, Vec<u8>) {
        if self.resource_records.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut off_sec = Vec::new();
        let mut data_sec = Vec::new();
        // 0 external resource groups.
        encode_varint(0, &mut off_sec);
        // 1 dialect resource group for `builtin` (dialect 0).
        encode_varint(0, &mut off_sec);
        encode_varint(self.resource_records.len() as u64, &mut off_sec);
        for rec in &self.resource_records {
            encode_varint(rec.key_str_id, &mut off_sec);
            encode_varint(rec.payload.len() as u64, &mut off_sec);
            off_sec.push(rec.kind as u8);
            data_sec.extend_from_slice(&rec.payload);
        }
        (off_sec, data_sec)
    }

    fn encode_attr_type_sections(&self) -> (Vec<u8>, Vec<u8>) {
        let mut off_sec = Vec::new();
        let mut data_sec = Vec::new();
        encode_varint(self.attrs.len() as u64, &mut off_sec);
        encode_varint(self.types.len() as u64, &mut off_sec);

        if !self.attrs.is_empty() {
            // All attributes belong to `builtin` (dialect 0).
            encode_varint(0, &mut off_sec);
            encode_varint(self.attrs.len() as u64, &mut off_sec);
            for entry in &self.attrs {
                let size_and_flag =
                    ((entry.bytes.len() as u64) << 1) | u64::from(entry.has_custom_encoding);
                encode_varint(size_and_flag, &mut off_sec);
                data_sec.extend_from_slice(&entry.bytes);
            }
        }
        if !self.types.is_empty() {
            // All types belong to `builtin` (dialect 0).
            encode_varint(0, &mut off_sec);
            encode_varint(self.types.len() as u64, &mut off_sec);
            for entry in &self.types {
                let size_and_flag =
                    ((entry.bytes.len() as u64) << 1) | u64::from(entry.has_custom_encoding);
                encode_varint(size_and_flag, &mut off_sec);
                data_sec.extend_from_slice(&entry.bytes);
            }
        }
        (off_sec, data_sec)
    }
}

fn count_region_values(module: &Module, region_id: RegionId) -> usize {
    let Some(region) = module.regions.get(region_id) else {
        return 0;
    };
    let mut total = 0usize;
    for &blk_id in &region.blocks {
        let Some(block) = module.blocks.get(blk_id) else {
            continue;
        };
        total += block.arguments.len();
        for &op_id in &block.ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            total += op.results.len();
            if !op.is_isolated_from_above() {
                for &child_reg in &op.regions {
                    total += count_region_values(module, child_reg);
                }
            }
        }
    }
    total
}

fn collect_tensor_refs_in_block(
    module: &Module,
    block_id: BlockId,
    out: &mut IndexMap<String, TensorType>,
) {
    let Some(block) = module.blocks.get(block_id) else {
        return;
    };
    for &op_id in &block.ops {
        let Some(op) = module.ops.get(op_id) else {
            continue;
        };
        for attr in op.attributes.values() {
            collect_tensor_refs_in_attr(attr, out);
        }
        for &reg_id in &op.regions {
            if let Some(reg) = module.regions.get(reg_id) {
                for &child_blk in &reg.blocks {
                    collect_tensor_refs_in_block(module, child_blk, out);
                }
            }
        }
    }
}

fn collect_tensor_refs_in_attr(attr: &Attribute, out: &mut IndexMap<String, TensorType>) {
    match attr {
        Attribute::TensorRef { key, ty } => {
            out.entry(key.clone()).or_insert_with(|| ty.clone());
        }
        Attribute::Array(items) => {
            for item in items {
                collect_tensor_refs_in_attr(item, out);
            }
        }
        Attribute::Dictionary(map) => {
            for val in map.values() {
                collect_tensor_refs_in_attr(val, out);
            }
        }
        _ => {}
    }
}

fn serialize_tensor_entry_bytes(entry: &TensorEntry) -> Option<Vec<u8>> {
    match &entry.backing {
        TensorBacking::InMemory(bytes) => Some(bytes.clone()),
        TensorBacking::F32Data(vals) => {
            let mut out = Vec::new();
            match entry.ty.dtype {
                DType::F16 => {
                    out.reserve(vals.len().saturating_mul(2));
                    for &v in vals {
                        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                    }
                }
                DType::BF16 => {
                    out.reserve(vals.len().saturating_mul(2));
                    for &v in vals {
                        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                    }
                }
                DType::F64 => {
                    out.reserve(vals.len().saturating_mul(8));
                    for &v in vals {
                        out.extend_from_slice(&f64::from(v).to_le_bytes());
                    }
                }
                _ => {
                    out.reserve(vals.len().saturating_mul(4));
                    for &v in vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Some(out)
        }
        TensorBacking::SplatF32(val) => {
            let count = usize::try_from(entry.ty.num_elements()?).ok()?;
            if count > MAX_INLINE_DENSE_ELEMENTS {
                return None;
            }
            let elem = encode_f64_as_dtype_bytes(&entry.ty.dtype, f64::from(*val));
            let mut out = Vec::with_capacity(count.checked_mul(elem.len())?);
            for _ in 0..count {
                out.extend_from_slice(&elem);
            }
            Some(out)
        }
        TensorBacking::QuantizedI8 { data, .. } => Some(data.iter().map(|&v| v as u8).collect()),
        TensorBacking::ExternalFile { .. }
        | TensorBacking::Symbolic
        | TensorBacking::QuantizedBlocks { .. } => None,
    }
}

fn encode_dense_elements_blob(ty: &TensorType, raw_literal: &str) -> Option<Vec<u8>> {
    let trimmed = raw_literal.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return Some(Vec::new());
    }
    // Hex literal: `"0x..."`
    if let Some(inner) = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .and_then(|s| s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")))
    {
        if !inner.len().is_multiple_of(2) {
            return None;
        }
        let mut bytes = Vec::with_capacity(inner.len() / 2);
        for pair in inner.as_bytes().as_chunks::<2>().0 {
            let hi = (pair[0] as char).to_digit(16)?;
            let lo = (pair[1] as char).to_digit(16)?;
            bytes.push(((hi << 4) | lo) as u8);
        }
        return Some(bytes);
    }
    // Boolean scalar splat
    if matches!(ty.dtype, DType::I1) {
        if trimmed == "true" {
            return Some(vec![1u8]);
        }
        if trimmed == "false" {
            return Some(vec![0u8]);
        }
    }
    // Scalar splat (numeric)
    if !trimmed.starts_with('[') {
        if let Ok(v) = trimmed.parse::<i64>() {
            return Some(encode_i64_as_dtype_bytes(&ty.dtype, v));
        }
        if let Ok(v) = trimmed.parse::<f64>() {
            return Some(encode_f64_as_dtype_bytes(&ty.dtype, v));
        }
        return None;
    }
    // Bracketed array
    if ty.dtype.is_float() {
        let expected_len = usize::try_from(ty.num_elements()?).ok()?;
        let vals = parse_dense_f32_literal(trimmed, expected_len)?;
        let mut out = Vec::new();
        for v in vals {
            out.extend_from_slice(&encode_f64_as_dtype_bytes(&ty.dtype, f64::from(v)));
        }
        return Some(out);
    }
    let mut out = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim().trim_matches(|c| c == '[' || c == ']').trim();
        if t.is_empty() {
            continue;
        }
        if matches!(ty.dtype, DType::I1) {
            let b = match t {
                "true" | "1" => 1u8,
                "false" | "0" => 0u8,
                _ => return None,
            };
            out.push(b);
        } else {
            let v = t.parse::<i64>().ok()?;
            out.extend_from_slice(&encode_i64_as_dtype_bytes(&ty.dtype, v));
        }
    }
    if matches!(ty.dtype, DType::I1) {
        let mut packed = vec![0u8; out.len().div_ceil(8)];
        for (i, &bit) in out.iter().enumerate() {
            if bit != 0 {
                packed[i / 8] |= 1 << (i % 8);
            }
        }
        return Some(packed);
    }
    Some(out)
}

fn encode_f64_as_dtype_bytes(dtype: &DType, val: f64) -> Vec<u8> {
    match dtype {
        DType::F16 => f32_to_f16_bits(val as f32).to_le_bytes().to_vec(),
        DType::BF16 => f32_to_bf16_bits(val as f32).to_le_bytes().to_vec(),
        DType::F32 => (val as f32).to_le_bytes().to_vec(),
        DType::F64 => val.to_le_bytes().to_vec(),
        DType::I1 => vec![u8::from(val != 0.0)],
        DType::I4 | DType::I8 | DType::QuantUniform { .. } => vec![(val as i8) as u8],
        DType::U4 | DType::U8 | DType::F8E4M3FN | DType::F8E5M2 => vec![val as u8],
        DType::I16 => (val as i16).to_le_bytes().to_vec(),
        DType::U16 => (val as u16).to_le_bytes().to_vec(),
        DType::I32 => (val as i32).to_le_bytes().to_vec(),
        DType::U32 => (val as u32).to_le_bytes().to_vec(),
        DType::I64 | DType::Index => (val as i64).to_le_bytes().to_vec(),
        DType::U64 => (val as u64).to_le_bytes().to_vec(),
    }
}

fn encode_i64_as_dtype_bytes(dtype: &DType, val: i64) -> Vec<u8> {
    match dtype {
        DType::I1 => vec![u8::from(val != 0)],
        DType::I4 | DType::I8 | DType::QuantUniform { .. } => vec![(val as i8) as u8],
        DType::U4 | DType::U8 | DType::F8E4M3FN | DType::F8E5M2 => vec![val as u8],
        DType::I16 => (val as i16).to_le_bytes().to_vec(),
        DType::U16 => (val as u16).to_le_bytes().to_vec(),
        DType::I32 => (val as i32).to_le_bytes().to_vec(),
        DType::U32 => (val as u32).to_le_bytes().to_vec(),
        DType::I64 | DType::Index => val.to_le_bytes().to_vec(),
        DType::U64 => (val as u64).to_le_bytes().to_vec(),
        DType::F16 => f32_to_f16_bits(val as f32).to_le_bytes().to_vec(),
        DType::BF16 => f32_to_bf16_bits(val as f32).to_le_bytes().to_vec(),
        DType::F32 => (val as f32).to_le_bytes().to_vec(),
        DType::F64 => (val as f64).to_le_bytes().to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::{parse_mlir_bytecode, parse_mlir_bytecode_with_max_tensor_store};
    use crate::{parse_mlir, print_mlir};

    #[test]
    fn test_roundtrip_all_bytecode_versions() {
        let mlir = concat!(
            "module @demo {\n",
            "  func.func @add_mul(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<2x4xf32> ",
            "loc(\"demo.py\":10:2) {\n",
            "    %c = stablehlo.constant dense<2.0> : tensor<2x4xf32> loc(\"const_two\")\n",
            "    %s = stablehlo.add %x, %y : tensor<2x4xf32>\n",
            "    %p = stablehlo.multiply %s, %c : tensor<2x4xf32>\n",
            "    return %p : tensor<2x4xf32>\n",
            "  }\n",
            "}\n"
        );
        let original = parse_mlir(mlir).expect("parse text mlir");
        for ver in MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION {
            let opts = BytecodeWriteOptions {
                version: ver,
                ..BytecodeWriteOptions::default()
            };
            let bc = write_mlir_bytecode_with_options(&original, opts).expect("encode bytecode");
            assert!(super::super::encoding::is_mlir_bytecode(&bc));
            let decoded = parse_mlir_bytecode(&bc).expect("decode bytecode");
            assert_eq!(decoded.name.as_deref(), Some("demo"));
            assert!(decoded.verify().is_ok());
            assert_eq!(decoded.functions().len(), 1);
            let fn_id = decoded.functions()[0];
            assert_eq!(
                decoded.ops[fn_id].location,
                Location::FileLineCol {
                    file: "demo.py".to_string(),
                    line: 10,
                    col: 2,
                }
            );
            let printed = print_mlir(&decoded);
            assert!(printed.contains("stablehlo.add"));
            assert!(printed.contains("stablehlo.multiply"));
        }
    }

    #[test]
    fn test_roundtrip_dense_resource_and_policy() {
        let mut module = Module::new(Some("weights_mod".to_string()));
        let ty = TensorType::static_shape(&[2, 2], DType::F32);
        let vals = vec![1.0f32, 2.0, 3.0, 4.0];
        module
            .tensor_store
            .try_insert(TensorEntry::from_f32("w0", ty.clone(), vals.clone()))
            .expect("insert w0");

        let fn_blk = module.create_block(None);
        let mut c_attrs = IndexMap::new();
        c_attrs.insert(
            "value".to_string(),
            Attribute::TensorRef {
                key: "w0".to_string(),
                ty: ty.clone(),
            },
        );
        let c_op = module.add_operation(
            fn_blk,
            crate::OpName::new("stablehlo", "constant"),
            smallvec::SmallVec::new(),
            vec![(Some("w".to_string()), Type::Tensor(ty.clone()))],
            c_attrs,
            Vec::new(),
            false,
            Location::Unknown,
        );
        let c_val = module.ops[c_op].results[0];
        module.add_operation(
            fn_blk,
            crate::OpName::new("func", "return"),
            smallvec::smallvec![c_val],
            Vec::new(),
            IndexMap::new(),
            Vec::new(),
            false,
            Location::Unknown,
        );
        let fn_reg = module.create_region(vec![fn_blk]);
        let mut fn_attrs = IndexMap::new();
        fn_attrs.insert(
            "sym_name".to_string(),
            Attribute::String("main".to_string()),
        );
        fn_attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: Vec::new(),
                results: vec![Type::Tensor(ty)],
            }),
        );
        let root_blk = module.body_block();
        module.add_operation(
            root_blk,
            crate::OpName::new("func", "func"),
            smallvec::SmallVec::new(),
            Vec::new(),
            fn_attrs,
            vec![fn_reg],
            false,
            Location::Unknown,
        );

        // Policy: Auto (default) emits the 16-byte resource blob.
        let (bc, report) =
            write_mlir_bytecode_with_report(&module, BytecodeWriteOptions::default())
                .expect("encode with resources");
        assert_eq!(report.emitted_count, 1);
        assert_eq!(report.emitted_bytes, 16);
        assert!(report.omitted.is_empty());

        let decoded = parse_mlir_bytecode(&bc).expect("decode with resources");
        let loaded = decoded
            .tensor_store
            .get("w0")
            .expect("w0 loaded into tensor_store");
        assert_eq!(loaded.to_f32_vec().expect("f32 vec"), vals);

        // Policy: Auto with tiny byte cap omits resource and reports it.
        let (bc_capped, cap_report) = write_mlir_bytecode_with_report(
            &module,
            BytecodeWriteOptions {
                max_inline_resource_bytes: 8,
                ..BytecodeWriteOptions::default()
            },
        )
        .expect("encode capped");
        assert_eq!(cap_report.emitted_count, 0);
        assert_eq!(cap_report.omitted.len(), 1);
        assert_eq!(
            cap_report.omitted[0].reason,
            OmittedResourceReason::ExceedsByteCap
        );
        let decoded_capped = parse_mlir_bytecode(&bc_capped).expect("decode capped");
        assert!(decoded_capped.tensor_store.get("w0").is_none());

        // Policy: Never omits resource.
        let (_, never_report) = write_mlir_bytecode_with_report(
            &module,
            BytecodeWriteOptions {
                emit_resources: ResourceEmitPolicy::Never,
                ..BytecodeWriteOptions::default()
            },
        )
        .expect("encode never");
        assert_eq!(never_report.emitted_count, 0);
        assert_eq!(
            never_report.omitted[0].reason,
            OmittedResourceReason::PolicyNever
        );

        // Budget enforcement during decode.
        let err = parse_mlir_bytecode_with_max_tensor_store(&bc, 4)
            .expect_err("budget should reject 16-byte tensor");
        assert!(matches!(err, BytecodeError::MemoryBudgetExceeded { .. }));
    }

    #[test]
    fn test_roundtrip_oversized_bitpacked_i1_dense_elements() {
        let num_elems = MAX_INLINE_DENSE_ELEMENTS + 8;
        let ty = TensorType::static_shape(&[num_elems as i64], DType::I1);
        let packed_len = num_elems.div_ceil(8);
        let mut raw_hex = String::with_capacity(packed_len * 2 + 4);
        raw_hex.push_str("\"0x");
        for i in 0..packed_len {
            let byte = if i == 0 {
                "A5"
            } else if i + 1 == packed_len {
                "5A"
            } else {
                "00"
            };
            raw_hex.push_str(byte);
        }
        raw_hex.push('"');

        let encoded_blob =
            encode_dense_elements_blob(&ty, &raw_hex).expect("encode oversized i1 hex literal");
        assert_eq!(encoded_blob.len(), packed_len);
        assert_eq!(encoded_blob[0], 0xA5);
        assert_eq!(encoded_blob[packed_len - 1], 0x5A);

        let mut module = Module::new(Some("i1_over_cap".to_string()));
        let fn_blk = module.create_block(None);
        let mut c_attrs = IndexMap::new();
        c_attrs.insert(
            "value".to_string(),
            Attribute::DenseElements {
                ty: ty.clone(),
                raw_literal: raw_hex.as_str().into(),
            },
        );
        let c_op = module.add_operation(
            fn_blk,
            crate::OpName::new("arith", "constant"),
            smallvec::SmallVec::new(),
            vec![(Some("c".to_string()), Type::Tensor(ty.clone()))],
            c_attrs,
            Vec::new(),
            false,
            Location::Unknown,
        );
        let c_val = module.ops[c_op].results[0];
        module.add_operation(
            fn_blk,
            crate::OpName::new("func", "return"),
            smallvec::smallvec![c_val],
            Vec::new(),
            IndexMap::new(),
            Vec::new(),
            false,
            Location::Unknown,
        );
        let fn_reg = module.create_region(vec![fn_blk]);
        let mut fn_attrs = IndexMap::new();
        fn_attrs.insert("sym_name".to_string(), Attribute::String("f".to_string()));
        fn_attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: Vec::new(),
                results: vec![Type::Tensor(ty.clone())],
            }),
        );
        let root_blk = module.body_block();
        module.add_operation(
            root_blk,
            crate::OpName::new("func", "func"),
            smallvec::SmallVec::new(),
            Vec::new(),
            fn_attrs,
            vec![fn_reg],
            false,
            Location::Unknown,
        );

        let bc = write_mlir_bytecode(&module).expect("encode oversized i1 module");
        let decoded = parse_mlir_bytecode(&bc).expect("decode oversized i1 module");
        let fn_id = decoded.functions()[0];
        let fn_region = decoded.ops[fn_id].regions[0];
        let fn_block = decoded.regions[fn_region].blocks[0];
        let const_op = decoded.blocks[fn_block].ops[0];
        let Some(Attribute::DenseElements { raw_literal, .. }) =
            decoded.ops[const_op].attributes.get("value")
        else {
            panic!("expected DenseElements attribute");
        };
        assert_eq!(raw_literal.as_ref(), raw_hex.as_str());
        let reencoded =
            encode_dense_elements_blob(&ty, raw_literal).expect("re-encode decoded hex literal");
        assert_eq!(reencoded, encoded_blob);
    }
}
