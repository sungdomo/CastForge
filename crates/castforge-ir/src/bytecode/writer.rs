//! Pure-Rust MLIR bytecode (`.mlirbc`) writer and [`MlirBytecodeWriteTranslator`]
//! (`castforge_ir::bytecode::writer`).

use super::encoding::{
    BytecodeError, BytecodeWriteOptions, MAX_BYTECODE_VERSION, MIN_BYTECODE_VERSION,
    MLIR_BYTECODE_MAGIC, ResourceKind, SectionId, builtin_attr, builtin_type, emit_section,
    encode_signed_varint, encode_varint, op_mask,
};
use crate::tensor_store::trim_dense_element;
use crate::{
    Attribute, BlockId, DType, Dim, Location, MAX_INLINE_DENSE_ELEMENTS, Module, OmittedResource,
    OmittedResourceReason, OpId, Payload, RegionId, ResourceEmitPolicy, ResourcePrintReport,
    TensorBacking, TensorEntry, TensorType, Translator, Type, ValueId, f32_to_bf16_bits,
    f32_to_f8e4m3fn_bits, f32_to_f8e5m2_bits, f32_to_f16_bits, parse_dense_f32_literal,
};
use anyhow::Result;
use indexmap::{Equivalent, IndexMap, IndexSet};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::io::Write as _;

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

#[derive(PartialEq, Eq)]
struct EncodedEntry {
    bytes: Vec<u8>,
    has_custom_encoding: bool,
}

impl Hash for EncodedEntry {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bytes.as_slice().hash(state);
        self.has_custom_encoding.hash(state);
    }
}

#[derive(PartialEq, Eq)]
struct EncodedEntryRef<'a> {
    bytes: &'a [u8],
    has_custom_encoding: bool,
}

impl Hash for EncodedEntryRef<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bytes.hash(state);
        self.has_custom_encoding.hash(state);
    }
}

impl Equivalent<EncodedEntry> for EncodedEntryRef<'_> {
    fn equivalent(&self, key: &EncodedEntry) -> bool {
        self.has_custom_encoding == key.has_custom_encoding && self.bytes == key.bytes.as_slice()
    }
}

struct ScopedValueMap {
    map: HashMap<ValueId, u64>,
    undo: Vec<(ValueId, Option<u64>)>,
    scope_depth: usize,
}

impl ScopedValueMap {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            undo: Vec::new(),
            scope_depth: 0,
        }
    }

    fn get(&self, id: &ValueId) -> Option<u64> {
        self.map.get(id).copied()
    }

    fn define(&mut self, id: ValueId) -> u64 {
        let vid = self.map.len() as u64;
        let prev = self.map.insert(id, vid);
        if self.scope_depth > 0 {
            self.undo.push((id, prev));
        }
        vid
    }

    fn push_scope(&mut self) -> usize {
        self.scope_depth += 1;
        self.undo.len()
    }

    fn pop_scope(&mut self, mark: usize) {
        self.scope_depth = self.scope_depth.saturating_sub(1);
        while self.undo.len() > mark {
            if let Some((id, prev)) = self.undo.pop() {
                if let Some(old_vid) = prev {
                    self.map.insert(id, old_vid);
                } else {
                    self.map.remove(&id);
                }
            }
        }
    }
}

struct ResourceRecord<'a> {
    key_str_id: u64,
    kind: ResourceKind,
    payload_len: usize,
    entry: Option<&'a TensorEntry>,
}

/// Stateful pure-Rust MLIR bytecode writer.
pub struct MlirBytecodeWriter<'a> {
    module: &'a Module,
    options: BytecodeWriteOptions,
    strings: IndexMap<String, u64>,
    dialects: IndexMap<String, u64>,
    op_names: IndexSet<(u64, u64)>,
    types: IndexSet<EncodedEntry>,
    attrs: IndexSet<EncodedEntry>,
    resource_handles: IndexMap<String, u64>,
    resource_records: Vec<ResourceRecord<'a>>,
    resource_data_len: usize,
    resource_report: ResourcePrintReport,
    scratch: Vec<u8>,
}

impl<'a> MlirBytecodeWriter<'a> {
    /// Creates a new bytecode writer for `module`.
    pub fn new(module: &'a Module, options: BytecodeWriteOptions) -> Self {
        Self {
            module,
            options,
            strings: IndexMap::new(),
            dialects: IndexMap::new(),
            op_names: IndexSet::new(),
            types: IndexSet::new(),
            attrs: IndexSet::new(),
            resource_handles: IndexMap::new(),
            resource_records: Vec::new(),
            resource_data_len: 0,
            resource_report: ResourcePrintReport::default(),
            scratch: Vec::with_capacity(64),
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
        let res_off_bytes = self.encode_resource_offset_section();
        let (attr_type_off_bytes, attr_type_bytes) = self.encode_attr_type_sections();
        let string_bytes = self.encode_string_section();

        // Assemble final bytecode file with precomputed capacity so resource payloads
        // stream directly into `out` in a single copy without reallocations.
        let framing_overhead = 128usize.saturating_add(self.options.producer.len());
        let total_cap = framing_overhead
            .saturating_add(string_bytes.len())
            .saturating_add(dialect_bytes.len())
            .saturating_add(res_off_bytes.len())
            .saturating_add(self.resource_data_len)
            .saturating_add(attr_type_off_bytes.len())
            .saturating_add(attr_type_bytes.len())
            .saturating_add(ir_bytes.len());
        let mut out = Vec::with_capacity(total_cap);
        out.extend_from_slice(&MLIR_BYTECODE_MAGIC);
        encode_varint(self.options.version, &mut out);
        out.extend_from_slice(self.options.producer.as_bytes());
        out.push(0);

        emit_section(&mut out, SectionId::String, &string_bytes, None);
        emit_section(&mut out, SectionId::Dialect, &dialect_bytes, None);
        if !self.resource_records.is_empty() {
            emit_section(&mut out, SectionId::ResourceOffset, &res_off_bytes, None);
            self.write_resource_data_section(&mut out)?;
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
        let name_str_id = self.intern_string(name);
        let (id, _) = self.op_names.insert_full((did, name_str_id));
        id as u64
    }

    fn prepare_resources(&mut self) {
        let mut referenced: IndexSet<&'a str> = IndexSet::new();
        collect_tensor_refs_in_block(self.module, self.module.body_block(), &mut referenced);
        if referenced.is_empty() {
            return;
        }
        self.resource_records.reserve(referenced.len());
        self.resource_handles.reserve(referenced.len());
        for key in referenced {
            let key_str_id = self.intern_string(key);
            let handle_id = self.resource_records.len() as u64;
            self.resource_handles.insert(key.to_string(), handle_id);

            let Some(entry) = self.module.tensor_store.get(key) else {
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Empty,
                    payload_len: 0,
                    entry: None,
                });
                continue;
            };

            if self.options.emit_resources == ResourceEmitPolicy::Never {
                self.resource_report.omitted.push(OmittedResource {
                    key: key.to_string(),
                    byte_len: entry.storage_bytes(),
                    reason: OmittedResourceReason::PolicyNever,
                });
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Empty,
                    payload_len: 0,
                    entry: None,
                });
                continue;
            }

            let maybe_blob = match &entry.backing {
                TensorBacking::ExternalFile { .. } => {
                    self.resource_report.omitted.push(OmittedResource {
                        key: key.to_string(),
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::ExternalFile,
                    });
                    None
                }
                TensorBacking::Symbolic => {
                    self.resource_report.omitted.push(OmittedResource {
                        key: key.to_string(),
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::Symbolic,
                    });
                    None
                }
                TensorBacking::QuantizedBlocks { .. } => {
                    self.resource_report.omitted.push(OmittedResource {
                        key: key.to_string(),
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::QuantizedBlocks,
                    });
                    None
                }
                TensorBacking::InMemory(_)
                | TensorBacking::F32Data(_)
                | TensorBacking::SplatF32(_)
                | TensorBacking::QuantizedI8 { .. } => {
                    // Alignment varint `1` encodes as 1 byte (`0x03`).
                    if let Some(raw_len) = serialized_resource_byte_len(entry)
                        && let Some(payload_len) = raw_len.checked_add(1)
                    {
                        let within_cap = match self.options.emit_resources {
                            ResourceEmitPolicy::Auto => self
                                .resource_report
                                .emitted_bytes
                                .checked_add(raw_len)
                                .is_some_and(|t| t <= self.options.max_inline_resource_bytes),
                            ResourceEmitPolicy::Always => true,
                            ResourceEmitPolicy::Never => false,
                        };
                        if !within_cap {
                            self.resource_report.omitted.push(OmittedResource {
                                key: key.to_string(),
                                byte_len: raw_len,
                                reason: OmittedResourceReason::ExceedsByteCap,
                            });
                            None
                        } else if let Some(new_total) =
                            self.resource_data_len.checked_add(payload_len)
                        {
                            self.resource_data_len = new_total;
                            self.resource_report.emitted_count += 1;
                            self.resource_report.emitted_bytes =
                                self.resource_report.emitted_bytes.saturating_add(raw_len);
                            Some((payload_len, entry))
                        } else {
                            self.resource_report.omitted.push(OmittedResource {
                                key: key.to_string(),
                                byte_len: raw_len,
                                reason: OmittedResourceReason::ExceedsByteCap,
                            });
                            None
                        }
                    } else {
                        self.resource_report.omitted.push(OmittedResource {
                            key: key.to_string(),
                            byte_len: entry.storage_bytes(),
                            reason: OmittedResourceReason::ExceedsByteCap,
                        });
                        None
                    }
                }
            };

            if let Some((payload_len, entry)) = maybe_blob {
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Blob,
                    payload_len,
                    entry: Some(entry),
                });
            } else {
                self.resource_records.push(ResourceRecord {
                    key_str_id,
                    kind: ResourceKind::Empty,
                    payload_len: 0,
                    entry: None,
                });
            }
        }
    }

    fn intern_type_from_scratch(&mut self, has_custom_encoding: bool) -> u64 {
        let key = EncodedEntryRef {
            bytes: self.scratch.as_slice(),
            has_custom_encoding,
        };
        if let Some(idx) = self.types.get_index_of(&key) {
            return idx as u64;
        }
        let (idx, _) = self.types.insert_full(EncodedEntry {
            bytes: self.scratch.clone(),
            has_custom_encoding,
        });
        idx as u64
    }

    fn intern_attr_from_scratch(&mut self, has_custom_encoding: bool) -> u64 {
        let key = EncodedEntryRef {
            bytes: self.scratch.as_slice(),
            has_custom_encoding,
        };
        if let Some(idx) = self.attrs.get_index_of(&key) {
            return idx as u64;
        }
        let (idx, _) = self.attrs.insert_full(EncodedEntry {
            bytes: self.scratch.clone(),
            has_custom_encoding,
        });
        idx as u64
    }

    fn intern_opaque_attr(&mut self, raw: &str) -> u64 {
        self.scratch.clear();
        self.scratch.extend_from_slice(raw.as_bytes());
        self.scratch.push(0);
        self.intern_attr_from_scratch(false)
    }

    fn intern_dtype(&mut self, dtype: &DType) -> u64 {
        self.scratch.clear();
        match dtype {
            DType::I1 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint(1 << 2, &mut self.scratch);
            }
            DType::I4 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint(4 << 2, &mut self.scratch);
            }
            DType::I8 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint(8 << 2, &mut self.scratch);
            }
            DType::I16 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint(16 << 2, &mut self.scratch);
            }
            DType::I32 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint(32 << 2, &mut self.scratch);
            }
            DType::I64 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint(64 << 2, &mut self.scratch);
            }
            DType::U4 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint((4 << 2) | 2, &mut self.scratch);
            }
            DType::U8 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint((8 << 2) | 2, &mut self.scratch);
            }
            DType::U16 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint((16 << 2) | 2, &mut self.scratch);
            }
            DType::U32 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint((32 << 2) | 2, &mut self.scratch);
            }
            DType::U64 => {
                encode_varint(builtin_type::INTEGER, &mut self.scratch);
                encode_varint((64 << 2) | 2, &mut self.scratch);
            }
            DType::F8E5M2 => encode_varint(builtin_type::F8E5M2, &mut self.scratch),
            DType::F8E4M3FN => encode_varint(builtin_type::F8E4M3FN, &mut self.scratch),
            DType::F16 => encode_varint(builtin_type::F16, &mut self.scratch),
            DType::BF16 => encode_varint(builtin_type::BF16, &mut self.scratch),
            DType::F32 => encode_varint(builtin_type::F32, &mut self.scratch),
            DType::F64 => encode_varint(builtin_type::F64, &mut self.scratch),
            DType::Index => encode_varint(builtin_type::INDEX, &mut self.scratch),
            DType::QuantUniform { .. } => {
                let _ = write!(&mut self.scratch, "{dtype}");
                self.scratch.push(0);
                return self.intern_type_from_scratch(false);
            }
        }
        self.intern_type_from_scratch(true)
    }

    fn intern_type(&mut self, ty: &Type) -> u64 {
        match ty {
            Type::Scalar(dt) => self.intern_dtype(dt),
            Type::Tensor(t) => self.intern_tensor_type(t),
            Type::Tuple(elems) => {
                let elem_ids: SmallVec<[u64; 8]> =
                    elems.iter().map(|e| self.intern_type(e)).collect();
                self.scratch.clear();
                encode_varint(builtin_type::TUPLE, &mut self.scratch);
                encode_varint(elem_ids.len() as u64, &mut self.scratch);
                for id in elem_ids {
                    encode_varint(id, &mut self.scratch);
                }
                self.intern_type_from_scratch(true)
            }
            Type::Function { inputs, results } => {
                let in_ids: SmallVec<[u64; 8]> =
                    inputs.iter().map(|t| self.intern_type(t)).collect();
                let res_ids: SmallVec<[u64; 8]> =
                    results.iter().map(|t| self.intern_type(t)).collect();
                self.scratch.clear();
                encode_varint(builtin_type::FUNCTION, &mut self.scratch);
                encode_varint(in_ids.len() as u64, &mut self.scratch);
                for id in in_ids {
                    encode_varint(id, &mut self.scratch);
                }
                encode_varint(res_ids.len() as u64, &mut self.scratch);
                for id in res_ids {
                    encode_varint(id, &mut self.scratch);
                }
                self.intern_type_from_scratch(true)
            }
            Type::Opaque(raw) => {
                self.scratch.clear();
                self.scratch.extend_from_slice(raw.as_bytes());
                self.scratch.push(0);
                self.intern_type_from_scratch(false)
            }
        }
    }

    fn intern_tensor_type(&mut self, t: &TensorType) -> u64 {
        // Symbolic dimensions or QuantUniform element types fall back to assembly text so they
        // round-trip losslessly.
        let has_symbolic = t.shape.iter().any(|d| matches!(d, Dim::Symbolic(_)));
        if has_symbolic || matches!(t.dtype, DType::QuantUniform { .. }) {
            self.scratch.clear();
            let _ = write!(&mut self.scratch, "{t}");
            self.scratch.push(0);
            return self.intern_type_from_scratch(false);
        }
        let elem_tid = self.intern_dtype(&t.dtype);
        let enc_aid = t
            .encoding
            .as_deref()
            .map(|enc| self.intern_opaque_attr(enc));
        self.scratch.clear();
        if enc_aid.is_some() {
            encode_varint(builtin_type::RANKED_TENSOR_WITH_ENCODING, &mut self.scratch);
        } else {
            encode_varint(builtin_type::RANKED_TENSOR, &mut self.scratch);
        }
        encode_varint(t.shape.len() as u64, &mut self.scratch);
        for d in &t.shape {
            match d {
                Dim::Static(n) => encode_signed_varint(*n, &mut self.scratch),
                Dim::Dynamic | Dim::Symbolic(_) => {
                    encode_signed_varint(i64::MIN, &mut self.scratch);
                }
            }
        }
        encode_varint(elem_tid, &mut self.scratch);
        if let Some(aid) = enc_aid {
            encode_varint(aid, &mut self.scratch);
        }
        self.intern_type_from_scratch(true)
    }

    fn intern_location(&mut self, loc: &Location) -> u64 {
        match loc {
            Location::Unknown => {
                self.scratch.clear();
                encode_varint(builtin_attr::UNKNOWN_LOC, &mut self.scratch);
            }
            Location::Named(name) => {
                let name_id = self.intern_string(name);
                let child_id = self.intern_location(&Location::Unknown);
                self.scratch.clear();
                encode_varint(builtin_attr::NAME_LOC, &mut self.scratch);
                encode_varint(name_id, &mut self.scratch);
                encode_varint(child_id, &mut self.scratch);
            }
            Location::FileLineCol { file, line, col } => {
                let file_id = self.intern_string(file);
                self.scratch.clear();
                encode_varint(builtin_attr::FILE_LINE_COL_LOC, &mut self.scratch);
                encode_varint(file_id, &mut self.scratch);
                encode_varint(u64::from(*line), &mut self.scratch);
                encode_varint(u64::from(*col), &mut self.scratch);
            }
        }
        self.intern_attr_from_scratch(true)
    }

    fn intern_attr(&mut self, attr: &Attribute) -> u64 {
        match attr {
            Attribute::Bool(b) => {
                let tid = self.intern_dtype(&DType::I1);
                self.scratch.clear();
                encode_varint(builtin_attr::INTEGER, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                self.scratch.push(u8::from(*b));
                self.intern_attr_from_scratch(true)
            }
            Attribute::Int(v) => {
                let tid = self.intern_dtype(&DType::I64);
                self.scratch.clear();
                encode_varint(builtin_attr::INTEGER, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                encode_signed_varint(*v, &mut self.scratch);
                self.intern_attr_from_scratch(true)
            }
            Attribute::Float(v) => {
                let tid = self.intern_dtype(&DType::F64);
                self.scratch.clear();
                encode_varint(builtin_attr::FLOAT, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                encode_signed_varint(v.to_bits() as i64, &mut self.scratch);
                self.intern_attr_from_scratch(true)
            }
            Attribute::String(s) => {
                let sid = self.intern_string(s);
                self.scratch.clear();
                encode_varint(builtin_attr::STRING, &mut self.scratch);
                encode_varint(sid, &mut self.scratch);
                self.intern_attr_from_scratch(true)
            }
            Attribute::SymbolRef(s) => {
                let sid = self.intern_string(s);
                self.scratch.clear();
                encode_varint(builtin_attr::FLAT_SYMBOL_REF, &mut self.scratch);
                encode_varint(sid, &mut self.scratch);
                self.intern_attr_from_scratch(true)
            }
            Attribute::Type(ty) => {
                let tid = self.intern_type(ty);
                self.scratch.clear();
                encode_varint(builtin_attr::TYPE, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                self.intern_attr_from_scratch(true)
            }
            Attribute::Array(items) => {
                let ids: SmallVec<[u64; 8]> = items.iter().map(|a| self.intern_attr(a)).collect();
                self.scratch.clear();
                encode_varint(builtin_attr::ARRAY, &mut self.scratch);
                encode_varint(ids.len() as u64, &mut self.scratch);
                for id in ids {
                    encode_varint(id, &mut self.scratch);
                }
                self.intern_attr_from_scratch(true)
            }
            Attribute::DenseIntArray(vals) => {
                let tid = self.intern_dtype(&DType::I64);
                self.scratch.clear();
                encode_varint(builtin_attr::DENSE_ARRAY, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                encode_varint(vals.len() as u64, &mut self.scratch);
                encode_varint((vals.len() * 8) as u64, &mut self.scratch);
                for &v in vals {
                    self.scratch.extend_from_slice(&v.to_le_bytes());
                }
                self.intern_attr_from_scratch(true)
            }
            Attribute::DenseF64Array(vals) => {
                let tid = self.intern_dtype(&DType::F64);
                self.scratch.clear();
                encode_varint(builtin_attr::DENSE_ARRAY, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                encode_varint(vals.len() as u64, &mut self.scratch);
                encode_varint((vals.len() * 8) as u64, &mut self.scratch);
                for &v in vals {
                    self.scratch.extend_from_slice(&v.to_le_bytes());
                }
                self.intern_attr_from_scratch(true)
            }
            Attribute::DenseElements { ty, raw_literal } => {
                if let Some(blob) = encode_dense_elements_blob(ty, raw_literal) {
                    let tid = self.intern_tensor_type(ty);
                    self.scratch.clear();
                    encode_varint(builtin_attr::DENSE_INT_OR_FP_ELEMENTS, &mut self.scratch);
                    encode_varint(tid, &mut self.scratch);
                    encode_varint(blob.len() as u64, &mut self.scratch);
                    self.scratch.extend_from_slice(&blob);
                    self.intern_attr_from_scratch(true)
                } else {
                    self.scratch.clear();
                    let _ = write!(&mut self.scratch, "{attr}");
                    self.scratch.push(0);
                    self.intern_attr_from_scratch(false)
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
                        payload_len: 0,
                        entry: None,
                    });
                    h
                };
                let tid = self.intern_tensor_type(ty);
                self.scratch.clear();
                encode_varint(builtin_attr::DENSE_RESOURCE_ELEMENTS, &mut self.scratch);
                encode_varint(tid, &mut self.scratch);
                encode_varint(handle, &mut self.scratch);
                self.intern_attr_from_scratch(true)
            }
            Attribute::Dictionary(map) => self.intern_attr_dict(map),
            Attribute::Opaque(raw) => self.intern_opaque_attr(raw),
        }
    }

    fn intern_attr_dict(&mut self, map: &IndexMap<String, Attribute>) -> u64 {
        let mut pairs: SmallVec<[(u64, u64); 8]> = SmallVec::with_capacity(map.len());
        for (k, v) in map {
            let kid = self.intern_string(k);
            let vid = self.intern_attr(v);
            pairs.push((kid, vid));
        }
        self.scratch.clear();
        encode_varint(builtin_attr::DICTIONARY, &mut self.scratch);
        encode_varint(pairs.len() as u64, &mut self.scratch);
        for (kid, vid) in pairs {
            encode_varint(kid, &mut self.scratch);
            encode_varint(vid, &mut self.scratch);
        }
        self.intern_attr_from_scratch(true)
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
        let mut val_map = ScopedValueMap::new();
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
        val_map: &mut ScopedValueMap,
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
        val_map: &mut ScopedValueMap,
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
                val_map.define(arg_id);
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
        val_map: &mut ScopedValueMap,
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
                let vid = val_map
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
            val_map.define(res_id);
        }

        if !op.regions.is_empty() {
            let is_isolated = op.is_isolated_from_above();
            let raw = ((op.regions.len() as u64) << 1) | u64::from(is_isolated);
            encode_varint(raw, out);
            if is_isolated {
                let mut inner_buf = Vec::new();
                let mut inner_vals = ScopedValueMap::new();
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
                    let mark = val_map.push_scope();
                    let res = self.encode_region(reg_id, out, val_map);
                    val_map.pop_scope(mark);
                    res?;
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
        let op_count = self.op_names.len();
        let mut i = 0;
        while i < op_count {
            let Some(&(did, _)) = self.op_names.get_index(i) else {
                break;
            };
            let mut j = i + 1;
            while let Some(&(next_did, _)) = self.op_names.get_index(j) {
                if next_did != did {
                    break;
                }
                j += 1;
            }
            encode_varint(did, &mut out);
            encode_varint((j - i) as u64, &mut out);
            for k in i..j {
                if let Some(&(_, str_id)) = self.op_names.get_index(k) {
                    if self.options.version >= 6 {
                        // `isRegistered = 0` so downstream readers use standard DictionaryAttr.
                        encode_varint(str_id << 1, &mut out);
                    } else {
                        encode_varint(str_id, &mut out);
                    }
                }
            }
            i = j;
        }
        out
    }

    fn encode_resource_offset_section(&self) -> Vec<u8> {
        if self.resource_records.is_empty() {
            return Vec::new();
        }
        let mut off_sec = Vec::with_capacity(8 + self.resource_records.len().saturating_mul(6));
        // 0 external resource groups.
        encode_varint(0, &mut off_sec);
        // 1 dialect resource group for `builtin` (dialect 0).
        encode_varint(0, &mut off_sec);
        encode_varint(self.resource_records.len() as u64, &mut off_sec);
        for rec in &self.resource_records {
            encode_varint(rec.key_str_id, &mut off_sec);
            encode_varint(rec.payload_len as u64, &mut off_sec);
            off_sec.push(rec.kind as u8);
        }
        off_sec
    }

    fn write_resource_data_section(&self, out: &mut Vec<u8>) -> Result<(), BytecodeError> {
        out.push(SectionId::Resource as u8);
        encode_varint(self.resource_data_len as u64, out);
        let section_start = out.len();
        for rec in &self.resource_records {
            let Some(entry) = rec.entry else {
                continue;
            };
            let rec_start = out.len();
            // Alignment = 1 (power of two, requires no position-dependent padding).
            encode_varint(1, out);
            write_tensor_entry_bytes(entry, out)?;
            if out.len() - rec_start != rec.payload_len {
                return Err(BytecodeError::EncodeError {
                    message: "serialized resource payload length mismatch".to_string(),
                });
            }
        }
        if out.len() - section_start != self.resource_data_len {
            return Err(BytecodeError::EncodeError {
                message: "serialized resource section length mismatch".to_string(),
            });
        }
        Ok(())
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

fn collect_tensor_refs_in_block<'a>(
    module: &'a Module,
    block_id: BlockId,
    out: &mut IndexSet<&'a str>,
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

fn collect_tensor_refs_in_attr<'a>(attr: &'a Attribute, out: &mut IndexSet<&'a str>) {
    match attr {
        Attribute::TensorRef { key, .. } => {
            out.insert(key.as_str());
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

fn serialized_resource_byte_len(entry: &TensorEntry) -> Option<usize> {
    match &entry.backing {
        TensorBacking::InMemory(bytes) => Some(bytes.len()),
        TensorBacking::F32Data(vals) => {
            let elem_bytes = match entry.ty.dtype {
                DType::F16 | DType::BF16 => 2usize,
                DType::F64 => 8usize,
                _ => 4usize,
            };
            vals.len().checked_mul(elem_bytes)
        }
        TensorBacking::SplatF32(_) => {
            let count = usize::try_from(entry.ty.num_elements()?).ok()?;
            if count > MAX_INLINE_DENSE_ELEMENTS {
                return None;
            }
            count.checked_mul(entry.ty.dtype.storage_byte_width())
        }
        TensorBacking::QuantizedI8 { data, .. } => Some(data.len()),
        TensorBacking::ExternalFile { .. }
        | TensorBacking::Symbolic
        | TensorBacking::QuantizedBlocks { .. } => None,
    }
}

fn write_tensor_entry_bytes(entry: &TensorEntry, out: &mut Vec<u8>) -> Result<(), BytecodeError> {
    match &entry.backing {
        TensorBacking::InMemory(bytes) => {
            out.extend_from_slice(bytes);
            Ok(())
        }
        TensorBacking::F32Data(vals) => {
            match entry.ty.dtype {
                DType::F16 => {
                    for &v in vals {
                        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                    }
                }
                DType::BF16 => {
                    for &v in vals {
                        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                    }
                }
                DType::F64 => {
                    for &v in vals {
                        out.extend_from_slice(&f64::from(v).to_le_bytes());
                    }
                }
                _ => {
                    for &v in vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Ok(())
        }
        TensorBacking::SplatF32(val) => {
            let Some(num_elems) = entry.ty.num_elements() else {
                return Err(BytecodeError::EncodeError {
                    message: "cannot serialize dynamic-shape SplatF32 tensor resource".to_string(),
                });
            };
            let Ok(count) = usize::try_from(num_elems) else {
                return Err(BytecodeError::EncodeError {
                    message: "SplatF32 tensor element count overflows usize".to_string(),
                });
            };
            if count > MAX_INLINE_DENSE_ELEMENTS {
                return Err(BytecodeError::EncodeError {
                    message: "SplatF32 tensor exceeds MAX_INLINE_DENSE_ELEMENTS".to_string(),
                });
            }
            if count > 0 {
                let start = out.len();
                push_f64_as_dtype_bytes(&entry.ty.dtype, f64::from(*val), out);
                let elem_len = out.len() - start;
                let mut written = 1usize;
                while written < count {
                    let copy_elems = written.min(count - written);
                    out.extend_from_within(start..start + copy_elems * elem_len);
                    written += copy_elems;
                }
            }
            Ok(())
        }
        TensorBacking::QuantizedI8 { data, .. } => {
            out.extend(data.iter().map(|&v| v as u8));
            Ok(())
        }
        TensorBacking::ExternalFile { .. }
        | TensorBacking::Symbolic
        | TensorBacking::QuantizedBlocks { .. } => Err(BytecodeError::EncodeError {
            message: "attempted to stream non-inline tensor backing as bytecode blob".to_string(),
        }),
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
    let elem_bytes = ty.dtype.storage_byte_width();
    // Scalar splat (dispatched by exact DType)
    if !trimmed.starts_with('[') {
        return match &ty.dtype {
            DType::I1 => match trimmed {
                "true" | "1" => Some(vec![1u8]),
                "false" | "0" => Some(vec![0u8]),
                _ => None,
            },
            DType::U64 => {
                let v = trimmed.parse::<u64>().ok()?;
                let mut out = Vec::with_capacity(elem_bytes);
                push_u64_as_dtype_bytes(&ty.dtype, v, &mut out);
                Some(out)
            }
            dtype if dtype.is_float() => {
                let v = trimmed.parse::<f64>().ok()?;
                let mut out = Vec::with_capacity(elem_bytes);
                push_f64_as_dtype_bytes(&ty.dtype, v, &mut out);
                Some(out)
            }
            _ => {
                let v = trimmed.parse::<i64>().ok()?;
                let mut out = Vec::with_capacity(elem_bytes);
                push_i64_as_dtype_bytes(&ty.dtype, v, &mut out);
                Some(out)
            }
        };
    }
    // Bracketed array (dispatched by exact DType)
    match &ty.dtype {
        DType::F64 => {
            let expected_len = usize::try_from(ty.num_elements()?).ok()?;
            if expected_len > MAX_INLINE_DENSE_ELEMENTS {
                return None;
            }
            let max_tokens = trimmed.len() / 2 + 1;
            let cap = expected_len.min(max_tokens).checked_mul(elem_bytes)?;
            let mut out = Vec::with_capacity(cap);
            let mut count = 0usize;
            for tok in trimmed.split(',') {
                let t = trim_dense_element(tok);
                if t.is_empty() {
                    continue;
                }
                if count >= MAX_INLINE_DENSE_ELEMENTS {
                    return None;
                }
                let v = t.parse::<f64>().ok()?;
                push_f64_as_dtype_bytes(&ty.dtype, v, &mut out);
                count += 1;
            }
            if count != expected_len && !(count == 1 && expected_len > 0) {
                return None;
            }
            Some(out)
        }
        dtype if dtype.is_float() => {
            let expected_len = usize::try_from(ty.num_elements()?).ok()?;
            let vals = parse_dense_f32_literal(trimmed, expected_len)?;
            let cap = vals.len().checked_mul(elem_bytes)?;
            let mut out = Vec::with_capacity(cap);
            for v in vals {
                push_f64_as_dtype_bytes(&ty.dtype, f64::from(v), &mut out);
            }
            Some(out)
        }
        DType::U64 => {
            let expected_len = usize::try_from(ty.num_elements()?).ok()?;
            if expected_len > MAX_INLINE_DENSE_ELEMENTS {
                return None;
            }
            let max_tokens = trimmed.len() / 2 + 1;
            let cap = expected_len.min(max_tokens).checked_mul(elem_bytes)?;
            let mut out = Vec::with_capacity(cap);
            let mut count = 0usize;
            for tok in trimmed.split(',') {
                let t = trim_dense_element(tok);
                if t.is_empty() {
                    continue;
                }
                if count >= MAX_INLINE_DENSE_ELEMENTS {
                    return None;
                }
                let v = t.parse::<u64>().ok()?;
                push_u64_as_dtype_bytes(&ty.dtype, v, &mut out);
                count += 1;
            }
            if count != expected_len && !(count == 1 && expected_len > 0) {
                return None;
            }
            Some(out)
        }
        DType::I1 => {
            let max_tokens = trimmed.len() / 2 + 1;
            let cap = ty
                .num_elements()
                .and_then(|n| usize::try_from(n).ok())
                .map(|n| n.min(max_tokens))
                .unwrap_or(0);
            let mut bits = Vec::with_capacity(cap);
            for tok in trimmed.split(',') {
                let t = trim_dense_element(tok);
                if t.is_empty() {
                    continue;
                }
                if bits.len() >= MAX_INLINE_DENSE_ELEMENTS {
                    return None;
                }
                let b = match t {
                    "true" | "1" => 1u8,
                    "false" | "0" => 0u8,
                    _ => return None,
                };
                bits.push(b);
            }
            let mut packed = vec![0u8; bits.len().div_ceil(8)];
            for (i, &bit) in bits.iter().enumerate() {
                if bit != 0 {
                    packed[i / 8] |= 1 << (i % 8);
                }
            }
            Some(packed)
        }
        _ => {
            let max_tokens = trimmed.len() / 2 + 1;
            let cap = ty
                .num_elements()
                .and_then(|n| usize::try_from(n).ok())
                .map(|n| n.min(max_tokens))
                .and_then(|n| n.checked_mul(elem_bytes))
                .unwrap_or(0);
            let mut out = Vec::with_capacity(cap);
            let mut count = 0usize;
            for tok in trimmed.split(',') {
                let t = trim_dense_element(tok);
                if t.is_empty() {
                    continue;
                }
                if count >= MAX_INLINE_DENSE_ELEMENTS {
                    return None;
                }
                let v = t.parse::<i64>().ok()?;
                push_i64_as_dtype_bytes(&ty.dtype, v, &mut out);
                count += 1;
            }
            Some(out)
        }
    }
}

fn push_f64_as_dtype_bytes(dtype: &DType, val: f64, out: &mut Vec<u8>) {
    match dtype {
        DType::F8E4M3FN => out.push(f32_to_f8e4m3fn_bits(val as f32)),
        DType::F8E5M2 => out.push(f32_to_f8e5m2_bits(val as f32)),
        DType::F16 => out.extend_from_slice(&f32_to_f16_bits(val as f32).to_le_bytes()),
        DType::BF16 => out.extend_from_slice(&f32_to_bf16_bits(val as f32).to_le_bytes()),
        DType::F32 => out.extend_from_slice(&(val as f32).to_le_bytes()),
        DType::F64 => out.extend_from_slice(&val.to_le_bytes()),
        DType::I1 => out.push(u8::from(val != 0.0)),
        DType::I4 | DType::I8 | DType::QuantUniform { .. } => out.push((val as i8) as u8),
        DType::U4 | DType::U8 => out.push(val as u8),
        DType::I16 => out.extend_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => out.extend_from_slice(&(val as u16).to_le_bytes()),
        DType::I32 => out.extend_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => out.extend_from_slice(&(val as u32).to_le_bytes()),
        DType::I64 | DType::Index => out.extend_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => out.extend_from_slice(&(val as u64).to_le_bytes()),
    }
}

fn push_i64_as_dtype_bytes(dtype: &DType, val: i64, out: &mut Vec<u8>) {
    match dtype {
        DType::I1 => out.push(u8::from(val != 0)),
        DType::I4 | DType::I8 | DType::QuantUniform { .. } => out.push((val as i8) as u8),
        DType::U4 | DType::U8 => out.push(val as u8),
        DType::I16 => out.extend_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => out.extend_from_slice(&(val as u16).to_le_bytes()),
        DType::I32 => out.extend_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => out.extend_from_slice(&(val as u32).to_le_bytes()),
        DType::I64 | DType::Index => out.extend_from_slice(&val.to_le_bytes()),
        DType::U64 => out.extend_from_slice(&(val as u64).to_le_bytes()),
        DType::F8E4M3FN => out.push(f32_to_f8e4m3fn_bits(val as f32)),
        DType::F8E5M2 => out.push(f32_to_f8e5m2_bits(val as f32)),
        DType::F16 => out.extend_from_slice(&f32_to_f16_bits(val as f32).to_le_bytes()),
        DType::BF16 => out.extend_from_slice(&f32_to_bf16_bits(val as f32).to_le_bytes()),
        DType::F32 => out.extend_from_slice(&(val as f32).to_le_bytes()),
        DType::F64 => out.extend_from_slice(&(val as f64).to_le_bytes()),
    }
}

fn push_u64_as_dtype_bytes(dtype: &DType, val: u64, out: &mut Vec<u8>) {
    match dtype {
        DType::U64 => out.extend_from_slice(&val.to_le_bytes()),
        _ => push_i64_as_dtype_bytes(dtype, val as i64, out),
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
            crate::OpDesc {
                result_types: vec![(Some("w".to_string()), Type::Tensor(ty.clone()))],
                attributes: c_attrs,
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "constant"))
            },
        );
        let c_val = module.ops[c_op].results[0];
        module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![c_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "return"))
            },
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
            crate::OpDesc {
                attributes: fn_attrs,
                regions: vec![fn_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "func"))
            },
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
            crate::OpDesc {
                result_types: vec![(Some("c".to_string()), Type::Tensor(ty.clone()))],
                attributes: c_attrs,
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("arith", "constant"))
            },
        );
        let c_val = module.ops[c_op].results[0];
        module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![c_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "return"))
            },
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
            crate::OpDesc {
                attributes: fn_attrs,
                regions: vec![fn_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "func"))
            },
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

    #[test]
    fn test_dense_elements_in_place_encoding_and_roundtrip() {
        let f32_ty = TensorType::static_shape(&[3], DType::F32);
        let f32_blob =
            encode_dense_elements_blob(&f32_ty, "[1.0, -2.5, 3.25]").expect("encode f32 array");
        let mut expected_f32 = Vec::new();
        for v in [1.0f32, -2.5f32, 3.25f32] {
            expected_f32.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(f32_blob, expected_f32);

        let i32_ty = TensorType::static_shape(&[4], DType::I32);
        let i32_blob =
            encode_dense_elements_blob(&i32_ty, "[10, -20, 30, 40]").expect("encode i32 array");
        let mut expected_i32 = Vec::new();
        for v in [10i32, -20, 30, 40] {
            expected_i32.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(i32_blob, expected_i32);

        let i1_ty = TensorType::static_shape(&[4], DType::I1);
        let i1_blob = encode_dense_elements_blob(&i1_ty, "[true, false, true, true]")
            .expect("encode i1 array");
        assert_eq!(i1_blob, vec![0b1101]);

        let mlir = concat!(
            "module @dense_test {\n",
            "  func.func @main() -> tensor<2x2xf32> {\n",
            "    %a = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>\n",
            "    %b = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>\n",
            "    %c = stablehlo.add %a, %b : tensor<2x2xf32>\n",
            "    return %c : tensor<2x2xf32>\n",
            "  }\n",
            "}\n"
        );
        let module = parse_mlir(mlir).expect("parse dense mlir");
        let bc = write_mlir_bytecode(&module).expect("encode dense mlir");
        let decoded = parse_mlir_bytecode(&bc).expect("decode dense mlir");
        assert!(decoded.verify().is_ok());
    }

    #[test]
    fn test_encode_dense_elements_caps_integer_prealloc_to_literal_len() {
        let huge_ty = TensorType::static_shape(&[1_000_000_000], DType::I64);
        let blob = encode_dense_elements_blob(&huge_ty, "[1, 2]").expect("encode small literal");
        let mut expected = Vec::new();
        expected.extend_from_slice(&1i64.to_le_bytes());
        expected.extend_from_slice(&2i64.to_le_bytes());
        assert_eq!(blob, expected);
        assert!(blob.capacity() <= 64);

        let u4_ty = TensorType::static_shape(&[2], DType::U4);
        assert_eq!(
            encode_dense_elements_blob(&u4_ty, "[3, 15]"),
            Some(vec![3, 15])
        );
        assert_eq!(encode_dense_elements_blob(&u4_ty, "7"), Some(vec![7]));
    }

    #[test]
    fn test_capped_16mb_resource_reports_exact_omitted_len() {
        let mut module = Module::new(Some("capped_big".to_string()));
        let ty = TensorType::static_shape(&[2048, 2048], DType::F32);
        let vals = vec![0.5f32; 2048 * 2048];
        module
            .tensor_store
            .try_insert(TensorEntry::from_f32("w_16mb", ty.clone(), vals))
            .expect("insert 16MB weight");

        let fn_blk = module.create_block(None);
        let mut c_attrs = IndexMap::new();
        c_attrs.insert(
            "value".to_string(),
            Attribute::TensorRef {
                key: "w_16mb".to_string(),
                ty: ty.clone(),
            },
        );
        let c_op = module.add_operation(
            fn_blk,
            crate::OpDesc {
                result_types: vec![(Some("w".to_string()), Type::Tensor(ty.clone()))],
                attributes: c_attrs,
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "constant"))
            },
        );
        let c_val = module.ops[c_op].results[0];
        module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![c_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "return"))
            },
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
            crate::OpDesc {
                attributes: fn_attrs,
                regions: vec![fn_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "func"))
            },
        );

        let (bc, report) = write_mlir_bytecode_with_report(
            &module,
            BytecodeWriteOptions {
                max_inline_resource_bytes: 1024,
                ..BytecodeWriteOptions::default()
            },
        )
        .expect("encode capped 16MB");
        assert_eq!(report.emitted_count, 0);
        assert_eq!(report.emitted_bytes, 0);
        assert_eq!(report.omitted.len(), 1);
        assert_eq!(report.omitted[0].key, "w_16mb");
        assert_eq!(report.omitted[0].byte_len, 16 * 1024 * 1024);
        assert_eq!(
            report.omitted[0].reason,
            OmittedResourceReason::ExceedsByteCap
        );

        let decoded = parse_mlir_bytecode(&bc).expect("decode capped 16MB");
        assert!(decoded.tensor_store.get("w_16mb").is_none());
    }

    #[test]
    fn test_scoped_value_map_rollback_and_nested_non_isolated_regions() {
        // Direct rollback verification for inserted and shadowed keys.
        let mut module = Module::new(Some("nested_regions".to_string()));
        let ty = Type::Tensor(TensorType::static_shape(&[4], DType::F32));
        let cond_ty = Type::Tensor(TensorType::static_shape(&[], DType::I1));

        let fn_blk = module.create_block(None);
        let pred_arg = module.add_block_argument(fn_blk, Some("pred".to_string()), cond_ty);
        let x_arg = module.add_block_argument(fn_blk, Some("x".to_string()), ty.clone());

        // Inner nested non-isolated region inside the `then` branch.
        let inner_blk = module.create_block(None);
        let inner_add = module.add_operation(
            inner_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![x_arg, x_arg],
                result_types: vec![(Some("inner_sum".to_string()), ty.clone())],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "add"))
            },
        );
        let inner_val = module.ops[inner_add].results[0];
        module.add_operation(
            inner_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![inner_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "return"))
            },
        );
        let inner_reg = module.create_region(vec![inner_blk]);

        let then_blk = module.create_block(None);
        let nested_if = module.add_operation(
            then_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![pred_arg],
                result_types: vec![(Some("nested_res".to_string()), ty.clone())],
                regions: vec![inner_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "if"))
            },
        );
        let nested_res = module.ops[nested_if].results[0];
        module.add_operation(
            then_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![nested_res],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "return"))
            },
        );
        let then_reg = module.create_region(vec![then_blk]);

        let else_blk = module.create_block(None);
        let else_mul = module.add_operation(
            else_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![x_arg, x_arg],
                result_types: vec![(Some("else_prod".to_string()), ty.clone())],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "multiply"))
            },
        );
        let else_val = module.ops[else_mul].results[0];
        module.add_operation(
            else_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![else_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "return"))
            },
        );
        let else_reg = module.create_region(vec![else_blk]);

        let outer_if = module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![pred_arg],
                result_types: vec![(Some("if_res".to_string()), ty.clone())],
                regions: vec![then_reg, else_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "if"))
            },
        );
        let if_res = module.ops[outer_if].results[0];
        let final_add = module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![if_res, x_arg],
                result_types: vec![(Some("out".to_string()), ty.clone())],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("stablehlo", "add"))
            },
        );
        let out_val = module.ops[final_add].results[0];
        module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![out_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "return"))
            },
        );

        let fn_reg = module.create_region(vec![fn_blk]);
        let mut fn_attrs = IndexMap::new();
        fn_attrs.insert(
            "sym_name".to_string(),
            Attribute::String("nested_if".to_string()),
        );
        fn_attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: vec![
                    Type::Tensor(TensorType::static_shape(&[], DType::I1)),
                    ty.clone(),
                ],
                results: vec![ty],
            }),
        );
        let root_blk = module.body_block();
        module.add_operation(
            root_blk,
            crate::OpDesc {
                attributes: fn_attrs,
                regions: vec![fn_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "func"))
            },
        );

        // Verify ScopedValueMap rollback on inserted + shadowed keys directly.
        let mut svm = ScopedValueMap::new();
        assert_eq!(svm.define(pred_arg), 0);
        assert_eq!(svm.define(x_arg), 1);
        let m1 = svm.push_scope();
        assert_eq!(svm.define(inner_val), 2);
        // Shadow existing key `x_arg`.
        assert_eq!(svm.define(x_arg), 3);
        assert_eq!(svm.get(&x_arg), Some(3));
        let m2 = svm.push_scope();
        assert_eq!(svm.define(else_val), 3);
        svm.pop_scope(m2);
        assert_eq!(svm.get(&else_val), None);
        assert_eq!(svm.get(&x_arg), Some(3));
        svm.pop_scope(m1);
        assert_eq!(svm.get(&inner_val), None);
        assert_eq!(svm.get(&x_arg), Some(1));
        assert_eq!(svm.get(&pred_arg), Some(0));

        // Round-trip nested non-isolated regions across all bytecode versions.
        for ver in MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION {
            let bc = write_mlir_bytecode_with_options(
                &module,
                BytecodeWriteOptions {
                    version: ver,
                    ..BytecodeWriteOptions::default()
                },
            )
            .expect("encode nested non-isolated regions");
            let decoded = parse_mlir_bytecode(&bc).expect("decode nested non-isolated regions");
            assert!(decoded.verify().is_ok());
        }
    }

    #[test]
    fn test_dense_f64_full_precision_and_range_roundtrip() {
        let vals = [
            1.0000000000000002_f64,
            -1.2345678901234567_f64,
            1e200_f64,
            -1e-200_f64,
        ];
        let ty = TensorType::static_shape(&[2, 2], DType::F64);
        let raw = "[[1.0000000000000002, -1.2345678901234567], [1e200, -1e-200]]";
        let blob = encode_dense_elements_blob(&ty, raw).expect("encode f64 dense blob");
        assert_eq!(blob.len(), 32);
        for (chunk, &expected) in blob.as_chunks::<8>().0.iter().zip(vals.iter()) {
            assert_eq!(f64::from_le_bytes(*chunk).to_bits(), expected.to_bits());
        }

        let mlir = format!(
            "module @f64_test {{\n\
             \x20 func.func @main() -> tensor<2x2xf64> {{\n\
             \x20   %c = stablehlo.constant dense<{raw}> : tensor<2x2xf64>\n\
             \x20   return %c : tensor<2x2xf64>\n\
             \x20 }}\n\
             }}\n"
        );
        let parsed = parse_mlir(&mlir).expect("parse f64 mlir");
        let bc = write_mlir_bytecode(&parsed).expect("write f64 bytecode");
        let decoded = parse_mlir_bytecode(&bc).expect("read f64 bytecode");
        let printed = print_mlir(&decoded);
        let reparsed = parse_mlir(&printed).expect("reparse printed f64 mlir");
        let const_lit = reparsed
            .ops
            .values()
            .find_map(|op| match op.attributes.get("value") {
                Some(Attribute::DenseElements { raw_literal, .. }) => Some(raw_literal.as_ref()),
                _ => None,
            })
            .expect("expected DenseElements attribute");
        let decoded_vals: Vec<f64> = const_lit
            .split(',')
            .map(trim_dense_element)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f64>().expect("valid f64 literal"))
            .collect();
        assert_eq!(decoded_vals.len(), vals.len());
        for (actual, expected) in decoded_vals.iter().zip(vals.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn test_dense_ui64_large_values_binary_roundtrip() {
        let splat_val = u64::MAX;
        let splat_ty = TensorType::static_shape(&[2], DType::U64);
        let splat_blob = encode_dense_elements_blob(&splat_ty, &splat_val.to_string())
            .expect("encode ui64 splat");
        assert_eq!(splat_blob, splat_val.to_le_bytes());

        let arr_vals = [i64::MAX as u64 + 1, u64::MAX - 1, u64::MAX, 0u64];
        let arr_ty = TensorType::static_shape(&[2, 2], DType::U64);
        let arr_raw = format!(
            "[[{}, {}], [{}, {}]]",
            arr_vals[0], arr_vals[1], arr_vals[2], arr_vals[3]
        );
        let arr_blob =
            encode_dense_elements_blob(&arr_ty, &arr_raw).expect("encode ui64 bracketed array");
        assert_eq!(arr_blob.len(), 32);
        for (chunk, &expected) in arr_blob.as_chunks::<8>().0.iter().zip(arr_vals.iter()) {
            assert_eq!(u64::from_le_bytes(*chunk), expected);
        }

        let mlir = format!(
            "module @ui64_test {{\n\
             \x20 func.func @main() -> (tensor<2xui64>, tensor<2x2xui64>) {{\n\
             \x20   %s = stablehlo.constant dense<{splat_val}> : tensor<2xui64>\n\
             \x20   %a = stablehlo.constant dense<{arr_raw}> : tensor<2x2xui64>\n\
             \x20   return %s, %a : tensor<2xui64>, tensor<2x2xui64>\n\
             \x20 }}\n\
             }}\n"
        );
        let parsed = parse_mlir(&mlir).expect("parse ui64 mlir");
        let bc = write_mlir_bytecode(&parsed).expect("write ui64 bytecode");
        // Verify binary encoding (no ASCII "dense<" fallback emitted in the bytecode stream).
        assert!(
            !bc.windows(6).any(|w| w == b"dense<"),
            "ui64 dense constants must encode as binary DENSE_INT_OR_FP_ELEMENTS"
        );
        let decoded = parse_mlir_bytecode(&bc).expect("read ui64 bytecode");
        let mut literals = Vec::new();
        for op in decoded.ops.values() {
            if let Some(Attribute::DenseElements { raw_literal, .. }) = op.attributes.get("value") {
                literals.push(raw_literal.to_string());
            }
        }
        assert!(literals.contains(&splat_val.to_string()));
        assert!(literals.contains(&arr_raw));
    }

    #[test]
    fn test_dense_fp8_splat_and_array_roundtrip() {
        let e4m3_vals = [
            -1.5_f32,
            -0.0_f32,
            0.0_f32,
            2.0_f32.powi(-9),
            0.25_f32,
            448.0_f32,
        ];
        let e4m3_ty = TensorType::static_shape(&[2, 3], DType::F8E4M3FN);
        let e4m3_raw = "[[-1.5, -0.0, 0.0], [0.001953125, 0.25, 448.0]]";
        let e4m3_blob =
            encode_dense_elements_blob(&e4m3_ty, e4m3_raw).expect("encode f8E4M3FN array");
        let expected_e4m3: Vec<u8> = e4m3_vals.iter().map(|&v| f32_to_f8e4m3fn_bits(v)).collect();
        assert_eq!(e4m3_blob, expected_e4m3);

        let e4m3_splat_blob =
            encode_dense_elements_blob(&e4m3_ty, "-1.5").expect("encode f8E4M3FN splat");
        assert_eq!(e4m3_splat_blob, vec![0xbc]);

        let e5m2_vals = [
            -1.5_f32,
            -0.0_f32,
            0.0_f32,
            2.0_f32.powi(-16),
            0.25_f32,
            57344.0_f32,
        ];
        let e5m2_ty = TensorType::static_shape(&[2, 3], DType::F8E5M2);
        let e5m2_raw = "[[-1.5, -0.0, 0.0], [0.0000152587890625, 0.25, 57344.0]]";
        let e5m2_blob =
            encode_dense_elements_blob(&e5m2_ty, e5m2_raw).expect("encode f8E5M2 array");
        let expected_e5m2: Vec<u8> = e5m2_vals.iter().map(|&v| f32_to_f8e5m2_bits(v)).collect();
        assert_eq!(e5m2_blob, expected_e5m2);

        let e5m2_splat_blob =
            encode_dense_elements_blob(&e5m2_ty, "-1.5").expect("encode f8E5M2 splat");
        assert_eq!(e5m2_splat_blob, vec![0xbe]);

        let mlir = format!(
            "module @fp8_test {{\n\
             \x20 func.func @main() -> (\
               tensor<2x3xf8E4M3FN>, tensor<2x3xf8E4M3FN>, \
               tensor<2x3xf8E5M2>, tensor<2x3xf8E5M2>) {{\n\
             \x20   %a = stablehlo.constant dense<-1.5> : tensor<2x3xf8E4M3FN>\n\
             \x20   %b = stablehlo.constant dense<{e4m3_raw}> : tensor<2x3xf8E4M3FN>\n\
             \x20   %c = stablehlo.constant dense<-1.5> : tensor<2x3xf8E5M2>\n\
             \x20   %d = stablehlo.constant dense<{e5m2_raw}> : tensor<2x3xf8E5M2>\n\
             \x20   return %a, %b, %c, %d : \
               tensor<2x3xf8E4M3FN>, tensor<2x3xf8E4M3FN>, \
               tensor<2x3xf8E5M2>, tensor<2x3xf8E5M2>\n\
             \x20 }}\n\
             }}\n"
        );
        let parsed = parse_mlir(&mlir).expect("parse fp8 mlir");
        let bc = write_mlir_bytecode(&parsed).expect("write fp8 bytecode");
        let decoded = parse_mlir_bytecode(&bc).expect("read fp8 bytecode");
        let printed = print_mlir(&decoded);
        let _reparsed = parse_mlir(&printed).expect("reparse printed fp8 mlir");

        let mut e4m3_lits = Vec::new();
        let mut e5m2_lits = Vec::new();
        for op in decoded.ops.values() {
            if let Some(Attribute::DenseElements { ty, raw_literal }) = op.attributes.get("value") {
                match ty.dtype {
                    DType::F8E4M3FN => e4m3_lits.push(raw_literal.to_string()),
                    DType::F8E5M2 => e5m2_lits.push(raw_literal.to_string()),
                    _ => {}
                }
            }
        }
        assert!(e4m3_lits.contains(&"-1.5".to_string()));
        assert!(e5m2_lits.contains(&"-1.5".to_string()));
        let e4m3_arr_lit = e4m3_lits
            .iter()
            .find(|s| s.starts_with('['))
            .expect("decoded f8E4M3FN array");
        let decoded_e4m3: Vec<u8> = e4m3_arr_lit
            .split(',')
            .map(trim_dense_element)
            .filter(|s| !s.is_empty())
            .map(|s| f32_to_f8e4m3fn_bits(s.parse::<f32>().expect("valid fp8 float")))
            .collect();
        assert_eq!(decoded_e4m3, expected_e4m3);

        let e5m2_arr_lit = e5m2_lits
            .iter()
            .find(|s| s.starts_with('['))
            .expect("decoded f8E5M2 array");
        let decoded_e5m2: Vec<u8> = e5m2_arr_lit
            .split(',')
            .map(trim_dense_element)
            .filter(|s| !s.is_empty())
            .map(|s| f32_to_f8e5m2_bits(s.parse::<f32>().expect("valid fp8 float")))
            .collect();
        assert_eq!(decoded_e5m2, expected_e5m2);
    }

    #[test]
    fn test_dense_f64_and_u64_enforce_max_inline_elements() {
        let over = (MAX_INLINE_DENSE_ELEMENTS + 1) as i64;
        let f64_ty = TensorType::static_shape(&[over], DType::F64);
        assert!(encode_dense_elements_blob(&f64_ty, "[1.0, 2.0]").is_none());

        let u64_ty = TensorType::static_shape(&[over], DType::U64);
        assert!(encode_dense_elements_blob(&u64_ty, "[1, 2]").is_none());
    }

    #[test]
    fn test_dense_f64_and_u64_reject_mismatched_element_counts() {
        let f64_ty = TensorType::static_shape(&[3], DType::F64);
        assert!(encode_dense_elements_blob(&f64_ty, "[1.0, 2.0]").is_none());
        assert!(encode_dense_elements_blob(&f64_ty, "[1.0, 2.0, 3.0, 4.0]").is_none());
        assert!(encode_dense_elements_blob(&f64_ty, "[1.0]").is_some());
        assert!(encode_dense_elements_blob(&f64_ty, "[1.0, 2.0, 3.0]").is_some());

        let u64_ty = TensorType::static_shape(&[3], DType::U64);
        assert!(encode_dense_elements_blob(&u64_ty, "[1, 2]").is_none());
        assert!(encode_dense_elements_blob(&u64_ty, "[1, 2, 3, 4]").is_none());
        assert!(encode_dense_elements_blob(&u64_ty, "[7]").is_some());
        assert!(encode_dense_elements_blob(&u64_ty, "[1, 2, 3]").is_some());

        let empty_f64 = TensorType::static_shape(&[0], DType::F64);
        assert!(encode_dense_elements_blob(&empty_f64, "[]").is_some());
        assert!(encode_dense_elements_blob(&empty_f64, "[1.0]").is_none());
    }

    #[test]
    fn test_stream_all_tensor_backing_variants_roundtrip() {
        let mut module = Module::new(Some("all_backings".to_string()));
        let f32_ty = TensorType::static_shape(&[4], DType::F32);
        let f16_ty = TensorType::static_shape(&[3], DType::F16);
        let bf16_ty = TensorType::static_shape(&[3], DType::BF16);
        let f64_ty = TensorType::static_shape(&[2], DType::F64);
        let splat_ty = TensorType::static_shape(&[9], DType::F32);
        let i8_ty = TensorType::static_shape(&[4], DType::I8);

        let in_mem_vals = [1.5f32, -2.0, 3.25, 0.0];
        let in_mem_bytes: Vec<u8> = in_mem_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        module
            .tensor_store
            .try_insert(TensorEntry {
                name: "w_inmem".to_string(),
                ty: f32_ty.clone(),
                backing: TensorBacking::InMemory(in_mem_bytes),
            })
            .expect("insert w_inmem");
        module
            .tensor_store
            .try_insert(TensorEntry::from_f32(
                "w_f32",
                f32_ty.clone(),
                vec![0.25, -0.5, 1.0, 2.0],
            ))
            .expect("insert w_f32");
        module
            .tensor_store
            .try_insert(TensorEntry::from_f32(
                "w_f16",
                f16_ty.clone(),
                vec![1.0, -2.0, 0.5],
            ))
            .expect("insert w_f16");
        module
            .tensor_store
            .try_insert(TensorEntry::from_f32(
                "w_bf16",
                bf16_ty.clone(),
                vec![1.0, -2.0, 0.5],
            ))
            .expect("insert w_bf16");
        module
            .tensor_store
            .try_insert(TensorEntry::from_f32(
                "w_f64",
                f64_ty.clone(),
                vec![3.5, -4.25],
            ))
            .expect("insert w_f64");
        module
            .tensor_store
            .try_insert(TensorEntry::from_splat_f32(
                "w_splat",
                splat_ty.clone(),
                -0.75,
            ))
            .expect("insert w_splat");
        module
            .tensor_store
            .try_insert(TensorEntry {
                name: "w_q8".to_string(),
                ty: i8_ty.clone(),
                backing: TensorBacking::QuantizedI8 {
                    data: vec![-128, -1, 0, 127],
                    scale: 0.1,
                    zero_point: 0,
                },
            })
            .expect("insert w_q8");
        module
            .tensor_store
            .try_insert(TensorEntry {
                name: "w_ext".to_string(),
                ty: f32_ty.clone(),
                backing: TensorBacking::ExternalFile {
                    path: std::path::PathBuf::from("/tmp/nonexistent.bin"),
                    offset: 0,
                    length: 16,
                },
            })
            .expect("insert w_ext");
        module
            .tensor_store
            .try_insert(TensorEntry {
                name: "w_sym".to_string(),
                ty: f32_ty.clone(),
                backing: TensorBacking::Symbolic,
            })
            .expect("insert w_sym");
        module
            .tensor_store
            .try_insert(TensorEntry {
                name: "w_qblk".to_string(),
                ty: f32_ty.clone(),
                backing: TensorBacking::QuantizedBlocks {
                    ggml_type: crate::GgmlType::Q4_0,
                    storage: crate::GgmlBlockStorage::InMemory(vec![0u8; 18]),
                },
            })
            .expect("insert w_qblk");

        let fn_blk = module.create_block(None);
        let refs: Vec<(&str, TensorType)> = vec![
            ("w_inmem", f32_ty.clone()),
            ("w_f32", f32_ty.clone()),
            ("w_f16", f16_ty),
            ("w_bf16", bf16_ty),
            ("w_f64", f64_ty),
            ("w_splat", splat_ty),
            ("w_q8", i8_ty),
            ("w_ext", f32_ty.clone()),
            ("w_sym", f32_ty.clone()),
            ("w_qblk", f32_ty.clone()),
        ];
        let mut last_val = None;
        for (key, ty) in &refs {
            let mut attrs = IndexMap::new();
            attrs.insert(
                "value".to_string(),
                Attribute::TensorRef {
                    key: (*key).to_string(),
                    ty: ty.clone(),
                },
            );
            let op = module.add_operation(
                fn_blk,
                crate::OpDesc {
                    result_types: vec![(Some((*key).to_string()), Type::Tensor(ty.clone()))],
                    attributes: attrs,
                    custom_syntax: false,
                    ..crate::OpDesc::new(crate::OpName::new("stablehlo", "constant"))
                },
            );
            last_val = Some(module.ops[op].results[0]);
        }
        let ret_val = last_val.expect("at least one constant");
        module.add_operation(
            fn_blk,
            crate::OpDesc {
                operands: smallvec::smallvec![ret_val],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "return"))
            },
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
                results: vec![Type::Tensor(f32_ty)],
            }),
        );
        let root_blk = module.body_block();
        module.add_operation(
            root_blk,
            crate::OpDesc {
                attributes: fn_attrs,
                regions: vec![fn_reg],
                custom_syntax: false,
                ..crate::OpDesc::new(crate::OpName::new("func", "func"))
            },
        );

        let (bc, report) = write_mlir_bytecode_with_report(
            &module,
            BytecodeWriteOptions {
                emit_resources: ResourceEmitPolicy::Always,
                ..BytecodeWriteOptions::default()
            },
        )
        .expect("encode all backings");

        assert_eq!(report.emitted_count, 7);
        // 16 (inmem) + 16 (f32) + 6 (f16) + 6 (bf16) + 16 (f64) + 36 (splat) + 4 (q8) = 100
        assert_eq!(report.emitted_bytes, 100);
        assert_eq!(report.omitted.len(), 3);
        assert_eq!(
            report.omitted[0].reason,
            OmittedResourceReason::ExternalFile
        );
        assert_eq!(report.omitted[1].reason, OmittedResourceReason::Symbolic);
        assert_eq!(
            report.omitted[2].reason,
            OmittedResourceReason::QuantizedBlocks
        );

        let decoded = parse_mlir_bytecode(&bc).expect("decode all backings");
        assert_eq!(
            decoded
                .tensor_store
                .get("w_inmem")
                .expect("w_inmem")
                .to_f32_vec()
                .expect("w_inmem f32"),
            in_mem_vals
        );
        assert_eq!(
            decoded
                .tensor_store
                .get("w_f32")
                .expect("w_f32")
                .to_f32_vec()
                .expect("w_f32 f32"),
            vec![0.25, -0.5, 1.0, 2.0]
        );
        assert_eq!(
            decoded
                .tensor_store
                .get("w_f16")
                .expect("w_f16")
                .to_f32_vec()
                .expect("w_f16 f32"),
            vec![1.0, -2.0, 0.5]
        );
        assert_eq!(
            decoded
                .tensor_store
                .get("w_bf16")
                .expect("w_bf16")
                .to_f32_vec()
                .expect("w_bf16 f32"),
            vec![1.0, -2.0, 0.5]
        );
        assert_eq!(
            decoded
                .tensor_store
                .get("w_f64")
                .expect("w_f64")
                .to_f32_vec()
                .expect("w_f64 f32"),
            vec![3.5, -4.25]
        );
        assert_eq!(
            decoded
                .tensor_store
                .get("w_splat")
                .expect("w_splat")
                .to_f32_vec()
                .expect("w_splat f32"),
            vec![-0.75f32; 9]
        );
        match &decoded.tensor_store.get("w_q8").expect("w_q8").backing {
            TensorBacking::InMemory(bytes) => assert_eq!(bytes, &[128u8, 255, 0, 127]),
            other => panic!("unexpected w_q8 backing: {other:?}"),
        }
        assert!(decoded.tensor_store.get("w_ext").is_none());
        assert!(decoded.tensor_store.get("w_sym").is_none());
        assert!(decoded.tensor_store.get("w_qblk").is_none());
    }

    #[test]
    fn test_encoded_entry_ref_hash_and_intern_dedup() {
        use std::collections::hash_map::DefaultHasher;

        let owned = EncodedEntry {
            bytes: vec![1, 2, 3, 4],
            has_custom_encoding: true,
        };
        let borrowed = EncodedEntryRef {
            bytes: &[1, 2, 3, 4],
            has_custom_encoding: true,
        };
        assert!(borrowed.equivalent(&owned));
        let mut h1 = DefaultHasher::new();
        owned.hash(&mut h1);
        let mut h2 = DefaultHasher::new();
        borrowed.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());

        let module = Module::new(Some("dedup".to_string()));
        let mut writer = MlirBytecodeWriter::new(&module, BytecodeWriteOptions::default());
        let op1 = writer.intern_op_name("stablehlo", "add");
        let op2 = writer.intern_op_name("stablehlo", "add");
        assert_eq!(op1, op2);

        let ty = Type::Tensor(TensorType::static_shape(&[4, 8], DType::F32));
        let t1 = writer.intern_type(&ty);
        let t2 = writer.intern_type(&ty);
        assert_eq!(t1, t2);

        let loc = Location::Named("layer_0".to_string());
        let l1 = writer.intern_location(&loc);
        let l2 = writer.intern_location(&loc);
        assert_eq!(l1, l2);

        let mut dict = IndexMap::new();
        dict.insert("k".to_string(), Attribute::Int(42));
        let d1 = writer.intern_attr_dict(&dict);
        let d2 = writer.intern_attr_dict(&dict);
        assert_eq!(d1, d2);
    }
}
