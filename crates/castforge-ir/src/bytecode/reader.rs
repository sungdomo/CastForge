//! Pure-Rust MLIR bytecode (`.mlirbc`) reader and [`MlirBytecodeParseTranslator`]
//! (`castforge_ir::bytecode::reader`).

use super::encoding::{
    ALIGNMENT_BYTE, BytecodeError, MAX_BYTECODE_VERSION, MAX_EXPANDED_ATTR_TYPE_BYTES,
    MAX_EXPANDED_ATTR_TYPE_NODES, MAX_PREALLOC_CAPACITY, MAX_TYPE_ATTR_DEPTH, MIN_BYTECODE_VERSION,
    MLIR_BYTECODE_MAGIC, ResourceKind, SectionId, builtin_attr, builtin_type, decode_signed_varint,
    decode_varint, op_mask, stablehlo_attr, stablehlo_type,
};
use crate::parser::{MAX_REGION_NESTING_DEPTH, parse_attribute_value, parse_type};
use crate::tensor_store::{write_mlir_f32, write_mlir_f64, write_nd_indexed, write_nd_slice};
use crate::{
    Attribute, BlockId, DEFAULT_MAX_TENSOR_STORE_BYTES, DType, Dim, Location,
    MAX_INLINE_DENSE_ELEMENTS, Module, OpDesc, OpName, Payload, RegionId, TensorBacking,
    TensorEntry, TensorStore, TensorType, Translator, Type, ValueId, bf16_bits_to_f32,
    f8e4m3fn_bits_to_f32, f8e5m2_bits_to_f32, f16_bits_to_f32,
};
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::sync::Arc;

/// Parses a binary MLIR bytecode buffer (`.mlirbc`) into a CastForge [`Module`].
pub fn parse_mlir_bytecode(bytes: &[u8]) -> Result<Module, BytecodeError> {
    parse_mlir_bytecode_with_max_tensor_store(bytes, DEFAULT_MAX_TENSOR_STORE_BYTES)
}

/// Parses a binary MLIR bytecode buffer (`.mlirbc`) into a CastForge [`Module`] with a custom
/// `TensorStore` heap byte budget.
pub fn parse_mlir_bytecode_with_max_tensor_store(
    bytes: &[u8],
    max_tensor_store_bytes: usize,
) -> Result<Module, BytecodeError> {
    let mut reader = MlirBytecodeReader::new(bytes, max_tensor_store_bytes);
    reader.parse()
}

/// Composable A-to-B [`Translator`] stage that decodes binary MLIR bytecode (`bytes -> ir`).
pub struct MlirBytecodeParseTranslator;

impl Translator for MlirBytecodeParseTranslator {
    fn name(&self) -> &str {
        "parse-mlirbc"
    }

    fn input_kind(&self) -> &'static str {
        "bytes"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let bytes = input.into_bytes()?;
        let module = parse_mlir_bytecode(&bytes)?;
        Ok(Payload::from_ir(module))
    }
}

#[derive(Clone, Copy)]
struct SectionSlice<'a> {
    data: &'a [u8],
    base_offset: usize,
}

struct DialectEntry {
    name: String,
    stablehlo_version: Option<(u64, u64, u64)>,
}

struct OpNameEntry {
    dialect: String,
    name: String,
}

struct DialectResourceEntry<'a> {
    key: String,
    blob: Option<&'a [u8]>,
}

#[derive(Clone, Copy)]
struct AttrTypeEntryMeta {
    dialect_idx: usize,
    offset: usize,
    size: usize,
    has_custom_encoding: bool,
}

#[derive(Clone)]
enum ResolvedAttr {
    Attr(Attribute),
    Loc(Location),
}

#[derive(Clone, Copy, Debug, Default)]
struct ExpansionCost {
    nodes: usize,
    bytes: usize,
}

impl ExpansionCost {
    fn single_type(extra_bytes: usize) -> Self {
        Self {
            nodes: 1,
            bytes: size_of::<Type>().saturating_add(extra_bytes),
        }
    }

    fn single_attr(extra_bytes: usize) -> Self {
        Self {
            nodes: 1,
            bytes: size_of::<Attribute>().saturating_add(extra_bytes),
        }
    }

    fn single_loc(extra_bytes: usize) -> Self {
        Self {
            nodes: 1,
            bytes: size_of::<Location>().saturating_add(extra_bytes),
        }
    }

    fn checked_add(self, rhs: Self) -> Option<Self> {
        Some(Self {
            nodes: self.nodes.checked_add(rhs.nodes)?,
            bytes: self.bytes.checked_add(rhs.bytes)?,
        })
    }
}

struct CachedAttr {
    value: ResolvedAttr,
    cost: ExpansionCost,
}

struct CachedType {
    value: Type,
    cost: ExpansionCost,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    base_offset: usize,
    version: Option<u64>,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], base_offset: usize, version: Option<u64>) -> Self {
        Self {
            data,
            pos: 0,
            base_offset,
            version,
        }
    }

    fn abs_offset(&self) -> usize {
        self.base_offset + self.pos
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, BytecodeError> {
        let Some(&b) = self.data.get(self.pos) else {
            return Err(BytecodeError::UnexpectedEof {
                offset: self.abs_offset(),
                version: self.version,
                context,
            });
        };
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, len: usize, context: &'static str) -> Result<&'a [u8], BytecodeError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| BytecodeError::UnexpectedEof {
                offset: self.abs_offset(),
                version: self.version,
                context,
            })?;
        if end > self.data.len() {
            return Err(BytecodeError::UnexpectedEof {
                offset: self.abs_offset(),
                version: self.version,
                context,
            });
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_varint(&mut self, context: &'static str) -> Result<u64, BytecodeError> {
        decode_varint(
            self.data,
            &mut self.pos,
            self.base_offset,
            self.version,
            context,
        )
    }

    fn read_signed_varint(&mut self, context: &'static str) -> Result<i64, BytecodeError> {
        decode_signed_varint(
            self.data,
            &mut self.pos,
            self.base_offset,
            self.version,
            context,
        )
    }

    fn read_null_terminated_str(
        &mut self,
        context: &'static str,
    ) -> Result<&'a str, BytecodeError> {
        let start = self.pos;
        let rel = self.data[start..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| BytecodeError::UnexpectedEof {
                offset: self.abs_offset(),
                version: self.version,
                context,
            })?;
        let slice = &self.data[start..start + rel];
        self.pos = start + rel + 1;
        std::str::from_utf8(slice).map_err(|_| BytecodeError::InvalidUtf8 {
            offset: self.base_offset + start,
            version: self.version.unwrap_or(0),
            context,
        })
    }

    fn align_to(&mut self, alignment: u64) -> Result<(), BytecodeError> {
        let version = self.version.unwrap_or(0);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(BytecodeError::InvalidAlignment {
                offset: self.abs_offset(),
                version,
                alignment,
            });
        }
        let align = usize::try_from(alignment).map_err(|_| BytecodeError::InvalidAlignment {
            offset: self.abs_offset(),
            version,
            alignment,
        })?;
        let rem = self.abs_offset() % align;
        if rem != 0 {
            let pad = align - rem;
            let pad_bytes = self.read_bytes(pad, "alignment padding")?;
            if let Some(bad) = pad_bytes.iter().position(|&b| b != ALIGNMENT_BYTE) {
                return Err(BytecodeError::InvalidSection {
                    offset: self.abs_offset() - pad + bad,
                    version,
                    section_id: 0,
                    message: format!(
                        "unexpected alignment padding byte 0x{:02x} \
                         (expected 0x{ALIGNMENT_BYTE:02x})",
                        pad_bytes[bad]
                    ),
                });
            }
        }
        Ok(())
    }

    fn read_section(&mut self) -> Result<(SectionId, SectionSlice<'a>), BytecodeError> {
        let start_off = self.abs_offset();
        let version = self.version.unwrap_or(0);
        let id_and_align = self.read_u8("section header")?;
        let raw_id = id_and_align & 0x7F;
        let has_align = (id_and_align & 0x80) != 0;
        let section_id =
            SectionId::from_u8(raw_id).ok_or_else(|| BytecodeError::InvalidSection {
                offset: start_off,
                version,
                section_id: raw_id,
                message: format!("unknown section id {raw_id}"),
            })?;
        let length_u64 = self.read_varint("section length")?;
        let length = usize::try_from(length_u64).map_err(|_| BytecodeError::InvalidSection {
            offset: start_off,
            version,
            section_id: raw_id,
            message: format!("section length {length_u64} exceeds addressable memory"),
        })?;
        if has_align {
            let alignment = self.read_varint("section alignment")?;
            self.align_to(alignment)?;
        }
        let payload_offset = self.abs_offset();
        if length > self.remaining() {
            return Err(BytecodeError::InvalidSection {
                offset: payload_offset,
                version,
                section_id: raw_id,
                message: format!(
                    "section length {length} exceeds remaining input ({} bytes)",
                    self.remaining()
                ),
            });
        }
        let data = self.read_bytes(length, "section payload")?;
        Ok((
            section_id,
            SectionSlice {
                data,
                base_offset: payload_offset,
            },
        ))
    }
}

/// Stateful pure-Rust MLIR bytecode reader.
pub struct MlirBytecodeReader<'a> {
    input: &'a [u8],
    max_tensor_store_bytes: usize,
    version: u64,
    strings: Vec<String>,
    dialects: Vec<DialectEntry>,
    op_names: Vec<OpNameEntry>,
    dialect_resources: Vec<DialectResourceEntry<'a>>,
    attr_type_section: SectionSlice<'a>,
    attr_metas: Vec<AttrTypeEntryMeta>,
    type_metas: Vec<AttrTypeEntryMeta>,
    resolved_attrs: Vec<Option<CachedAttr>>,
    resolved_types: Vec<Option<CachedType>>,
    resolving_attrs: Vec<bool>,
    resolving_types: Vec<bool>,
    expanded_nodes: usize,
    expanded_bytes: usize,
    properties_blobs: Vec<SectionSlice<'a>>,
    loaded_resource_blobs: HashMap<String, (TensorType, &'a [u8])>,
    loaded_resource_bytes: usize,
}

impl<'a> MlirBytecodeReader<'a> {
    /// Creates a new bytecode reader over `input`.
    pub fn new(input: &'a [u8], max_tensor_store_bytes: usize) -> Self {
        Self {
            input,
            max_tensor_store_bytes,
            version: 0,
            strings: Vec::new(),
            dialects: Vec::new(),
            op_names: Vec::new(),
            dialect_resources: Vec::new(),
            attr_type_section: SectionSlice {
                data: &[],
                base_offset: 0,
            },
            attr_metas: Vec::new(),
            type_metas: Vec::new(),
            resolved_attrs: Vec::new(),
            resolved_types: Vec::new(),
            resolving_attrs: Vec::new(),
            resolving_types: Vec::new(),
            expanded_nodes: 0,
            expanded_bytes: 0,
            properties_blobs: Vec::new(),
            loaded_resource_blobs: HashMap::new(),
            loaded_resource_bytes: 0,
        }
    }

    /// Parses the bytecode buffer into a [`Module`].
    pub fn parse(&mut self) -> Result<Module, BytecodeError> {
        self.expanded_nodes = 0;
        self.expanded_bytes = 0;
        let mut cursor = Cursor::new(self.input, 0, None);
        let magic = cursor.read_bytes(4, "magic header")?;
        if magic != MLIR_BYTECODE_MAGIC {
            return Err(BytecodeError::InvalidMagic { offset: 0 });
        }

        let ver_off = cursor.abs_offset();
        let version = cursor.read_varint("bytecode version")?;
        if !(MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION).contains(&version) {
            return Err(BytecodeError::UnsupportedVersion {
                offset: ver_off,
                version,
                min: MIN_BYTECODE_VERSION,
                max: MAX_BYTECODE_VERSION,
            });
        }
        self.version = version;
        cursor.version = Some(version);

        // Producer string (null-terminated UTF-8).
        let _producer = cursor.read_null_terminated_str("producer string")?;

        let mut string_sec: Option<SectionSlice<'a>> = None;
        let mut dialect_sec: Option<SectionSlice<'a>> = None;
        let mut attr_type_sec: Option<SectionSlice<'a>> = None;
        let mut attr_type_off_sec: Option<SectionSlice<'a>> = None;
        let mut ir_sec: Option<SectionSlice<'a>> = None;
        let mut resource_sec: Option<SectionSlice<'a>> = None;
        let mut resource_off_sec: Option<SectionSlice<'a>> = None;
        let mut props_sec: Option<SectionSlice<'a>> = None;

        while !cursor.is_eof() {
            let (id, slice) = cursor.read_section()?;
            match id {
                SectionId::String => string_sec = Some(slice),
                SectionId::Dialect => dialect_sec = Some(slice),
                SectionId::AttrType => attr_type_sec = Some(slice),
                SectionId::AttrTypeOffset => attr_type_off_sec = Some(slice),
                SectionId::Ir => ir_sec = Some(slice),
                SectionId::Resource => resource_sec = Some(slice),
                SectionId::ResourceOffset => resource_off_sec = Some(slice),
                SectionId::Properties => props_sec = Some(slice),
                SectionId::DialectVersions => {}
            }
        }

        let string_sec = string_sec.ok_or_else(|| BytecodeError::InvalidSection {
            offset: cursor.abs_offset(),
            version,
            section_id: SectionId::String as u8,
            message: "missing required String section".to_string(),
        })?;
        let dialect_sec = dialect_sec.ok_or_else(|| BytecodeError::InvalidSection {
            offset: cursor.abs_offset(),
            version,
            section_id: SectionId::Dialect as u8,
            message: "missing required Dialect section".to_string(),
        })?;
        let attr_type_sec = attr_type_sec.ok_or_else(|| BytecodeError::InvalidSection {
            offset: cursor.abs_offset(),
            version,
            section_id: SectionId::AttrType as u8,
            message: "missing required AttrType section".to_string(),
        })?;
        let attr_type_off_sec = attr_type_off_sec.ok_or_else(|| BytecodeError::InvalidSection {
            offset: cursor.abs_offset(),
            version,
            section_id: SectionId::AttrTypeOffset as u8,
            message: "missing required AttrTypeOffset section".to_string(),
        })?;
        let ir_sec = ir_sec.ok_or_else(|| BytecodeError::InvalidSection {
            offset: cursor.abs_offset(),
            version,
            section_id: SectionId::Ir as u8,
            message: "missing required IR section".to_string(),
        })?;

        self.parse_string_section(string_sec)?;
        self.parse_dialect_section(dialect_sec)?;
        if let (Some(res_sec), Some(res_off_sec)) = (resource_sec, resource_off_sec) {
            self.parse_resource_sections(res_sec, res_off_sec)?;
        }
        if let Some(ps) = props_sec {
            self.parse_properties_section(ps)?;
        }
        self.parse_attr_type_offsets(attr_type_sec, attr_type_off_sec)?;

        let mut module = Module::new(None);
        module.tensor_store = TensorStore::with_max_bytes(self.max_tensor_store_bytes);
        self.parse_ir_section(ir_sec, &mut module)?;

        for (key, (ty, blob)) in std::mem::take(&mut self.loaded_resource_blobs) {
            let entry = TensorEntry {
                name: key,
                ty,
                backing: TensorBacking::InMemory(blob.to_vec()),
            };
            module.tensor_store.try_insert(entry).map_err(|e| {
                BytecodeError::MemoryBudgetExceeded {
                    offset: ir_sec.base_offset,
                    version: self.version,
                    message: e.to_string(),
                }
            })?;
        }

        Ok(module)
    }

    fn parse_string_section(&mut self, sec: SectionSlice<'a>) -> Result<(), BytecodeError> {
        let mut cur = Cursor::new(sec.data, sec.base_offset, Some(self.version));
        let num_strings_u64 = cur.read_varint("string count")?;
        let num_strings =
            usize::try_from(num_strings_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: sec.base_offset,
                version: self.version,
                section_id: SectionId::String as u8,
                message: format!("string count {num_strings_u64} out of range"),
            })?;
        self.strings = Vec::with_capacity(num_strings.min(MAX_PREALLOC_CAPACITY));
        let mut end = sec.data.len();
        for _ in 0..num_strings {
            let len_off = cur.abs_offset();
            let len_u64 = cur.read_varint("string length")?;
            let len = usize::try_from(len_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: len_off,
                version: self.version,
                section_id: SectionId::String as u8,
                message: format!("string length {len_u64} out of range"),
            })?;
            if len > end || end - len < cur.pos {
                return Err(BytecodeError::InvalidSection {
                    offset: len_off,
                    version: self.version,
                    section_id: SectionId::String as u8,
                    message: format!("string length {len} overlaps string table metadata"),
                });
            }
            let start = end - len;
            let raw = &sec.data[start..end];
            end = start;
            let trimmed = raw.strip_suffix(&[0]).unwrap_or(raw);
            let s = std::str::from_utf8(trimmed).map_err(|_| BytecodeError::InvalidUtf8 {
                offset: sec.base_offset + start,
                version: self.version,
                context: "string section entry",
            })?;
            self.strings.push(s.to_string());
        }
        Ok(())
    }

    fn get_string(&self, idx: u64, offset: usize) -> Result<&str, BytecodeError> {
        let i = usize::try_from(idx).map_err(|_| BytecodeError::IndexOutOfBounds {
            offset,
            version: self.version,
            kind: "string",
            index: idx,
            count: self.strings.len(),
        })?;
        self.strings
            .get(i)
            .map(String::as_str)
            .ok_or(BytecodeError::IndexOutOfBounds {
                offset,
                version: self.version,
                kind: "string",
                index: idx,
                count: self.strings.len(),
            })
    }

    fn parse_dialect_section(&mut self, sec: SectionSlice<'a>) -> Result<(), BytecodeError> {
        let mut cur = Cursor::new(sec.data, sec.base_offset, Some(self.version));
        let num_dialects_u64 = cur.read_varint("dialect count")?;
        let num_dialects =
            usize::try_from(num_dialects_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: sec.base_offset,
                version: self.version,
                section_id: SectionId::Dialect as u8,
                message: format!("dialect count {num_dialects_u64} out of range"),
            })?;
        self.dialects = Vec::with_capacity(num_dialects.min(MAX_PREALLOC_CAPACITY));
        for _ in 0..num_dialects {
            let entry_off = cur.abs_offset();
            let (name_idx, has_ver) = if self.version >= 4 {
                let raw = cur.read_varint("dialect name and version flag")?;
                (raw >> 1, (raw & 1) != 0)
            } else {
                (cur.read_varint("dialect name")?, false)
            };
            let name = self.get_string(name_idx, entry_off)?.to_string();
            let mut stablehlo_version = None;
            if has_ver {
                let (ver_sec_id, ver_slice) = cur.read_section()?;
                if ver_sec_id != SectionId::DialectVersions {
                    return Err(BytecodeError::InvalidSection {
                        offset: ver_slice.base_offset,
                        version: self.version,
                        section_id: ver_sec_id as u8,
                        message: "expected DialectVersions section for versioned dialect"
                            .to_string(),
                    });
                }
                if name == "stablehlo" {
                    let mut vcur =
                        Cursor::new(ver_slice.data, ver_slice.base_offset, Some(self.version));
                    if let (Ok(maj), Ok(min), Ok(pat)) = (
                        vcur.read_varint("stablehlo major"),
                        vcur.read_varint("stablehlo minor"),
                        vcur.read_varint("stablehlo patch"),
                    ) {
                        stablehlo_version = Some((maj, min, pat));
                    }
                }
            }
            self.dialects.push(DialectEntry {
                name,
                stablehlo_version,
            });
        }

        // Operation names grouped by dialect.
        while !cur.is_eof() {
            let grp_off = cur.abs_offset();
            let dialect_idx_u64 = cur.read_varint("op group dialect index")?;
            let dialect_idx =
                usize::try_from(dialect_idx_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
                    offset: grp_off,
                    version: self.version,
                    kind: "dialect",
                    index: dialect_idx_u64,
                    count: self.dialects.len(),
                })?;
            let dialect_name = self
                .dialects
                .get(dialect_idx)
                .ok_or(BytecodeError::IndexOutOfBounds {
                    offset: grp_off,
                    version: self.version,
                    kind: "dialect",
                    index: dialect_idx_u64,
                    count: self.dialects.len(),
                })?
                .name
                .clone();
            let num_ops_u64 = cur.read_varint("op group count")?;
            let num_ops =
                usize::try_from(num_ops_u64).map_err(|_| BytecodeError::InvalidSection {
                    offset: cur.abs_offset(),
                    version: self.version,
                    section_id: SectionId::Dialect as u8,
                    message: format!("op group count {num_ops_u64} out of range"),
                })?;
            for _ in 0..num_ops {
                let op_off = cur.abs_offset();
                let name_idx = if self.version >= 6 {
                    // Low bit encodes whether the op is registered; discard it.
                    cur.read_varint("op name and registered flag")? >> 1
                } else {
                    cur.read_varint("op name")?
                };
                let op_name = self.get_string(name_idx, op_off)?.to_string();
                self.op_names.push(OpNameEntry {
                    dialect: dialect_name.clone(),
                    name: op_name,
                });
            }
        }
        Ok(())
    }

    fn parse_resource_sections(
        &mut self,
        res_sec: SectionSlice<'a>,
        res_off_sec: SectionSlice<'a>,
    ) -> Result<(), BytecodeError> {
        let mut off_cur = Cursor::new(
            res_off_sec.data,
            res_off_sec.base_offset,
            Some(self.version),
        );
        let mut data_cur = Cursor::new(res_sec.data, res_sec.base_offset, Some(self.version));

        let num_ext_groups_u64 = off_cur.read_varint("external resource group count")?;
        let num_ext_groups =
            usize::try_from(num_ext_groups_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: off_cur.abs_offset(),
                version: self.version,
                section_id: SectionId::ResourceOffset as u8,
                message: format!("external resource group count {num_ext_groups_u64} out of range"),
            })?;

        for _ in 0..num_ext_groups {
            let grp_off = off_cur.abs_offset();
            let grp_key_idx = off_cur.read_varint("external resource group key")?;
            let _grp_key = self.get_string(grp_key_idx, grp_off)?;
            self.parse_resource_group(&mut off_cur, &mut data_cur, false)?;
        }

        while !off_cur.is_eof() {
            let grp_off = off_cur.abs_offset();
            let dialect_idx_u64 = off_cur.read_varint("dialect resource group index")?;
            let dialect_idx =
                usize::try_from(dialect_idx_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
                    offset: grp_off,
                    version: self.version,
                    kind: "dialect",
                    index: dialect_idx_u64,
                    count: self.dialects.len(),
                })?;
            if dialect_idx >= self.dialects.len() {
                return Err(BytecodeError::IndexOutOfBounds {
                    offset: grp_off,
                    version: self.version,
                    kind: "dialect",
                    index: dialect_idx_u64,
                    count: self.dialects.len(),
                });
            }
            self.parse_resource_group(&mut off_cur, &mut data_cur, true)?;
        }
        Ok(())
    }

    fn parse_resource_group(
        &mut self,
        off_cur: &mut Cursor<'a>,
        data_cur: &mut Cursor<'a>,
        is_dialect_group: bool,
    ) -> Result<(), BytecodeError> {
        let num_res_u64 = off_cur.read_varint("resource count")?;
        let num_res = usize::try_from(num_res_u64).map_err(|_| BytecodeError::InvalidSection {
            offset: off_cur.abs_offset(),
            version: self.version,
            section_id: SectionId::ResourceOffset as u8,
            message: format!("resource count {num_res_u64} out of range"),
        })?;
        for _ in 0..num_res {
            let key_off = off_cur.abs_offset();
            let key_idx = off_cur.read_varint("resource key")?;
            let key = self.get_string(key_idx, key_off)?.to_string();
            let size_u64 = off_cur.read_varint("resource size")?;
            let size = usize::try_from(size_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: off_cur.abs_offset(),
                version: self.version,
                section_id: SectionId::ResourceOffset as u8,
                message: format!("resource size {size_u64} out of range"),
            })?;
            let kind_off = off_cur.abs_offset();
            let kind_u8 = off_cur.read_u8("resource kind")?;
            let kind =
                ResourceKind::from_u8(kind_u8).ok_or_else(|| BytecodeError::InvalidSection {
                    offset: kind_off,
                    version: self.version,
                    section_id: SectionId::ResourceOffset as u8,
                    message: format!("unknown resource kind {kind_u8}"),
                })?;
            let entry_base = data_cur.abs_offset();
            let raw_slice = data_cur.read_bytes(size, "resource payload")?;
            let blob = match kind {
                ResourceKind::Blob => {
                    let mut bcur = Cursor::new(raw_slice, entry_base, Some(self.version));
                    let align = bcur.read_varint("resource blob alignment")?;
                    bcur.align_to(align)?;
                    Some(&bcur.data[bcur.pos..])
                }
                ResourceKind::Empty | ResourceKind::Bool | ResourceKind::String => None,
            };
            if is_dialect_group {
                self.dialect_resources
                    .push(DialectResourceEntry { key, blob });
            }
        }
        Ok(())
    }

    fn parse_properties_section(&mut self, sec: SectionSlice<'a>) -> Result<(), BytecodeError> {
        let mut cur = Cursor::new(sec.data, sec.base_offset, Some(self.version));
        let count_u64 = cur.read_varint("properties count")?;
        let count = usize::try_from(count_u64).map_err(|_| BytecodeError::InvalidSection {
            offset: sec.base_offset,
            version: self.version,
            section_id: SectionId::Properties as u8,
            message: format!("properties count {count_u64} out of range"),
        })?;
        self.properties_blobs = Vec::with_capacity(count.min(MAX_PREALLOC_CAPACITY));
        for _ in 0..count {
            let size_u64 = cur.read_varint("property blob size")?;
            let size = usize::try_from(size_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: cur.abs_offset(),
                version: self.version,
                section_id: SectionId::Properties as u8,
                message: format!("property blob size {size_u64} out of range"),
            })?;
            let base = cur.abs_offset();
            let data = cur.read_bytes(size, "property blob")?;
            self.properties_blobs.push(SectionSlice {
                data,
                base_offset: base,
            });
        }
        Ok(())
    }

    fn parse_attr_type_offsets(
        &mut self,
        attr_type_sec: SectionSlice<'a>,
        off_sec: SectionSlice<'a>,
    ) -> Result<(), BytecodeError> {
        self.attr_type_section = attr_type_sec;
        let mut cur = Cursor::new(off_sec.data, off_sec.base_offset, Some(self.version));
        let num_attrs_u64 = cur.read_varint("attribute count")?;
        let num_types_u64 = cur.read_varint("type count")?;
        let num_attrs =
            usize::try_from(num_attrs_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: off_sec.base_offset,
                version: self.version,
                section_id: SectionId::AttrTypeOffset as u8,
                message: format!("attribute count {num_attrs_u64} out of range"),
            })?;
        let num_types =
            usize::try_from(num_types_u64).map_err(|_| BytecodeError::InvalidSection {
                offset: off_sec.base_offset,
                version: self.version,
                section_id: SectionId::AttrTypeOffset as u8,
                message: format!("type count {num_types_u64} out of range"),
            })?;
        self.attr_metas = Vec::with_capacity(num_attrs.min(MAX_PREALLOC_CAPACITY));
        self.type_metas = Vec::with_capacity(num_types.min(MAX_PREALLOC_CAPACITY));

        let mut data_offset = 0usize;
        while !cur.is_eof() {
            let grp_off = cur.abs_offset();
            let dialect_idx_u64 = cur.read_varint("attr/type group dialect index")?;
            let dialect_idx =
                usize::try_from(dialect_idx_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
                    offset: grp_off,
                    version: self.version,
                    kind: "dialect",
                    index: dialect_idx_u64,
                    count: self.dialects.len(),
                })?;
            if dialect_idx >= self.dialects.len() {
                return Err(BytecodeError::IndexOutOfBounds {
                    offset: grp_off,
                    version: self.version,
                    kind: "dialect",
                    index: dialect_idx_u64,
                    count: self.dialects.len(),
                });
            }
            let num_entries_u64 = cur.read_varint("attr/type group entry count")?;
            let num_entries =
                usize::try_from(num_entries_u64).map_err(|_| BytecodeError::InvalidSection {
                    offset: cur.abs_offset(),
                    version: self.version,
                    section_id: SectionId::AttrTypeOffset as u8,
                    message: format!("attr/type entry count {num_entries_u64} out of range"),
                })?;
            for _ in 0..num_entries {
                let entry_off = cur.abs_offset();
                let size_and_flag = cur.read_varint("attr/type entry size")?;
                let has_custom_encoding = (size_and_flag & 1) != 0;
                let size = usize::try_from(size_and_flag >> 1).map_err(|_| {
                    BytecodeError::InvalidSection {
                        offset: entry_off,
                        version: self.version,
                        section_id: SectionId::AttrTypeOffset as u8,
                        message: "attr/type entry size out of range".to_string(),
                    }
                })?;
                let next_offset =
                    data_offset
                        .checked_add(size)
                        .ok_or_else(|| BytecodeError::InvalidSection {
                            offset: entry_off,
                            version: self.version,
                            section_id: SectionId::AttrTypeOffset as u8,
                            message: "attr/type data offset overflow".to_string(),
                        })?;
                if next_offset > attr_type_sec.data.len() {
                    return Err(BytecodeError::InvalidSection {
                        offset: entry_off,
                        version: self.version,
                        section_id: SectionId::AttrTypeOffset as u8,
                        message: format!(
                            "attr/type entry range {data_offset}..{next_offset} exceeds \
                             AttrType section length ({})",
                            attr_type_sec.data.len()
                        ),
                    });
                }
                let meta = AttrTypeEntryMeta {
                    dialect_idx,
                    offset: data_offset,
                    size,
                    has_custom_encoding,
                };
                data_offset = next_offset;
                if self.attr_metas.len() < num_attrs {
                    self.attr_metas.push(meta);
                } else if self.type_metas.len() < num_types {
                    self.type_metas.push(meta);
                } else {
                    return Err(BytecodeError::InvalidSection {
                        offset: entry_off,
                        version: self.version,
                        section_id: SectionId::AttrTypeOffset as u8,
                        message: "too many attr/type entries for declared header counts"
                            .to_string(),
                    });
                }
            }
        }

        if self.attr_metas.len() != num_attrs || self.type_metas.len() != num_types {
            return Err(BytecodeError::InvalidSection {
                offset: off_sec.base_offset,
                version: self.version,
                section_id: SectionId::AttrTypeOffset as u8,
                message: format!(
                    "expected {num_attrs} attrs and {num_types} types, found {} attrs and {} types",
                    self.attr_metas.len(),
                    self.type_metas.len()
                ),
            });
        }

        self.resolved_attrs = (0..num_attrs).map(|_| None).collect();
        self.resolved_types = (0..num_types).map(|_| None).collect();
        self.resolving_attrs = vec![false; num_attrs];
        self.resolving_types = vec![false; num_types];
        Ok(())
    }

    fn charge_expansion(
        &mut self,
        nodes: usize,
        bytes: usize,
        offset: usize,
    ) -> Result<(), BytecodeError> {
        let next_nodes = self.expanded_nodes.checked_add(nodes).ok_or_else(|| {
            BytecodeError::MemoryBudgetExceeded {
                offset,
                version: self.version,
                message: format!(
                    "expanded attribute/type node count overflows budget \
                     ({MAX_EXPANDED_ATTR_TYPE_NODES})"
                ),
            }
        })?;
        if next_nodes > MAX_EXPANDED_ATTR_TYPE_NODES {
            return Err(BytecodeError::MemoryBudgetExceeded {
                offset,
                version: self.version,
                message: format!(
                    "expanded attribute/type node count ({next_nodes}) exceeds budget \
                     ({MAX_EXPANDED_ATTR_TYPE_NODES})"
                ),
            });
        }
        let next_bytes = self.expanded_bytes.checked_add(bytes).ok_or_else(|| {
            BytecodeError::MemoryBudgetExceeded {
                offset,
                version: self.version,
                message: format!(
                    "expanded attribute/type byte estimate overflows budget \
                     ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                ),
            }
        })?;
        if next_bytes > MAX_EXPANDED_ATTR_TYPE_BYTES {
            return Err(BytecodeError::MemoryBudgetExceeded {
                offset,
                version: self.version,
                message: format!(
                    "expanded attribute/type byte estimate ({next_bytes} bytes) exceeds budget \
                     ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                ),
            });
        }
        self.expanded_nodes = next_nodes;
        self.expanded_bytes = next_bytes;
        Ok(())
    }

    fn add_cost(
        &self,
        lhs: ExpansionCost,
        rhs: ExpansionCost,
        offset: usize,
    ) -> Result<ExpansionCost, BytecodeError> {
        lhs.checked_add(rhs)
            .ok_or_else(|| BytecodeError::MemoryBudgetExceeded {
                offset,
                version: self.version,
                message: format!(
                    "expanded attribute/type cost overflows budget \
                     ({MAX_EXPANDED_ATTR_TYPE_NODES} nodes, {MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                ),
            })
    }

    fn resolve_type(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<Type, BytecodeError> {
        self.resolve_type_with_cost(idx_u64, ref_offset, depth)
            .map(|(ty, _)| ty)
    }

    fn resolve_type_with_cost(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<(Type, ExpansionCost), BytecodeError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            return Err(BytecodeError::NestingDepthExceeded {
                offset: ref_offset,
                version: self.version,
                max_depth: MAX_TYPE_ATTR_DEPTH,
            });
        }
        let idx = usize::try_from(idx_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
            offset: ref_offset,
            version: self.version,
            kind: "type",
            index: idx_u64,
            count: self.type_metas.len(),
        })?;
        if idx >= self.type_metas.len() {
            return Err(BytecodeError::IndexOutOfBounds {
                offset: ref_offset,
                version: self.version,
                kind: "type",
                index: idx_u64,
                count: self.type_metas.len(),
            });
        }
        if let Some(cost) = self.resolved_types[idx].as_ref().map(|c| c.cost) {
            self.charge_expansion(cost.nodes, cost.bytes, ref_offset)?;
            if let Some(cached) = &self.resolved_types[idx] {
                return Ok((cached.value.clone(), cost));
            }
        }
        if self.resolving_types[idx] {
            return Err(BytecodeError::InvalidIr {
                offset: ref_offset,
                version: self.version,
                message: format!("cyclic type reference at type index {idx}"),
            });
        }
        self.resolving_types[idx] = true;
        let meta = self.type_metas[idx];
        let slice = &self.attr_type_section.data[meta.offset..meta.offset + meta.size];
        let base_off = self.attr_type_section.base_offset + meta.offset;
        let result = if !meta.has_custom_encoding {
            let trimmed = slice.strip_suffix(&[0]).unwrap_or(slice);
            let text = std::str::from_utf8(trimmed).map_err(|_| BytecodeError::InvalidUtf8 {
                offset: base_off,
                version: self.version,
                context: "assembly type fallback",
            })?;
            let ty = parse_type(text, 1).unwrap_or_else(|_| Type::Opaque(text.to_string()));
            let cost = estimate_type_cost(&ty, base_off, self.version)?;
            self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
            Ok((ty, cost))
        } else {
            let dialect = self.dialects[meta.dialect_idx].name.clone();
            self.decode_custom_type(&dialect, slice, base_off, depth)
        };
        self.resolving_types[idx] = false;
        let (ty, cost) = result?;
        self.resolved_types[idx] = Some(CachedType {
            value: ty.clone(),
            cost,
        });
        Ok((ty, cost))
    }

    fn decode_custom_type(
        &mut self,
        dialect: &str,
        slice: &'a [u8],
        base_off: usize,
        depth: usize,
    ) -> Result<(Type, ExpansionCost), BytecodeError> {
        let mut cur = Cursor::new(slice, base_off, Some(self.version));
        let code_off = cur.abs_offset();
        let code = cur.read_varint("custom type code")?;
        match dialect {
            "builtin" => match code {
                builtin_type::INTEGER => {
                    let width_and_sign = cur.read_varint("integer type width/signedness")?;
                    let width = width_and_sign >> 2;
                    let sign = width_and_sign & 0b11;
                    let ty = match (sign, width) {
                        (0 | 1, 1) => Type::Scalar(DType::I1),
                        (0 | 1, 4) => Type::Scalar(DType::I4),
                        (0 | 1, 8) => Type::Scalar(DType::I8),
                        (0 | 1, 16) => Type::Scalar(DType::I16),
                        (0 | 1, 32) => Type::Scalar(DType::I32),
                        (0 | 1, 64) => Type::Scalar(DType::I64),
                        (2, 4) => Type::Scalar(DType::U4),
                        (2, 8) => Type::Scalar(DType::U8),
                        (2, 16) => Type::Scalar(DType::U16),
                        (2, 32) => Type::Scalar(DType::U32),
                        (2, 64) => Type::Scalar(DType::U64),
                        (1, w) => Type::Opaque(format!("si{w}")),
                        (2, w) => Type::Opaque(format!("ui{w}")),
                        (_, w) => Type::Opaque(format!("i{w}")),
                    };
                    let cost = estimate_type_cost(&ty, base_off, self.version)?;
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((ty, cost))
                }
                builtin_type::INDEX => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::Index), cost))
                }
                builtin_type::BF16 => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::BF16), cost))
                }
                builtin_type::F16 => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::F16), cost))
                }
                builtin_type::F32 => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::F32), cost))
                }
                builtin_type::F64 => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::F64), cost))
                }
                builtin_type::F80 => {
                    let cost = ExpansionCost::single_type(3);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Opaque("f80".to_string()), cost))
                }
                builtin_type::F128 => {
                    let cost = ExpansionCost::single_type(4);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Opaque("f128".to_string()), cost))
                }
                builtin_type::F8E5M2 => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::F8E5M2), cost))
                }
                builtin_type::F8E4M3FN => {
                    let cost = ExpansionCost::single_type(0);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Scalar(DType::F8E4M3FN), cost))
                }
                builtin_type::NONE => {
                    let cost = ExpansionCost::single_type(4);
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Opaque("none".to_string()), cost))
                }
                builtin_type::FUNCTION => {
                    let mut total = ExpansionCost::single_type(0);
                    self.charge_expansion(total.nodes, total.bytes, base_off)?;
                    let num_in = usize::try_from(cur.read_varint("function input count")?)
                        .map_err(|_| BytecodeError::InvalidIr {
                            offset: cur.abs_offset(),
                            version: self.version,
                            message: "function input count out of range".to_string(),
                        })?;
                    let mut inputs = Vec::with_capacity(num_in.min(MAX_PREALLOC_CAPACITY));
                    for _ in 0..num_in {
                        let off = cur.abs_offset();
                        let tid = cur.read_varint("function input type")?;
                        let (ty, child_cost) = self.resolve_type_with_cost(tid, off, depth + 1)?;
                        total = self.add_cost(total, child_cost, off)?;
                        inputs.push(ty);
                    }
                    let num_res = usize::try_from(cur.read_varint("function result count")?)
                        .map_err(|_| BytecodeError::InvalidIr {
                            offset: cur.abs_offset(),
                            version: self.version,
                            message: "function result count out of range".to_string(),
                        })?;
                    let mut results = Vec::with_capacity(num_res.min(MAX_PREALLOC_CAPACITY));
                    for _ in 0..num_res {
                        let off = cur.abs_offset();
                        let tid = cur.read_varint("function result type")?;
                        let (ty, child_cost) = self.resolve_type_with_cost(tid, off, depth + 1)?;
                        total = self.add_cost(total, child_cost, off)?;
                        results.push(ty);
                    }
                    Ok((Type::Function { inputs, results }, total))
                }
                builtin_type::RANKED_TENSOR | builtin_type::RANKED_TENSOR_WITH_ENCODING => {
                    let rank = usize::try_from(cur.read_varint("tensor rank")?).map_err(|_| {
                        BytecodeError::InvalidIr {
                            offset: cur.abs_offset(),
                            version: self.version,
                            message: "tensor rank out of range".to_string(),
                        }
                    })?;
                    if rank > TensorType::MAX_TENSOR_RANK {
                        return Err(BytecodeError::InvalidIr {
                            offset: base_off,
                            version: self.version,
                            message: format!(
                                "tensor rank {rank} exceeds MAX_TENSOR_RANK ({})",
                                TensorType::MAX_TENSOR_RANK
                            ),
                        });
                    }
                    let mut shape = Vec::with_capacity(rank.min(MAX_PREALLOC_CAPACITY));
                    for _ in 0..rank {
                        let d = cur.read_signed_varint("tensor dim")?;
                        if d < 0 {
                            shape.push(Dim::Dynamic);
                        } else {
                            shape.push(Dim::Static(d));
                        }
                    }
                    let elem_off = cur.abs_offset();
                    let elem_tid = cur.read_varint("tensor element type")?;
                    let (elem_ty, _elem_cost) =
                        self.resolve_type_with_cost(elem_tid, elem_off, depth + 1)?;
                    let dtype = match elem_ty {
                        Type::Scalar(dt) => dt,
                        other => {
                            return Err(BytecodeError::InvalidIr {
                                offset: elem_off,
                                version: self.version,
                                message: format!("unsupported tensor element type `{other}`"),
                            });
                        }
                    };
                    let encoding = if code == builtin_type::RANKED_TENSOR_WITH_ENCODING {
                        let enc_off = cur.abs_offset();
                        let enc_aid = cur.read_varint("tensor encoding attr")?;
                        let (enc_attr, enc_cost) =
                            self.resolve_attr_value_with_cost(enc_aid, enc_off, depth + 1)?;
                        self.charge_expansion(0, enc_cost.bytes, enc_off)?;
                        Some(enc_attr.to_string())
                    } else {
                        None
                    };
                    let tensor_ty = TensorType {
                        shape,
                        dtype,
                        encoding,
                    };
                    self.validate_tensor_element_limit(&tensor_ty, base_off)?;
                    let ty = Type::Tensor(tensor_ty);
                    let cost = estimate_type_cost(&ty, base_off, self.version)?;
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((ty, cost))
                }
                builtin_type::UNRANKED_TENSOR => {
                    let elem_off = cur.abs_offset();
                    let elem_tid = cur.read_varint("unranked tensor element type")?;
                    let (elem_ty, elem_cost) =
                        self.resolve_type_with_cost(elem_tid, elem_off, depth + 1)?;
                    let est_bytes = "tensor<*x>"
                        .len()
                        .checked_add(elem_cost.bytes)
                        .and_then(|b| b.checked_add(size_of::<Type>()))
                        .ok_or_else(|| BytecodeError::MemoryBudgetExceeded {
                            offset: elem_off,
                            version: self.version,
                            message: format!(
                                "expanded attribute/type byte estimate overflows budget \
                                     ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                            ),
                        })?;
                    self.charge_expansion(1, est_bytes, elem_off)?;
                    let s = format!("tensor<*x{elem_ty}>");
                    let cost = ExpansionCost::single_type(s.len());
                    Ok((Type::Opaque(s), cost))
                }
                builtin_type::TUPLE => {
                    let mut total = ExpansionCost::single_type(0);
                    self.charge_expansion(total.nodes, total.bytes, base_off)?;
                    let count =
                        usize::try_from(cur.read_varint("tuple element count")?).map_err(|_| {
                            BytecodeError::InvalidIr {
                                offset: cur.abs_offset(),
                                version: self.version,
                                message: "tuple element count out of range".to_string(),
                            }
                        })?;
                    let mut elems = Vec::with_capacity(count.min(MAX_PREALLOC_CAPACITY));
                    for _ in 0..count {
                        let off = cur.abs_offset();
                        let tid = cur.read_varint("tuple element type")?;
                        let (ty, child_cost) = self.resolve_type_with_cost(tid, off, depth + 1)?;
                        total = self.add_cost(total, child_cost, off)?;
                        elems.push(ty);
                    }
                    Ok((Type::Tuple(elems), total))
                }
                builtin_type::COMPLEX => {
                    let off = cur.abs_offset();
                    let tid = cur.read_varint("complex element type")?;
                    let (elem, elem_cost) = self.resolve_type_with_cost(tid, off, depth + 1)?;
                    let est_bytes = "complex<>"
                        .len()
                        .checked_add(elem_cost.bytes)
                        .and_then(|b| b.checked_add(size_of::<Type>()))
                        .ok_or_else(|| BytecodeError::MemoryBudgetExceeded {
                            offset: off,
                            version: self.version,
                            message: format!(
                                "expanded attribute/type byte estimate overflows budget \
                                     ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                            ),
                        })?;
                    self.charge_expansion(1, est_bytes, off)?;
                    let s = format!("complex<{elem}>");
                    let cost = ExpansionCost::single_type(s.len());
                    Ok((Type::Opaque(s), cost))
                }
                builtin_type::VECTOR | builtin_type::MEMREF => {
                    let rank =
                        usize::try_from(cur.read_varint("shaped type rank")?).map_err(|_| {
                            BytecodeError::InvalidIr {
                                offset: cur.abs_offset(),
                                version: self.version,
                                message: "shaped type rank out of range".to_string(),
                            }
                        })?;
                    if rank > TensorType::MAX_TENSOR_RANK {
                        return Err(BytecodeError::InvalidIr {
                            offset: base_off,
                            version: self.version,
                            message: format!(
                                "shaped type rank {rank} exceeds MAX_TENSOR_RANK ({})",
                                TensorType::MAX_TENSOR_RANK
                            ),
                        });
                    }
                    let mut dims = Vec::with_capacity(rank.min(MAX_PREALLOC_CAPACITY));
                    let mut dims_bytes = 0usize;
                    for _ in 0..rank {
                        let d = cur.read_signed_varint("shaped dim")?;
                        let dim_str = if d < 0 {
                            "?".to_string()
                        } else {
                            d.to_string()
                        };
                        dims_bytes = dims_bytes
                            .checked_add(dim_str.len().saturating_add(1))
                            .ok_or_else(|| BytecodeError::MemoryBudgetExceeded {
                                offset: cur.abs_offset(),
                                version: self.version,
                                message: format!(
                                    "expanded attribute/type byte estimate overflows budget \
                                         ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                                ),
                            })?;
                        dims.push(dim_str);
                    }
                    let off = cur.abs_offset();
                    let tid = cur.read_varint("shaped element type")?;
                    let (elem, elem_cost) = self.resolve_type_with_cost(tid, off, depth + 1)?;
                    let prefix = if code == builtin_type::VECTOR {
                        "vector"
                    } else {
                        "memref"
                    };
                    let est_bytes = prefix
                        .len()
                        .saturating_add(3)
                        .checked_add(dims_bytes)
                        .and_then(|b| b.checked_add(elem_cost.bytes))
                        .and_then(|b| b.checked_add(size_of::<Type>()))
                        .ok_or_else(|| BytecodeError::MemoryBudgetExceeded {
                            offset: off,
                            version: self.version,
                            message: format!(
                                "expanded attribute/type byte estimate overflows budget \
                                     ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                            ),
                        })?;
                    self.charge_expansion(1, est_bytes, off)?;
                    let s = if dims.is_empty() {
                        format!("{prefix}<{elem}>")
                    } else {
                        format!("{prefix}<{}x{elem}>", dims.join("x"))
                    };
                    let cost = ExpansionCost::single_type(s.len());
                    Ok((Type::Opaque(s), cost))
                }
                other => Err(BytecodeError::UnsupportedDialectEncoding {
                    offset: code_off,
                    version: self.version,
                    dialect: dialect.to_string(),
                    code: other,
                    kind: "type",
                }),
            },
            "stablehlo" => match code {
                stablehlo_type::TOKEN => {
                    let s = "!stablehlo.token".to_string();
                    let cost = ExpansionCost::single_type(s.len());
                    self.charge_expansion(cost.nodes, cost.bytes, base_off)?;
                    Ok((Type::Opaque(s), cost))
                }
                other => Err(BytecodeError::UnsupportedDialectEncoding {
                    offset: code_off,
                    version: self.version,
                    dialect: dialect.to_string(),
                    code: other,
                    kind: "type",
                }),
            },
            _ => Err(BytecodeError::UnsupportedDialectEncoding {
                offset: code_off,
                version: self.version,
                dialect: dialect.to_string(),
                code,
                kind: "type",
            }),
        }
    }

    fn resolve_attr(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<ResolvedAttr, BytecodeError> {
        self.resolve_attr_with_cost(idx_u64, ref_offset, depth)
            .map(|(attr, _)| attr)
    }

    fn resolve_attr_with_cost(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<(ResolvedAttr, ExpansionCost), BytecodeError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            return Err(BytecodeError::NestingDepthExceeded {
                offset: ref_offset,
                version: self.version,
                max_depth: MAX_TYPE_ATTR_DEPTH,
            });
        }
        let idx = usize::try_from(idx_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
            offset: ref_offset,
            version: self.version,
            kind: "attribute",
            index: idx_u64,
            count: self.attr_metas.len(),
        })?;
        if idx >= self.attr_metas.len() {
            return Err(BytecodeError::IndexOutOfBounds {
                offset: ref_offset,
                version: self.version,
                kind: "attribute",
                index: idx_u64,
                count: self.attr_metas.len(),
            });
        }
        if let Some(cost) = self.resolved_attrs[idx].as_ref().map(|c| c.cost) {
            self.charge_expansion(cost.nodes, cost.bytes, ref_offset)?;
            if let Some(cached) = &self.resolved_attrs[idx] {
                return Ok((cached.value.clone(), cost));
            }
        }
        if self.resolving_attrs[idx] {
            return Err(BytecodeError::InvalidIr {
                offset: ref_offset,
                version: self.version,
                message: format!("cyclic attribute reference at attribute index {idx}"),
            });
        }
        self.resolving_attrs[idx] = true;
        let meta = self.attr_metas[idx];
        let slice = &self.attr_type_section.data[meta.offset..meta.offset + meta.size];
        let base_off = self.attr_type_section.base_offset + meta.offset;
        let result = if !meta.has_custom_encoding {
            let trimmed = slice.strip_suffix(&[0]).unwrap_or(slice);
            let text = std::str::from_utf8(trimmed).map_err(|_| BytecodeError::InvalidUtf8 {
                offset: base_off,
                version: self.version,
                context: "assembly attribute fallback",
            })?;
            let resolved = ResolvedAttr::Attr(parse_attribute_value(text));
            let decode_cost = estimate_resolved_attr_cost(&resolved, base_off, self.version)?;
            self.charge_expansion(decode_cost.nodes, decode_cost.bytes, base_off)?;
            let clone_cost = estimate_resolved_attr_clone_cost(&resolved, base_off, self.version)?;
            Ok((resolved, clone_cost))
        } else {
            let dialect = self.dialects[meta.dialect_idx].name.clone();
            let shlo_ver = self.dialects[meta.dialect_idx].stablehlo_version;
            self.decode_custom_attr(&dialect, shlo_ver, slice, base_off, depth)
        };
        self.resolving_attrs[idx] = false;
        let (resolved, cost) = result?;
        self.resolved_attrs[idx] = Some(CachedAttr {
            value: resolved.clone(),
            cost,
        });
        Ok((resolved, cost))
    }

    fn resolve_attr_value(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<Attribute, BytecodeError> {
        self.resolve_attr_value_with_cost(idx_u64, ref_offset, depth)
            .map(|(attr, _)| attr)
    }

    fn resolve_attr_value_with_cost(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<(Attribute, ExpansionCost), BytecodeError> {
        match self.resolve_attr_with_cost(idx_u64, ref_offset, depth)? {
            (ResolvedAttr::Attr(a), cost) => Ok((a, cost)),
            (ResolvedAttr::Loc(loc), loc_cost) => {
                let extra_bytes = loc_cost.bytes.saturating_add(16);
                self.charge_expansion(0, extra_bytes, ref_offset)?;
                let s = loc.to_string();
                let cost = ExpansionCost::single_attr(s.len());
                Ok((Attribute::Opaque(s), cost))
            }
        }
    }

    fn resolve_location(
        &mut self,
        idx_u64: u64,
        ref_offset: usize,
        depth: usize,
    ) -> Result<Location, BytecodeError> {
        match self.resolve_attr(idx_u64, ref_offset, depth)? {
            ResolvedAttr::Loc(loc) => Ok(loc),
            ResolvedAttr::Attr(_) => Ok(Location::Unknown),
        }
    }

    fn decode_custom_attr(
        &mut self,
        dialect: &str,
        stablehlo_version: Option<(u64, u64, u64)>,
        slice: &'a [u8],
        base_off: usize,
        depth: usize,
    ) -> Result<(ResolvedAttr, ExpansionCost), BytecodeError> {
        let mut cur = Cursor::new(slice, base_off, Some(self.version));
        let code_off = cur.abs_offset();
        let code = cur.read_varint("custom attribute code")?;
        match dialect {
            "builtin" => self.decode_builtin_attr(code, code_off, &mut cur, depth),
            "stablehlo" => {
                let resolved =
                    self.decode_stablehlo_attr(code, code_off, stablehlo_version, &mut cur)?;
                let decode_cost = estimate_resolved_attr_cost(&resolved, code_off, self.version)?;
                self.charge_expansion(decode_cost.nodes, decode_cost.bytes, code_off)?;
                let clone_cost =
                    estimate_resolved_attr_clone_cost(&resolved, code_off, self.version)?;
                Ok((resolved, clone_cost))
            }
            _ => Err(BytecodeError::UnsupportedDialectEncoding {
                offset: code_off,
                version: self.version,
                dialect: dialect.to_string(),
                code,
                kind: "attribute",
            }),
        }
    }

    fn decode_builtin_attr(
        &mut self,
        code: u64,
        code_off: usize,
        cur: &mut Cursor<'a>,
        depth: usize,
    ) -> Result<(ResolvedAttr, ExpansionCost), BytecodeError> {
        match code {
            builtin_attr::ARRAY => {
                let mut total = ExpansionCost::single_attr(0);
                self.charge_expansion(total.nodes, total.bytes, code_off)?;
                let count =
                    usize::try_from(cur.read_varint("array attr length")?).map_err(|_| {
                        BytecodeError::InvalidIr {
                            offset: cur.abs_offset(),
                            version: self.version,
                            message: "array attribute length out of range".to_string(),
                        }
                    })?;
                let mut items = Vec::with_capacity(count.min(MAX_PREALLOC_CAPACITY));
                for _ in 0..count {
                    let off = cur.abs_offset();
                    let aid = cur.read_varint("array attr element")?;
                    let (val, child_cost) =
                        self.resolve_attr_value_with_cost(aid, off, depth + 1)?;
                    total = self.add_cost(total, child_cost, off)?;
                    items.push(val);
                }
                Ok((ResolvedAttr::Attr(Attribute::Array(items)), total))
            }
            builtin_attr::DICTIONARY => {
                let mut total = ExpansionCost::single_attr(0);
                self.charge_expansion(total.nodes, total.bytes, code_off)?;
                let count =
                    usize::try_from(cur.read_varint("dict attr length")?).map_err(|_| {
                        BytecodeError::InvalidIr {
                            offset: cur.abs_offset(),
                            version: self.version,
                            message: "dictionary attribute length out of range".to_string(),
                        }
                    })?;
                let mut map = IndexMap::with_capacity(count.min(MAX_PREALLOC_CAPACITY));
                for _ in 0..count {
                    let koff = cur.abs_offset();
                    let key_idx = cur.read_varint("dict attr key")?;
                    let key_len = self.get_string(key_idx, koff)?.len();
                    let key_cost = ExpansionCost {
                        nodes: 0,
                        bytes: size_of::<String>().saturating_add(key_len),
                    };
                    self.charge_expansion(key_cost.nodes, key_cost.bytes, koff)?;
                    let key = self.get_string(key_idx, koff)?.to_string();
                    total = self.add_cost(total, key_cost, koff)?;
                    let voff = cur.abs_offset();
                    let val_idx = cur.read_varint("dict attr value")?;
                    let (val, val_cost) =
                        self.resolve_attr_value_with_cost(val_idx, voff, depth + 1)?;
                    total = self.add_cost(total, val_cost, voff)?;
                    map.insert(key, val);
                }
                Ok((ResolvedAttr::Attr(Attribute::Dictionary(map)), total))
            }
            builtin_attr::STRING => {
                let off = cur.abs_offset();
                let sidx = cur.read_varint("string attr value")?;
                let len = self.get_string(sidx, off)?.len();
                let cost = ExpansionCost::single_attr(len);
                self.charge_expansion(cost.nodes, cost.bytes, off)?;
                let s = self.get_string(sidx, off)?.to_string();
                Ok((ResolvedAttr::Attr(Attribute::String(s)), cost))
            }
            builtin_attr::STRING_WITH_TYPE => {
                let off = cur.abs_offset();
                let sidx = cur.read_varint("typed string attr value")?;
                let len = self.get_string(sidx, off)?.len();
                let cost = ExpansionCost::single_attr(len);
                self.charge_expansion(cost.nodes, cost.bytes, off)?;
                let s = self.get_string(sidx, off)?.to_string();
                let _ty_idx = cur.read_varint("typed string attr type")?;
                Ok((ResolvedAttr::Attr(Attribute::String(s)), cost))
            }
            builtin_attr::FLAT_SYMBOL_REF => {
                let off = cur.abs_offset();
                let sidx = cur.read_varint("flat symbol ref")?;
                let len = self.get_string(sidx, off)?.len();
                let cost = ExpansionCost::single_attr(len);
                self.charge_expansion(cost.nodes, cost.bytes, off)?;
                let s = self.get_string(sidx, off)?.to_string();
                Ok((ResolvedAttr::Attr(Attribute::SymbolRef(s)), cost))
            }
            builtin_attr::SYMBOL_REF => {
                let off = cur.abs_offset();
                let root_idx = cur.read_varint("symbol ref root")?;
                let root_len = self.get_string(root_idx, off)?.len();
                let mut total = ExpansionCost::single_attr(root_len);
                self.charge_expansion(total.nodes, total.bytes, off)?;
                let mut full = self.get_string(root_idx, off)?.to_string();
                let nested_cnt = usize::try_from(cur.read_varint("symbol ref nested count")?)
                    .map_err(|_| BytecodeError::InvalidIr {
                        offset: cur.abs_offset(),
                        version: self.version,
                        message: "symbol ref nested count out of range".to_string(),
                    })?;
                for _ in 0..nested_cnt {
                    let noff = cur.abs_offset();
                    let naid = cur.read_varint("symbol ref nested element")?;
                    let (nested, _nested_cost) =
                        self.resolve_attr_value_with_cost(naid, noff, depth + 1)?;
                    if let Some(s) = nested.as_str() {
                        let add_bytes = 3usize.checked_add(s.len()).ok_or_else(|| {
                            BytecodeError::MemoryBudgetExceeded {
                                offset: noff,
                                version: self.version,
                                message: format!(
                                    "expanded attribute/type byte estimate overflows budget \
                                     ({MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
                                ),
                            }
                        })?;
                        self.charge_expansion(0, add_bytes, noff)?;
                        total = self.add_cost(
                            total,
                            ExpansionCost {
                                nodes: 0,
                                bytes: add_bytes,
                            },
                            noff,
                        )?;
                        full.push_str("::@");
                        full.push_str(s);
                    }
                }
                Ok((ResolvedAttr::Attr(Attribute::SymbolRef(full)), total))
            }
            builtin_attr::TYPE => {
                let off = cur.abs_offset();
                let tid = cur.read_varint("type attr value")?;
                let (ty, ty_cost) = self.resolve_type_with_cost(tid, off, depth + 1)?;
                let self_cost = ExpansionCost::single_attr(0);
                self.charge_expansion(self_cost.nodes, self_cost.bytes, code_off)?;
                let total = self.add_cost(self_cost, ty_cost, off)?;
                Ok((ResolvedAttr::Attr(Attribute::Type(ty)), total))
            }
            builtin_attr::UNIT => {
                let cost = ExpansionCost::single_attr(0);
                self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                Ok((ResolvedAttr::Attr(Attribute::Bool(true)), cost))
            }
            builtin_attr::INTEGER => {
                let off = cur.abs_offset();
                let tid = cur.read_varint("integer attr type")?;
                let ty = self.resolve_type(tid, off, depth + 1)?;
                let bit_width = match &ty {
                    Type::Scalar(dt) => dt.bit_width(),
                    _ => 64,
                };
                let val_i64 =
                    if bit_width <= 8 {
                        i64::from(cur.read_u8("integer attr byte")? as i8)
                    } else if bit_width <= 64 {
                        cur.read_signed_varint("integer attr value")?
                    } else {
                        let num_words = usize::try_from(cur.read_varint("apint word count")?)
                            .map_err(|_| BytecodeError::InvalidIr {
                                offset: cur.abs_offset(),
                                version: self.version,
                                message: "APInt word count out of range".to_string(),
                            })?;
                        let mut low = 0i64;
                        for w in 0..num_words {
                            let word = cur.read_signed_varint("apint word")?;
                            if w == 0 {
                                low = word;
                            }
                        }
                        low
                    };
                let cost = ExpansionCost::single_attr(0);
                self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                if matches!(ty, Type::Scalar(DType::I1)) {
                    Ok((ResolvedAttr::Attr(Attribute::Bool(val_i64 != 0)), cost))
                } else {
                    Ok((ResolvedAttr::Attr(Attribute::Int(val_i64)), cost))
                }
            }
            builtin_attr::FLOAT => {
                let off = cur.abs_offset();
                let tid = cur.read_varint("float attr type")?;
                let ty = self.resolve_type(tid, off, depth + 1)?;
                let val = match ty {
                    Type::Scalar(DType::F64) => {
                        let bits = cur.read_signed_varint("f64 attr bits")? as u64;
                        f64::from_bits(bits)
                    }
                    Type::Scalar(DType::F32) => {
                        let bits = cur.read_signed_varint("f32 attr bits")? as u32;
                        f64::from(f32::from_bits(bits))
                    }
                    Type::Scalar(DType::F16) => {
                        let bits = cur.read_signed_varint("f16 attr bits")? as u16;
                        f64::from(f16_bits_to_f32(bits))
                    }
                    Type::Scalar(DType::BF16) => {
                        let bits = cur.read_signed_varint("bf16 attr bits")? as u16;
                        f64::from(bf16_bits_to_f32(bits))
                    }
                    Type::Scalar(DType::F8E4M3FN) => {
                        let bits = cur.read_u8("f8E4M3FN attr bits")?;
                        f64::from(f8e4m3fn_bits_to_f32(bits))
                    }
                    Type::Scalar(DType::F8E5M2) => {
                        let bits = cur.read_u8("f8E5M2 attr bits")?;
                        f64::from(f8e5m2_bits_to_f32(bits))
                    }
                    _ => {
                        let bits = cur.read_signed_varint("float attr bits")? as u64;
                        f64::from_bits(bits)
                    }
                };
                let cost = ExpansionCost::single_attr(0);
                self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                Ok((ResolvedAttr::Attr(Attribute::Float(val)), cost))
            }
            builtin_attr::UNKNOWN_LOC => {
                let cost = ExpansionCost::single_loc(0);
                self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                Ok((ResolvedAttr::Loc(Location::Unknown), cost))
            }
            builtin_attr::NAME_LOC => {
                let off = cur.abs_offset();
                let sidx = cur.read_varint("name loc string")?;
                let name_len = self.get_string(sidx, off)?.len();
                let cost = ExpansionCost::single_loc(name_len);
                self.charge_expansion(cost.nodes, cost.bytes, off)?;
                let name = self.get_string(sidx, off)?.to_string();
                let _child = cur.read_varint("name loc child")?;
                Ok((ResolvedAttr::Loc(Location::Named(name)), cost))
            }
            builtin_attr::FILE_LINE_COL_LOC => {
                let off = cur.abs_offset();
                let fidx = cur.read_varint("file loc filename")?;
                let file_len = self.get_string(fidx, off)?.len();
                let cost = ExpansionCost::single_loc(file_len);
                self.charge_expansion(cost.nodes, cost.bytes, off)?;
                let file = self.get_string(fidx, off)?.to_string();
                let line = cur.read_varint("file loc line")? as u32;
                let col = cur.read_varint("file loc col")? as u32;
                Ok((
                    ResolvedAttr::Loc(Location::FileLineCol { file, line, col }),
                    cost,
                ))
            }
            builtin_attr::FILE_LINE_COL_RANGE => {
                let off = cur.abs_offset();
                let fidx = cur.read_varint("file range loc filename")?;
                let file_len = self.get_string(fidx, off)?.len();
                let cost = ExpansionCost::single_loc(file_len);
                self.charge_expansion(cost.nodes, cost.bytes, off)?;
                let file = self.get_string(fidx, off)?.to_string();
                let line = cur.read_varint("file range loc start line")? as u32;
                let col = cur.read_varint("file range loc start col")? as u32;
                if !cur.is_eof() {
                    let _ = cur.read_varint("file range loc end line");
                }
                if !cur.is_eof() {
                    let _ = cur.read_varint("file range loc end col");
                }
                Ok((
                    ResolvedAttr::Loc(Location::FileLineCol { file, line, col }),
                    cost,
                ))
            }
            builtin_attr::CALL_SITE_LOC => {
                let off = cur.abs_offset();
                let callee_id = cur.read_varint("callsite loc callee")?;
                let _caller_id = cur.read_varint("callsite loc caller")?;
                let loc = self.resolve_location(callee_id, off, depth + 1)?;
                let resolved = ResolvedAttr::Loc(loc);
                let cost = estimate_resolved_attr_cost(&resolved, code_off, self.version)?;
                Ok((resolved, cost))
            }
            builtin_attr::FUSED_LOC | builtin_attr::FUSED_LOC_WITH_METADATA => {
                let count = usize::try_from(cur.read_varint("fused loc count")?).map_err(|_| {
                    BytecodeError::InvalidIr {
                        offset: cur.abs_offset(),
                        version: self.version,
                        message: "fused loc count out of range".to_string(),
                    }
                })?;
                let mut first = Location::Unknown;
                for i in 0..count {
                    let off = cur.abs_offset();
                    let lid = cur.read_varint("fused loc item")?;
                    let loc = self.resolve_location(lid, off, depth + 1)?;
                    if i == 0 {
                        first = loc;
                    }
                }
                if code == builtin_attr::FUSED_LOC_WITH_METADATA {
                    let _meta = cur.read_varint("fused loc metadata")?;
                }
                let resolved = ResolvedAttr::Loc(first);
                let cost = estimate_resolved_attr_cost(&resolved, code_off, self.version)?;
                if count == 0 {
                    self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                }
                Ok((resolved, cost))
            }
            builtin_attr::DENSE_RESOURCE_ELEMENTS => {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("dense resource tensor type")?;
                let ty = self.resolve_type(tid, toff, depth + 1)?;
                let tensor_ty = match ty {
                    Type::Tensor(t) => t,
                    other => {
                        return Err(BytecodeError::InvalidIr {
                            offset: toff,
                            version: self.version,
                            message: format!(
                                "dense_resource attribute requires tensor type, found `{other}`"
                            ),
                        });
                    }
                };
                self.validate_tensor_element_limit(&tensor_ty, toff)?;
                let hoff = cur.abs_offset();
                let handle_u64 = cur.read_varint("dense resource handle")?;
                let handle =
                    usize::try_from(handle_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
                        offset: hoff,
                        version: self.version,
                        kind: "dialect resource",
                        index: handle_u64,
                        count: self.dialect_resources.len(),
                    })?;
                let res =
                    self.dialect_resources
                        .get(handle)
                        .ok_or(BytecodeError::IndexOutOfBounds {
                            offset: hoff,
                            version: self.version,
                            kind: "dialect resource",
                            index: handle_u64,
                            count: self.dialect_resources.len(),
                        })?;
                let key = res.key.clone();
                if let Some(blob) = res.blob
                    && !self.loaded_resource_blobs.contains_key(&key)
                {
                    let new_total = self
                        .loaded_resource_bytes
                        .checked_add(blob.len())
                        .ok_or_else(|| BytecodeError::MemoryBudgetExceeded {
                            offset: hoff,
                            version: self.version,
                            message: format!(
                                "resource `{key}` size overflows memory budget ({} bytes)",
                                self.max_tensor_store_bytes
                            ),
                        })?;
                    if new_total > self.max_tensor_store_bytes {
                        return Err(BytecodeError::MemoryBudgetExceeded {
                            offset: hoff,
                            version: self.version,
                            message: format!(
                                "resource `{key}` ({} bytes) exceeds TensorStore memory budget \
                                 ({} bytes)",
                                blob.len(),
                                self.max_tensor_store_bytes
                            ),
                        });
                    }
                    self.loaded_resource_bytes = new_total;
                    self.loaded_resource_blobs
                        .insert(key.clone(), (tensor_ty.clone(), blob));
                }
                let resolved = ResolvedAttr::Attr(Attribute::TensorRef { key, ty: tensor_ty });
                let cost = estimate_resolved_attr_cost(&resolved, code_off, self.version)?;
                self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                Ok((resolved, cost))
            }
            builtin_attr::DENSE_ARRAY => {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("dense array element type")?;
                let elem_ty = self.resolve_type(tid, toff, depth + 1)?;
                let size_u64 = cur.read_varint("dense array size")?;
                let count = usize::try_from(size_u64).map_err(|_| BytecodeError::InvalidIr {
                    offset: cur.abs_offset(),
                    version: self.version,
                    message: format!("dense array size {size_u64} out of range"),
                })?;
                let blob_len_u64 = cur.read_varint("dense array blob length")?;
                let blob_len =
                    usize::try_from(blob_len_u64).map_err(|_| BytecodeError::InvalidIr {
                        offset: cur.abs_offset(),
                        version: self.version,
                        message: format!("dense array blob length {blob_len_u64} out of range"),
                    })?;
                let blob = cur.read_bytes(blob_len, "dense array payload")?;
                let attr = decode_dense_array_blob(&elem_ty, count, blob, toff, self.version)?;
                let resolved = ResolvedAttr::Attr(attr);
                let cost = estimate_resolved_attr_cost(&resolved, code_off, self.version)?;
                self.charge_expansion(cost.nodes, cost.bytes, code_off)?;
                Ok((resolved, cost))
            }
            builtin_attr::DENSE_INT_OR_FP_ELEMENTS => {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("dense elements tensor type")?;
                let ty = self.resolve_type(tid, toff, depth + 1)?;
                let tensor_ty = match ty {
                    Type::Tensor(t) => t,
                    other => {
                        return Err(BytecodeError::InvalidIr {
                            offset: toff,
                            version: self.version,
                            message: format!(
                                "dense elements attribute requires tensor type, found `{other}`"
                            ),
                        });
                    }
                };
                self.validate_tensor_element_limit(&tensor_ty, toff)?;
                let blob_len_u64 = cur.read_varint("dense elements blob length")?;
                let blob_len =
                    usize::try_from(blob_len_u64).map_err(|_| BytecodeError::InvalidIr {
                        offset: cur.abs_offset(),
                        version: self.version,
                        message: format!("dense elements blob length {blob_len_u64} out of range"),
                    })?;
                let blob = cur.read_bytes(blob_len, "dense elements payload")?;
                let raw_literal = decode_dense_elements_blob(&tensor_ty, blob, toff, self.version)?;
                let ty_bytes =
                    estimate_tensor_type_extra_bytes(&tensor_ty, code_off, self.version)?;
                let decode_bytes = ty_bytes
                    .checked_add(raw_literal.len())
                    .ok_or_else(|| cost_overflow_err(code_off, self.version))?;
                let decode_cost = ExpansionCost::single_attr(decode_bytes);
                self.charge_expansion(decode_cost.nodes, decode_cost.bytes, code_off)?;
                // `raw_literal` is stored in `Arc<str>`, so cache hits do not copy its bytes.
                let clone_cost = ExpansionCost::single_attr(ty_bytes);
                let resolved = ResolvedAttr::Attr(Attribute::DenseElements {
                    ty: tensor_ty,
                    raw_literal: Arc::from(raw_literal),
                });
                Ok((resolved, clone_cost))
            }
            builtin_attr::DENSE_STRING_ELEMENTS => {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("dense string elements type")?;
                let ty = self.resolve_type(tid, toff, depth + 1)?;
                let is_splat = cur.read_varint("dense string is_splat")? != 0;
                let first_idx = cur.read_varint("dense string element")?;
                let first = self.get_string(first_idx, toff)?.to_string();
                if !is_splat {
                    while !cur.is_eof() {
                        let _ = cur.read_varint("dense string element")?;
                    }
                }
                let resolved = match ty {
                    Type::Tensor(tensor_ty) => ResolvedAttr::Attr(Attribute::DenseElements {
                        ty: tensor_ty,
                        raw_literal: Arc::from(format!("\"{}\"", first.escape_default())),
                    }),
                    _ => ResolvedAttr::Attr(Attribute::String(first)),
                };
                let decode_cost = estimate_resolved_attr_cost(&resolved, code_off, self.version)?;
                self.charge_expansion(decode_cost.nodes, decode_cost.bytes, code_off)?;
                let clone_cost =
                    estimate_resolved_attr_clone_cost(&resolved, code_off, self.version)?;
                Ok((resolved, clone_cost))
            }
            builtin_attr::DISTINCT => {
                let off = cur.abs_offset();
                let inner_id = cur.read_varint("distinct referenced attr")?;
                let (resolved, inner_cost) =
                    self.resolve_attr_with_cost(inner_id, off, depth + 1)?;
                let self_cost = ExpansionCost { nodes: 1, bytes: 0 };
                self.charge_expansion(self_cost.nodes, self_cost.bytes, code_off)?;
                let total = self.add_cost(self_cost, inner_cost, off)?;
                Ok((resolved, total))
            }
            other => Err(BytecodeError::UnsupportedDialectEncoding {
                offset: code_off,
                version: self.version,
                dialect: "builtin".to_string(),
                code: other,
                kind: "attribute",
            }),
        }
    }

    fn decode_stablehlo_attr(
        &self,
        code: u64,
        code_off: usize,
        stablehlo_version: Option<(u64, u64, u64)>,
        cur: &mut Cursor<'a>,
    ) -> Result<ResolvedAttr, BytecodeError> {
        let has_batching_dims = stablehlo_version.is_none_or(|(maj, min, _)| (maj, min) >= (1, 1));
        match code {
            stablehlo_attr::DOT_DIMENSION_NUMBERS => {
                let lhs_b = read_signed_varint_vec(cur, "lhs_batching_dimensions")?;
                let rhs_b = read_signed_varint_vec(cur, "rhs_batching_dimensions")?;
                let lhs_c = read_signed_varint_vec(cur, "lhs_contracting_dimensions")?;
                let rhs_c = read_signed_varint_vec(cur, "rhs_contracting_dimensions")?;
                let mut map = IndexMap::new();
                map.insert(
                    "lhs_batching_dimensions".to_string(),
                    Attribute::DenseIntArray(lhs_b),
                );
                map.insert(
                    "rhs_batching_dimensions".to_string(),
                    Attribute::DenseIntArray(rhs_b),
                );
                map.insert(
                    "lhs_contracting_dimensions".to_string(),
                    Attribute::DenseIntArray(lhs_c),
                );
                map.insert(
                    "rhs_contracting_dimensions".to_string(),
                    Attribute::DenseIntArray(rhs_c),
                );
                Ok(ResolvedAttr::Attr(Attribute::Dictionary(map)))
            }
            stablehlo_attr::CONV_DIMENSION_NUMBERS => {
                let in_b = cur.read_signed_varint("input_batch_dimension")?;
                let in_f = cur.read_signed_varint("input_feature_dimension")?;
                let in_s = read_signed_varint_vec(cur, "input_spatial_dimensions")?;
                let k_in = cur.read_signed_varint("kernel_input_feature_dimension")?;
                let k_out = cur.read_signed_varint("kernel_output_feature_dimension")?;
                let k_s = read_signed_varint_vec(cur, "kernel_spatial_dimensions")?;
                let out_b = cur.read_signed_varint("output_batch_dimension")?;
                let out_f = cur.read_signed_varint("output_feature_dimension")?;
                let out_s = read_signed_varint_vec(cur, "output_spatial_dimensions")?;
                let mut map = IndexMap::new();
                map.insert("input_batch_dimension".to_string(), Attribute::Int(in_b));
                map.insert("input_feature_dimension".to_string(), Attribute::Int(in_f));
                map.insert(
                    "input_spatial_dimensions".to_string(),
                    Attribute::DenseIntArray(in_s),
                );
                map.insert(
                    "kernel_input_feature_dimension".to_string(),
                    Attribute::Int(k_in),
                );
                map.insert(
                    "kernel_output_feature_dimension".to_string(),
                    Attribute::Int(k_out),
                );
                map.insert(
                    "kernel_spatial_dimensions".to_string(),
                    Attribute::DenseIntArray(k_s),
                );
                map.insert("output_batch_dimension".to_string(), Attribute::Int(out_b));
                map.insert(
                    "output_feature_dimension".to_string(),
                    Attribute::Int(out_f),
                );
                map.insert(
                    "output_spatial_dimensions".to_string(),
                    Attribute::DenseIntArray(out_s),
                );
                Ok(ResolvedAttr::Attr(Attribute::Dictionary(map)))
            }
            stablehlo_attr::SCATTER_DIMENSION_NUMBERS => {
                let update_win = read_signed_varint_vec(cur, "update_window_dims")?;
                let inserted_win = read_signed_varint_vec(cur, "inserted_window_dims")?;
                let (in_batch, idx_batch) = if has_batching_dims {
                    (
                        read_signed_varint_vec(cur, "input_batching_dims")?,
                        read_signed_varint_vec(cur, "scatter_indices_batching_dims")?,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let dims_to_op = read_signed_varint_vec(cur, "scatter_dims_to_operand_dims")?;
                let idx_vec_dim = cur.read_signed_varint("index_vector_dim")?;
                let mut map = IndexMap::new();
                map.insert(
                    "update_window_dims".to_string(),
                    Attribute::DenseIntArray(update_win),
                );
                map.insert(
                    "inserted_window_dims".to_string(),
                    Attribute::DenseIntArray(inserted_win),
                );
                if !in_batch.is_empty() {
                    map.insert(
                        "input_batching_dims".to_string(),
                        Attribute::DenseIntArray(in_batch),
                    );
                }
                if !idx_batch.is_empty() {
                    map.insert(
                        "scatter_indices_batching_dims".to_string(),
                        Attribute::DenseIntArray(idx_batch),
                    );
                }
                map.insert(
                    "scatter_dims_to_operand_dims".to_string(),
                    Attribute::DenseIntArray(dims_to_op),
                );
                map.insert("index_vector_dim".to_string(), Attribute::Int(idx_vec_dim));
                Ok(ResolvedAttr::Attr(Attribute::Dictionary(map)))
            }
            stablehlo_attr::GATHER_DIMENSION_NUMBERS => {
                let offset_dims = read_signed_varint_vec(cur, "offset_dims")?;
                let collapsed = read_signed_varint_vec(cur, "collapsed_slice_dims")?;
                let (op_batch, start_batch) = if has_batching_dims {
                    (
                        read_signed_varint_vec(cur, "operand_batching_dims")?,
                        read_signed_varint_vec(cur, "start_indices_batching_dims")?,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let start_map = read_signed_varint_vec(cur, "start_index_map")?;
                let idx_vec_dim = cur.read_signed_varint("index_vector_dim")?;
                let mut map = IndexMap::new();
                map.insert(
                    "offset_dims".to_string(),
                    Attribute::DenseIntArray(offset_dims),
                );
                map.insert(
                    "collapsed_slice_dims".to_string(),
                    Attribute::DenseIntArray(collapsed),
                );
                if !op_batch.is_empty() {
                    map.insert(
                        "operand_batching_dims".to_string(),
                        Attribute::DenseIntArray(op_batch),
                    );
                }
                if !start_batch.is_empty() {
                    map.insert(
                        "start_indices_batching_dims".to_string(),
                        Attribute::DenseIntArray(start_batch),
                    );
                }
                map.insert(
                    "start_index_map".to_string(),
                    Attribute::DenseIntArray(start_map),
                );
                map.insert("index_vector_dim".to_string(), Attribute::Int(idx_vec_dim));
                Ok(ResolvedAttr::Attr(Attribute::Dictionary(map)))
            }
            stablehlo_attr::COMPARISON_DIRECTION => {
                let val = cur.read_varint("comparison_direction")?;
                let s = match val {
                    0 => "EQ",
                    1 => "NE",
                    2 => "GE",
                    3 => "GT",
                    4 => "LE",
                    5 => "LT",
                    _ => "EQ",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::COMPARISON_TYPE => {
                let val = cur.read_varint("comparison_type")?;
                let s = match val {
                    0 => "NOTYPE",
                    1 => "FLOAT",
                    2 => "TOTALORDER",
                    3 => "SIGNED",
                    4 => "UNSIGNED",
                    _ => "NOTYPE",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::PRECISION => {
                let val = cur.read_varint("precision")?;
                let s = match val {
                    0 => "DEFAULT",
                    1 => "HIGH",
                    2 => "HIGHEST",
                    3 => "PACKED_NIBBLE",
                    _ => "DEFAULT",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::FFT_TYPE => {
                let val = cur.read_varint("fft_type")?;
                let s = match val {
                    0 => "FFT",
                    1 => "IFFT",
                    2 => "RFFT",
                    3 => "IRFFT",
                    _ => "FFT",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::TRANSPOSE => {
                let val = cur.read_varint("transpose")?;
                let s = match val {
                    0 => "TRANSPOSE_INVALID",
                    1 => "NO_TRANSPOSE",
                    2 => "TRANSPOSE",
                    3 => "ADJOINT",
                    _ => "NO_TRANSPOSE",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::CHANNEL_HANDLE => {
                let handle = cur.read_signed_varint("channel handle")?;
                let ty = cur.read_signed_varint("channel type")?;
                Ok(ResolvedAttr::Attr(Attribute::Opaque(format!(
                    "#stablehlo.channel_handle<handle = {handle}, type = {ty}>"
                ))))
            }
            stablehlo_attr::TYPE_EXTENSIONS => {
                let bounds = read_signed_varint_vec(cur, "type extensions bounds")?;
                let parts: Vec<String> = bounds.iter().map(i64::to_string).collect();
                Ok(ResolvedAttr::Attr(Attribute::Opaque(format!(
                    "#stablehlo.bounds<{}>",
                    parts.join(", ")
                ))))
            }
            stablehlo_attr::RNG_DISTRIBUTION => {
                let val = cur.read_varint("rng_distribution")?;
                let s = match val {
                    1 => "UNIFORM",
                    2 => "NORMAL",
                    _ => "UNIFORM",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::RNG_ALGORITHM => {
                let val = cur.read_varint("rng_algorithm")?;
                let s = match val {
                    0 => "DEFAULT",
                    1 => "THREE_FRY",
                    2 => "PHILOX",
                    _ => "DEFAULT",
                };
                Ok(ResolvedAttr::Attr(Attribute::String(s.to_string())))
            }
            stablehlo_attr::OUTPUT_OPERAND_ALIAS => {
                let out_idx = read_signed_varint_vec(cur, "output_tuple_indices")?;
                let op_idx = cur.read_signed_varint("operand_index")?;
                let op_tup = read_signed_varint_vec(cur, "operand_tuple_indices")?;
                Ok(ResolvedAttr::Attr(Attribute::Opaque(format!(
                    "#stablehlo.output_operand_alias<output_tuple_indices = {out_idx:?}, \
                     operand_index = {op_idx}, operand_tuple_indices = {op_tup:?}>"
                ))))
            }
            stablehlo_attr::CUSTOM_CALL_API_VERSION => {
                let val = cur.read_varint("custom_call_api_version")?;
                Ok(ResolvedAttr::Attr(Attribute::Int(val as i64)))
            }
            other => Err(BytecodeError::UnsupportedDialectEncoding {
                offset: code_off,
                version: self.version,
                dialect: "stablehlo".to_string(),
                code: other,
                kind: "attribute",
            }),
        }
    }

    fn validate_tensor_element_limit(
        &self,
        ty: &TensorType,
        offset: usize,
    ) -> Result<(), BytecodeError> {
        if ty.rank() > TensorType::MAX_TENSOR_RANK {
            return Err(BytecodeError::InvalidIr {
                offset,
                version: self.version,
                message: format!(
                    "tensor rank {} exceeds MAX_TENSOR_RANK ({})",
                    ty.rank(),
                    TensorType::MAX_TENSOR_RANK
                ),
            });
        }
        let limit = TensorType::max_tensor_elements();
        if let Some(elems) = ty.num_elements() {
            if elems > limit {
                return Err(BytecodeError::TensorElementLimitExceeded {
                    offset,
                    version: self.version,
                    elements: elems,
                    limit,
                });
            }
        } else if ty.shape.iter().all(|d| matches!(d, Dim::Static(_))) {
            // Static shape overflowed i64 multiplication.
            return Err(BytecodeError::TensorElementLimitExceeded {
                offset,
                version: self.version,
                elements: i64::MAX,
                limit,
            });
        }
        Ok(())
    }

    fn parse_ir_section(
        &mut self,
        sec: SectionSlice<'a>,
        module: &mut Module,
    ) -> Result<(), BytecodeError> {
        let mut cur = Cursor::new(sec.data, sec.base_offset, Some(self.version));
        let mut values = Vec::new();
        let root_blk = module.body_block();
        self.parse_top_level_op(&mut cur, module, root_blk, &mut values)
    }

    fn parse_top_level_op(
        &mut self,
        cur: &mut Cursor<'a>,
        module: &mut Module,
        root_blk: BlockId,
        values: &mut Vec<ValueId>,
    ) -> Result<(), BytecodeError> {
        let op_off = cur.abs_offset();
        let op_name_id = cur.read_varint("top-level op name id")?;
        let op_entry = self.get_op_name(op_name_id, op_off)?;
        let is_builtin_module = op_entry.dialect == "builtin" && op_entry.name == "module";

        if !is_builtin_module {
            // Rewind cursor to re-parse as a regular operation inside root_blk.
            cur.pos = op_off - cur.base_offset;
            self.parse_operation(cur, module, root_blk, values, 0)?;
            return Ok(());
        }

        let mask = cur.read_u8("module op mask")?;
        let loc_off = cur.abs_offset();
        let loc_id = cur.read_varint("module location")?;
        let _loc = self.resolve_location(loc_id, loc_off, 0)?;

        let mut attrs = IndexMap::new();
        if (mask & op_mask::HAS_ATTRS) != 0 {
            let aoff = cur.abs_offset();
            let aid = cur.read_varint("module attributes")?;
            if let Attribute::Dictionary(map) = self.resolve_attr_value(aid, aoff, 0)? {
                attrs = map;
            }
        }
        if (mask & op_mask::HAS_PROPERTIES) != 0 {
            let poff = cur.abs_offset();
            let pid = cur.read_varint("module properties")?;
            self.merge_properties(pid, poff, &mut attrs)?;
        }
        if let Some(sym) = attrs.get("sym_name").and_then(|a| a.as_str()) {
            module.name = Some(sym.to_string());
        }

        if (mask & op_mask::HAS_RESULTS) != 0 {
            let n = cur.read_varint("module result count")?;
            for _ in 0..n {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("module result type")?;
                let _ = self.resolve_type(tid, toff, 0)?;
            }
        }
        if (mask & op_mask::HAS_OPERANDS) != 0 {
            let n = cur.read_varint("module operand count")?;
            for _ in 0..n {
                let _ = cur.read_varint("module operand")?;
            }
        }
        if (mask & op_mask::HAS_SUCCESSORS) != 0 {
            let n = cur.read_varint("module successor count")?;
            for _ in 0..n {
                let _ = cur.read_varint("module successor")?;
            }
        }
        if (mask & op_mask::HAS_USE_LIST_ORDERS) != 0 {
            skip_use_list_orders(cur)?;
        }
        if (mask & op_mask::HAS_INLINE_REGIONS) != 0 {
            let reg_off = cur.abs_offset();
            let raw = cur.read_varint("module region count")?;
            let is_isolated = (raw & 1) != 0;
            let num_regions = usize::try_from(raw >> 1).map_err(|_| BytecodeError::InvalidIr {
                offset: reg_off,
                version: self.version,
                message: "module region count out of range".to_string(),
            })?;
            if num_regions == 0 {
                return Ok(());
            }
            if is_isolated && self.version >= 1 {
                let (sec_id, sec_slice) = cur.read_section()?;
                if sec_id != SectionId::Ir {
                    return Err(BytecodeError::InvalidSection {
                        offset: sec_slice.base_offset,
                        version: self.version,
                        section_id: sec_id as u8,
                        message: "expected nested IR section for isolated module region"
                            .to_string(),
                    });
                }
                let mut inner =
                    Cursor::new(sec_slice.data, sec_slice.base_offset, Some(self.version));
                let mut inner_vals = Vec::new();
                self.parse_region_into_existing_block(
                    &mut inner,
                    module,
                    root_blk,
                    &mut inner_vals,
                    1,
                )?;
            } else {
                let mut inner_vals = Vec::new();
                self.parse_region_into_existing_block(cur, module, root_blk, &mut inner_vals, 1)?;
            }
        }
        Ok(())
    }

    fn parse_region_into_existing_block(
        &mut self,
        cur: &mut Cursor<'a>,
        module: &mut Module,
        target_blk: BlockId,
        values: &mut Vec<ValueId>,
        depth: usize,
    ) -> Result<(), BytecodeError> {
        if depth > MAX_REGION_NESTING_DEPTH {
            return Err(BytecodeError::NestingDepthExceeded {
                offset: cur.abs_offset(),
                version: self.version,
                max_depth: MAX_REGION_NESTING_DEPTH,
            });
        }
        let num_blocks = usize::try_from(cur.read_varint("region block count")?).map_err(|_| {
            BytecodeError::InvalidIr {
                offset: cur.abs_offset(),
                version: self.version,
                message: "region block count out of range".to_string(),
            }
        })?;
        if num_blocks == 0 {
            return Ok(());
        }
        if num_blocks > cur.remaining() {
            return Err(BytecodeError::InvalidIr {
                offset: cur.abs_offset(),
                version: self.version,
                message: format!(
                    "region block count {num_blocks} exceeds remaining {} bytes",
                    cur.remaining()
                ),
            });
        }
        let _num_values = cur.read_varint("region value count")?;
        for b_idx in 0..num_blocks {
            let blk_id = if b_idx == 0 {
                target_blk
            } else {
                let b = module.create_block(Some(format!("bb{b_idx}")));
                module.regions[module.root_region].blocks.push(b);
                b
            };
            self.parse_block_contents(cur, module, blk_id, values, depth)?;
        }
        Ok(())
    }

    fn parse_region(
        &mut self,
        cur: &mut Cursor<'a>,
        module: &mut Module,
        values: &mut Vec<ValueId>,
        depth: usize,
    ) -> Result<RegionId, BytecodeError> {
        if depth > MAX_REGION_NESTING_DEPTH {
            return Err(BytecodeError::NestingDepthExceeded {
                offset: cur.abs_offset(),
                version: self.version,
                max_depth: MAX_REGION_NESTING_DEPTH,
            });
        }
        let num_blocks = usize::try_from(cur.read_varint("region block count")?).map_err(|_| {
            BytecodeError::InvalidIr {
                offset: cur.abs_offset(),
                version: self.version,
                message: "region block count out of range".to_string(),
            }
        })?;
        if num_blocks == 0 {
            return Ok(module.create_region(Vec::new()));
        }
        if num_blocks > cur.remaining() {
            return Err(BytecodeError::InvalidIr {
                offset: cur.abs_offset(),
                version: self.version,
                message: format!(
                    "region block count {num_blocks} exceeds remaining {} bytes",
                    cur.remaining()
                ),
            });
        }
        let _num_values = cur.read_varint("region value count")?;
        let mut block_ids = Vec::with_capacity(num_blocks.min(MAX_PREALLOC_CAPACITY));
        for b_idx in 0..num_blocks {
            let label = (num_blocks > 1).then(|| format!("bb{b_idx}"));
            block_ids.push(module.create_block(label));
        }
        for &blk_id in &block_ids {
            self.parse_block_contents(cur, module, blk_id, values, depth)?;
        }
        Ok(module.create_region(block_ids))
    }

    fn parse_block_contents(
        &mut self,
        cur: &mut Cursor<'a>,
        module: &mut Module,
        blk_id: BlockId,
        values: &mut Vec<ValueId>,
        depth: usize,
    ) -> Result<(), BytecodeError> {
        let header = cur.read_varint("block op count and args flag")?;
        let has_args = (header & 1) != 0;
        let num_ops = usize::try_from(header >> 1).map_err(|_| BytecodeError::InvalidIr {
            offset: cur.abs_offset(),
            version: self.version,
            message: "block operation count out of range".to_string(),
        })?;
        if has_args {
            let num_args = usize::try_from(cur.read_varint("block arg count")?).map_err(|_| {
                BytecodeError::InvalidIr {
                    offset: cur.abs_offset(),
                    version: self.version,
                    message: "block argument count out of range".to_string(),
                }
            })?;
            for i in 0..num_args {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("block arg type")?;
                let ty = self.resolve_type(tid, toff, 0)?;
                let loff = cur.abs_offset();
                let lid = cur.read_varint("block arg location")?;
                let _loc = self.resolve_location(lid, loff, 0)?;
                let val_id = module.add_block_argument(blk_id, Some(format!("arg{i}")), ty);
                values.push(val_id);
            }
        }
        for _ in 0..num_ops {
            self.parse_operation(cur, module, blk_id, values, depth)?;
        }
        Ok(())
    }

    fn parse_operation(
        &mut self,
        cur: &mut Cursor<'a>,
        module: &mut Module,
        parent_blk: BlockId,
        values: &mut Vec<ValueId>,
        depth: usize,
    ) -> Result<(), BytecodeError> {
        let op_off = cur.abs_offset();
        let op_name_id = cur.read_varint("op name id")?;
        let op_entry = self.get_op_name(op_name_id, op_off)?;
        let op_name = OpName::new(op_entry.dialect, op_entry.name);

        let mask = cur.read_u8("op encoding mask")?;
        let loc_off = cur.abs_offset();
        let loc_id = cur.read_varint("op location")?;
        let location = self.resolve_location(loc_id, loc_off, 0)?;

        let mut attributes = IndexMap::new();
        if (mask & op_mask::HAS_ATTRS) != 0 {
            let aoff = cur.abs_offset();
            let aid = cur.read_varint("op attributes")?;
            if let Attribute::Dictionary(map) = self.resolve_attr_value(aid, aoff, 0)? {
                attributes = map;
            }
        }
        if (mask & op_mask::HAS_PROPERTIES) != 0 {
            let poff = cur.abs_offset();
            let pid = cur.read_varint("op properties")?;
            self.merge_properties(pid, poff, &mut attributes)?;
        }

        // Normalize StableHLO dot_dimension_numbers dictionary into flat attributes when absent.
        if op_name.dialect == "stablehlo"
            && op_name.name == "dot_general"
            && let Some(Attribute::Dictionary(dot_dims)) =
                attributes.get("dot_dimension_numbers").cloned()
        {
            for (k, v) in dot_dims {
                attributes.entry(k).or_insert(v);
            }
        }

        let mut result_specs: Vec<(Option<String>, Type)> = Vec::new();
        if (mask & op_mask::HAS_RESULTS) != 0 {
            let num_res = usize::try_from(cur.read_varint("op result count")?).map_err(|_| {
                BytecodeError::InvalidIr {
                    offset: cur.abs_offset(),
                    version: self.version,
                    message: "op result count out of range".to_string(),
                }
            })?;
            result_specs.reserve(num_res.min(MAX_PREALLOC_CAPACITY));
            for _ in 0..num_res {
                let toff = cur.abs_offset();
                let tid = cur.read_varint("op result type")?;
                let ty = self.resolve_type(tid, toff, 0)?;
                result_specs.push((None, ty));
            }
        }

        let mut operands: SmallVec<[ValueId; 4]> = SmallVec::new();
        if (mask & op_mask::HAS_OPERANDS) != 0 {
            let num_ops = usize::try_from(cur.read_varint("op operand count")?).map_err(|_| {
                BytecodeError::InvalidIr {
                    offset: cur.abs_offset(),
                    version: self.version,
                    message: "op operand count out of range".to_string(),
                }
            })?;
            operands.reserve(num_ops.min(MAX_PREALLOC_CAPACITY));
            for _ in 0..num_ops {
                let voff = cur.abs_offset();
                let vid_u64 = cur.read_varint("op operand value id")?;
                let vid =
                    usize::try_from(vid_u64).map_err(|_| BytecodeError::IndexOutOfBounds {
                        offset: voff,
                        version: self.version,
                        kind: "SSA value",
                        index: vid_u64,
                        count: values.len(),
                    })?;
                let val_id = *values.get(vid).ok_or(BytecodeError::IndexOutOfBounds {
                    offset: voff,
                    version: self.version,
                    kind: "SSA value",
                    index: vid_u64,
                    count: values.len(),
                })?;
                operands.push(val_id);
            }
        }

        if (mask & op_mask::HAS_SUCCESSORS) != 0 {
            let num_succ = cur.read_varint("op successor count")?;
            for _ in 0..num_succ {
                let _ = cur.read_varint("op successor block id")?;
            }
        }

        if (mask & op_mask::HAS_USE_LIST_ORDERS) != 0 {
            skip_use_list_orders(cur)?;
        }

        let op_id = module.add_operation(
            parent_blk,
            OpDesc {
                operands,
                result_types: result_specs,
                attributes,
                custom_syntax: false,
                location,
                ..OpDesc::new(op_name)
            },
        );
        for &res_val in &module.ops[op_id].results {
            values.push(res_val);
        }

        if (mask & op_mask::HAS_INLINE_REGIONS) != 0 {
            let reg_off = cur.abs_offset();
            let raw = cur.read_varint("op region count and isolated flag")?;
            let is_isolated = (raw & 1) != 0;
            let num_regions = usize::try_from(raw >> 1).map_err(|_| BytecodeError::InvalidIr {
                offset: reg_off,
                version: self.version,
                message: "op region count out of range".to_string(),
            })?;
            let mut regions = Vec::with_capacity(num_regions.min(MAX_PREALLOC_CAPACITY));
            if is_isolated && self.version >= 1 {
                let (sec_id, sec_slice) = cur.read_section()?;
                if sec_id != SectionId::Ir {
                    return Err(BytecodeError::InvalidSection {
                        offset: sec_slice.base_offset,
                        version: self.version,
                        section_id: sec_id as u8,
                        message: "expected nested IR section for isolated region".to_string(),
                    });
                }
                let mut inner =
                    Cursor::new(sec_slice.data, sec_slice.base_offset, Some(self.version));
                let mut isolated_vals = Vec::new();
                for _ in 0..num_regions {
                    let r = self.parse_region(&mut inner, module, &mut isolated_vals, depth + 1)?;
                    regions.push(r);
                }
            } else if is_isolated {
                let mut isolated_vals = Vec::new();
                for _ in 0..num_regions {
                    let r = self.parse_region(cur, module, &mut isolated_vals, depth + 1)?;
                    regions.push(r);
                }
            } else {
                for _ in 0..num_regions {
                    let saved_len = values.len();
                    let r = self.parse_region(cur, module, values, depth + 1)?;
                    values.truncate(saved_len);
                    regions.push(r);
                }
            }
            for &r in &regions {
                module.attach_region_to_op(op_id, r);
            }
        }
        Ok(())
    }

    fn get_op_name(&self, idx: u64, offset: usize) -> Result<OpNameEntry, BytecodeError> {
        let i = usize::try_from(idx).map_err(|_| BytecodeError::IndexOutOfBounds {
            offset,
            version: self.version,
            kind: "operation name",
            index: idx,
            count: self.op_names.len(),
        })?;
        self.op_names
            .get(i)
            .map(|e| OpNameEntry {
                dialect: e.dialect.clone(),
                name: e.name.clone(),
            })
            .ok_or(BytecodeError::IndexOutOfBounds {
                offset,
                version: self.version,
                kind: "operation name",
                index: idx,
                count: self.op_names.len(),
            })
    }

    fn merge_properties(
        &mut self,
        prop_id: u64,
        offset: usize,
        attrs: &mut IndexMap<String, Attribute>,
    ) -> Result<(), BytecodeError> {
        let idx = usize::try_from(prop_id).map_err(|_| BytecodeError::IndexOutOfBounds {
            offset,
            version: self.version,
            kind: "properties",
            index: prop_id,
            count: self.properties_blobs.len(),
        })?;
        let slice = *self
            .properties_blobs
            .get(idx)
            .ok_or(BytecodeError::IndexOutOfBounds {
                offset,
                version: self.version,
                kind: "properties",
                index: prop_id,
                count: self.properties_blobs.len(),
            })?;
        if slice.data.is_empty() {
            return Ok(());
        }
        // Standard fallback properties in MLIR v6 are encoded as a single Attribute index
        // referencing a DictionaryAttr.
        let mut pcur = Cursor::new(slice.data, slice.base_offset, Some(self.version));
        if let Ok(aid) = pcur.read_varint("properties dict attr id")
            && pcur.is_eof()
            && let Ok(Attribute::Dictionary(map)) =
                self.resolve_attr_value(aid, slice.base_offset, 0)
        {
            for (k, v) in map {
                attrs.entry(k).or_insert(v);
            }
        }
        Ok(())
    }
}

fn skip_use_list_orders(cur: &mut Cursor<'_>) -> Result<(), BytecodeError> {
    let count = cur.read_varint("use-list order count")?;
    for _ in 0..count {
        let num_uses_and_flag = cur.read_varint("use-list order entry")?;
        let num_uses = num_uses_and_flag >> 1;
        for _ in 0..num_uses {
            let _ = cur.read_varint("use-list order index")?;
        }
    }
    Ok(())
}

fn read_signed_varint_vec(
    cur: &mut Cursor<'_>,
    context: &'static str,
) -> Result<Vec<i64>, BytecodeError> {
    let count_u64 = cur.read_varint(context)?;
    let count = usize::try_from(count_u64).map_err(|_| BytecodeError::InvalidIr {
        offset: cur.abs_offset(),
        version: cur.version.unwrap_or(0),
        message: format!("{context} count {count_u64} out of range"),
    })?;
    let mut out = Vec::with_capacity(count.min(MAX_PREALLOC_CAPACITY));
    for _ in 0..count {
        out.push(cur.read_signed_varint(context)?);
    }
    Ok(out)
}

fn decode_dense_array_blob(
    elem_ty: &Type,
    count: usize,
    blob: &[u8],
    offset: usize,
    version: u64,
) -> Result<Attribute, BytecodeError> {
    match elem_ty {
        Type::Scalar(DType::I64 | DType::Index) => {
            if blob.len() != count.saturating_mul(8) {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense i64 array blob size {} does not match {count} elements",
                        blob.len()
                    ),
                });
            }
            let vals = blob
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect();
            Ok(Attribute::DenseIntArray(vals))
        }
        Type::Scalar(DType::I32) => {
            if blob.len() != count.saturating_mul(4) {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense i32 array blob size {} does not match {count} elements",
                        blob.len()
                    ),
                });
            }
            let vals = blob
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i64::from(i32::from_le_bytes(*c)))
                .collect();
            Ok(Attribute::DenseIntArray(vals))
        }
        Type::Scalar(DType::I16) => {
            if blob.len() != count.saturating_mul(2) {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense i16 array blob size {} does not match {count} elements",
                        blob.len()
                    ),
                });
            }
            let vals = blob
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i64::from(i16::from_le_bytes(*c)))
                .collect();
            Ok(Attribute::DenseIntArray(vals))
        }
        Type::Scalar(DType::I8) => {
            if blob.len() != count {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense i8 array blob size {} does not match {count} elements",
                        blob.len()
                    ),
                });
            }
            let vals = blob.iter().map(|&b| i64::from(b as i8)).collect();
            Ok(Attribute::DenseIntArray(vals))
        }
        Type::Scalar(DType::I1) => {
            let expected_len = count.div_ceil(8);
            if blob.len() != expected_len {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense i1 array blob size {} does not match {count} elements \
                         (expected {expected_len} bytes)",
                        blob.len()
                    ),
                });
            }
            let mut vals = Vec::with_capacity(count.min(MAX_PREALLOC_CAPACITY));
            for i in 0..count {
                let byte = blob[i / 8];
                vals.push(Attribute::Bool(((byte >> (i % 8)) & 1) != 0));
            }
            Ok(Attribute::Array(vals))
        }
        Type::Scalar(DType::F64) => {
            if blob.len() != count.saturating_mul(8) {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense f64 array blob size {} does not match {count} elements",
                        blob.len()
                    ),
                });
            }
            let vals = blob
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect();
            Ok(Attribute::DenseF64Array(vals))
        }
        Type::Scalar(DType::F32) => {
            if blob.len() != count.saturating_mul(4) {
                return Err(BytecodeError::InvalidIr {
                    offset,
                    version,
                    message: format!(
                        "dense f32 array blob size {} does not match {count} elements",
                        blob.len()
                    ),
                });
            }
            let vals = blob
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f64::from(f32::from_le_bytes(*c)))
                .collect();
            Ok(Attribute::DenseF64Array(vals))
        }
        other => Err(BytecodeError::InvalidIr {
            offset,
            version,
            message: format!("unsupported DenseArrayAttr element type `{other}`"),
        }),
    }
}

fn decode_dense_elements_blob(
    ty: &TensorType,
    blob: &[u8],
    offset: usize,
    version: u64,
) -> Result<String, BytecodeError> {
    let raw_elems = ty.num_elements().ok_or_else(|| BytecodeError::InvalidIr {
        offset,
        version,
        message: format!("dense_elements attribute requires static shape, found `{ty}`"),
    })?;
    let num_elems = usize::try_from(raw_elems).map_err(|_| BytecodeError::InvalidIr {
        offset,
        version,
        message: format!("dense_elements element count {raw_elems} overflows usize"),
    })?;
    if num_elems == 0 {
        return Ok("[]".to_string());
    }
    let elem_bytes = ty.dtype.storage_byte_width();

    // Splat detection: MLIR encodes splats as a single element in `blob`.
    if blob.len() == elem_bytes {
        let mut out = String::with_capacity(24);
        write_scalar_element(&mut out, &ty.dtype, blob);
        return Ok(out);
    }

    // For i1 bit-packed dense elements:
    if matches!(ty.dtype, DType::I1) {
        let packed_len = num_elems.div_ceil(8);
        if blob.len() == packed_len {
            if num_elems > MAX_INLINE_DENSE_ELEMENTS {
                return Ok(format_hex_literal(blob));
            }
            let cap = num_elems
                .saturating_mul(7)
                .saturating_add(ty.shape.len().saturating_mul(2))
                .saturating_add(16);
            let mut out = String::with_capacity(cap);
            write_nd_indexed(&mut out, num_elems, &ty.shape, 0, &mut |out, i| {
                let byte = blob.get(i / 8).copied().unwrap_or(0);
                let bit = (byte >> (i % 8)) & 1;
                out.push_str(if bit != 0 { "true" } else { "false" });
            });
            return Ok(out);
        }
    }

    let expected = num_elems.saturating_mul(elem_bytes);
    if blob.len() != expected {
        return Err(BytecodeError::InvalidIr {
            offset,
            version,
            message: format!(
                "dense elements blob length {} does not match {}x{} ({expected} bytes)",
                blob.len(),
                num_elems,
                elem_bytes
            ),
        });
    }

    if num_elems > MAX_INLINE_DENSE_ELEMENTS {
        // Return MLIR hex literal for large dense constants to avoid gigantic textual expansion.
        return Ok(format_hex_literal(blob));
    }

    let per_elem_bytes: usize = match ty.dtype {
        DType::I1 => 7,
        DType::I4 | DType::U4 | DType::I8 | DType::U8 => 6,
        DType::QuantUniform { .. } => 6,
        DType::I16 | DType::U16 => 8,
        DType::I32 | DType::U32 => 13,
        DType::F8E4M3FN | DType::F8E5M2 | DType::F16 | DType::BF16 | DType::F32 => 16,
        DType::I64 | DType::U64 | DType::Index => 22,
        DType::F64 => 24,
    };
    let cap = num_elems
        .saturating_mul(per_elem_bytes)
        .saturating_add(ty.shape.len().saturating_mul(2))
        .saturating_add(16);

    match ty.dtype {
        DType::F32 => {
            let chunks = blob.as_chunks::<4>().0;
            let mut zbuf = zmij::Buffer::new();
            if let Some(&first_bytes) = chunks.first() {
                let first = f32::from_le_bytes(first_bytes);
                if chunks.len() > 1
                    && chunks
                        .iter()
                        .all(|c| (f32::from_le_bytes(*c) - first).abs() < 1e-7)
                {
                    let mut out = String::with_capacity(16);
                    write_mlir_f32(&mut out, &mut zbuf, first);
                    return Ok(out);
                }
            }
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                write_mlir_f32(out, &mut zbuf, f32::from_le_bytes(*c));
            });
            Ok(out)
        }
        DType::F16 => {
            let chunks = blob.as_chunks::<2>().0;
            let mut zbuf = zmij::Buffer::new();
            if let Some(&first_bytes) = chunks.first() {
                let first = f16_bits_to_f32(u16::from_le_bytes(first_bytes));
                if chunks.len() > 1
                    && chunks
                        .iter()
                        .all(|c| (f16_bits_to_f32(u16::from_le_bytes(*c)) - first).abs() < 1e-7)
                {
                    let mut out = String::with_capacity(16);
                    write_mlir_f32(&mut out, &mut zbuf, first);
                    return Ok(out);
                }
            }
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                write_mlir_f32(out, &mut zbuf, f16_bits_to_f32(u16::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::BF16 => {
            let chunks = blob.as_chunks::<2>().0;
            let mut zbuf = zmij::Buffer::new();
            if let Some(&first_bytes) = chunks.first() {
                let first = bf16_bits_to_f32(u16::from_le_bytes(first_bytes));
                if chunks.len() > 1
                    && chunks
                        .iter()
                        .all(|c| (bf16_bits_to_f32(u16::from_le_bytes(*c)) - first).abs() < 1e-7)
                {
                    let mut out = String::with_capacity(16);
                    write_mlir_f32(&mut out, &mut zbuf, first);
                    return Ok(out);
                }
            }
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                write_mlir_f32(out, &mut zbuf, bf16_bits_to_f32(u16::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::F64 => {
            let chunks = blob.as_chunks::<8>().0;
            let mut zbuf = zmij::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                write_mlir_f64(out, &mut zbuf, f64::from_le_bytes(*c));
            });
            Ok(out)
        }
        DType::I1 => {
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, blob, &ty.shape, &mut |out, &b| {
                out.push_str(if b != 0 { "true" } else { "false" });
            });
            Ok(out)
        }
        DType::I4 | DType::I8 | DType::QuantUniform { .. } => {
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, blob, &ty.shape, &mut |out, &b| {
                out.push_str(ibuf.format(b as i8));
            });
            Ok(out)
        }
        DType::F8E4M3FN => {
            let mut zbuf = zmij::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, blob, &ty.shape, &mut |out, &b| {
                write_mlir_f32(out, &mut zbuf, f8e4m3fn_bits_to_f32(b));
            });
            Ok(out)
        }
        DType::F8E5M2 => {
            let mut zbuf = zmij::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, blob, &ty.shape, &mut |out, &b| {
                write_mlir_f32(out, &mut zbuf, f8e5m2_bits_to_f32(b));
            });
            Ok(out)
        }
        DType::U4 | DType::U8 => {
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, blob, &ty.shape, &mut |out, &b| {
                out.push_str(ibuf.format(b));
            });
            Ok(out)
        }
        DType::I16 => {
            let chunks = blob.as_chunks::<2>().0;
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                out.push_str(ibuf.format(i16::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::U16 => {
            let chunks = blob.as_chunks::<2>().0;
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                out.push_str(ibuf.format(u16::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::I32 => {
            let chunks = blob.as_chunks::<4>().0;
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                out.push_str(ibuf.format(i32::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::U32 => {
            let chunks = blob.as_chunks::<4>().0;
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                out.push_str(ibuf.format(u32::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::I64 | DType::Index => {
            let chunks = blob.as_chunks::<8>().0;
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                out.push_str(ibuf.format(i64::from_le_bytes(*c)));
            });
            Ok(out)
        }
        DType::U64 => {
            let chunks = blob.as_chunks::<8>().0;
            let mut ibuf = itoa::Buffer::new();
            let mut out = String::with_capacity(cap);
            write_nd_slice(&mut out, chunks, &ty.shape, &mut |out, c| {
                out.push_str(ibuf.format(u64::from_le_bytes(*c)));
            });
            Ok(out)
        }
    }
}

fn write_scalar_element(out: &mut String, dtype: &DType, bytes: &[u8]) {
    let mut ibuf = itoa::Buffer::new();
    let mut zbuf = zmij::Buffer::new();
    match dtype {
        DType::I1 => {
            out.push_str(if bytes.first().copied().unwrap_or(0) != 0 {
                "true"
            } else {
                "false"
            });
        }
        DType::I4 | DType::I8 | DType::QuantUniform { .. } => {
            out.push_str(ibuf.format(bytes.first().copied().unwrap_or(0) as i8));
        }
        DType::U4 | DType::U8 => {
            out.push_str(ibuf.format(bytes.first().copied().unwrap_or(0)));
        }
        DType::F8E4M3FN => {
            if let Some(&b) = bytes.first() {
                write_mlir_f32(out, &mut zbuf, f8e4m3fn_bits_to_f32(b));
            }
        }
        DType::F8E5M2 => {
            if let Some(&b) = bytes.first() {
                write_mlir_f32(out, &mut zbuf, f8e5m2_bits_to_f32(b));
            }
        }
        DType::I16 => {
            if let Some(&arr) = bytes.first_chunk::<2>() {
                out.push_str(ibuf.format(i16::from_le_bytes(arr)));
            }
        }
        DType::U16 => {
            if let Some(&arr) = bytes.first_chunk::<2>() {
                out.push_str(ibuf.format(u16::from_le_bytes(arr)));
            }
        }
        DType::F16 => {
            if let Some(&arr) = bytes.first_chunk::<2>() {
                write_mlir_f32(out, &mut zbuf, f16_bits_to_f32(u16::from_le_bytes(arr)));
            }
        }
        DType::BF16 => {
            if let Some(&arr) = bytes.first_chunk::<2>() {
                write_mlir_f32(out, &mut zbuf, bf16_bits_to_f32(u16::from_le_bytes(arr)));
            }
        }
        DType::I32 => {
            if let Some(&arr) = bytes.first_chunk::<4>() {
                out.push_str(ibuf.format(i32::from_le_bytes(arr)));
            }
        }
        DType::U32 => {
            if let Some(&arr) = bytes.first_chunk::<4>() {
                out.push_str(ibuf.format(u32::from_le_bytes(arr)));
            }
        }
        DType::F32 => {
            if let Some(&arr) = bytes.first_chunk::<4>() {
                write_mlir_f32(out, &mut zbuf, f32::from_le_bytes(arr));
            }
        }
        DType::I64 | DType::Index => {
            if let Some(&arr) = bytes.first_chunk::<8>() {
                out.push_str(ibuf.format(i64::from_le_bytes(arr)));
            }
        }
        DType::U64 => {
            if let Some(&arr) = bytes.first_chunk::<8>() {
                out.push_str(ibuf.format(u64::from_le_bytes(arr)));
            }
        }
        DType::F64 => {
            if let Some(&arr) = bytes.first_chunk::<8>() {
                write_mlir_f64(out, &mut zbuf, f64::from_le_bytes(arr));
            }
        }
    }
}
fn format_hex_literal(blob: &[u8]) -> String {
    let mut hex = String::with_capacity(blob.len().saturating_mul(2).saturating_add(4));
    hex.push_str("\"0x");
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &b in blob {
        hex.push(HEX[(b >> 4) as usize] as char);
        hex.push(HEX[(b & 0x0F) as usize] as char);
    }
    hex.push('"');
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_bitpacked_i1_over_cap_returns_hex_literal() {
        let num_elems = MAX_INLINE_DENSE_ELEMENTS + 8;
        let ty = TensorType::static_shape(&[num_elems as i64], DType::I1);
        let mut blob = vec![0u8; num_elems.div_ceil(8)];
        blob[0] = 0xA5;
        if let Some(last) = blob.last_mut() {
            *last = 0x5A;
        }

        let literal = decode_dense_elements_blob(&ty, &blob, 0, MIN_BYTECODE_VERSION)
            .expect("oversized bit-packed i1 should decode as hex literal");
        assert!(literal.starts_with("\"0xA5"));
        assert!(literal.ends_with("5A\""));
        assert_eq!(literal.len(), blob.len() * 2 + 4);
    }

    #[test]
    fn test_decode_bitpacked_i1_over_cap_non_multiple_of_8_validates_len() {
        let num_elems = MAX_INLINE_DENSE_ELEMENTS + 3;
        let ty = TensorType::static_shape(&[num_elems as i64], DType::I1);
        let packed_len = num_elems.div_ceil(8);
        let blob = vec![0u8; packed_len];

        let literal = decode_dense_elements_blob(&ty, &blob, 0, MIN_BYTECODE_VERSION)
            .expect("oversized non-multiple-of-8 bit-packed i1 should decode as hex literal");
        assert!(literal.starts_with("\"0x"));
        assert_eq!(literal.len(), packed_len * 2 + 4);

        let wrong_blob = vec![0u8; packed_len - 1];
        let err = decode_dense_elements_blob(&ty, &wrong_blob, 0, MIN_BYTECODE_VERSION)
            .expect_err("truncated bit-packed i1 blob must be rejected");
        assert!(matches!(err, BytecodeError::InvalidIr { .. }));
    }

    #[test]
    fn test_decode_bitpacked_i1_small_and_splat() {
        // 1-byte splat for <= 8 elements keeps scalar splat semantics.
        let ty_splat = TensorType::static_shape(&[4], DType::I1);
        let splat_true = decode_dense_elements_blob(&ty_splat, &[1u8], 0, MIN_BYTECODE_VERSION)
            .expect("i1 splat true");
        assert_eq!(splat_true, "true");
        let splat_false = decode_dense_elements_blob(&ty_splat, &[0u8], 0, MIN_BYTECODE_VERSION)
            .expect("i1 splat false");
        assert_eq!(splat_false, "false");

        // 1D bit-packed i1 (10 elements, 2 bytes).
        let ty_1d = TensorType::static_shape(&[10], DType::I1);
        let blob_1d = [0b1010_0101u8, 0b0000_0010u8];
        let lit_1d = decode_dense_elements_blob(&ty_1d, &blob_1d, 0, MIN_BYTECODE_VERSION)
            .expect("1D bit-packed i1");
        assert_eq!(
            lit_1d,
            "[true, false, true, false, false, true, false, true, false, true]"
        );

        // 2D bit-packed i1 (2x5 = 10 elements, 2 bytes).
        let ty_2d = TensorType::static_shape(&[2, 5], DType::I1);
        let lit_2d = decode_dense_elements_blob(&ty_2d, &blob_1d, 0, MIN_BYTECODE_VERSION)
            .expect("2D bit-packed i1");
        assert_eq!(
            lit_2d,
            "[[true, false, true, false, false], [true, false, true, false, true]]"
        );
    }
}

fn cost_overflow_err(offset: usize, version: u64) -> BytecodeError {
    BytecodeError::MemoryBudgetExceeded {
        offset,
        version,
        message: format!(
            "expanded attribute/type cost overflows budget \
             ({MAX_EXPANDED_ATTR_TYPE_NODES} nodes, {MAX_EXPANDED_ATTR_TYPE_BYTES} bytes)"
        ),
    }
}

fn estimate_tensor_type_extra_bytes(
    ty: &TensorType,
    offset: usize,
    version: u64,
) -> Result<usize, BytecodeError> {
    let mut bytes = ty
        .shape
        .len()
        .checked_mul(size_of::<Dim>())
        .ok_or_else(|| cost_overflow_err(offset, version))?;
    for dim in &ty.shape {
        if let Dim::Symbolic(s) = dim {
            bytes = bytes
                .checked_add(s.len())
                .ok_or_else(|| cost_overflow_err(offset, version))?;
        }
    }
    if let Some(enc) = &ty.encoding {
        bytes = bytes
            .checked_add(enc.len())
            .ok_or_else(|| cost_overflow_err(offset, version))?;
    }
    Ok(bytes)
}

fn estimate_type_cost(
    ty: &Type,
    offset: usize,
    version: u64,
) -> Result<ExpansionCost, BytecodeError> {
    match ty {
        Type::Scalar(_) => Ok(ExpansionCost::single_type(0)),
        Type::Opaque(s) => Ok(ExpansionCost::single_type(s.len())),
        Type::Tensor(t) => {
            let extra = estimate_tensor_type_extra_bytes(t, offset, version)?;
            Ok(ExpansionCost::single_type(extra))
        }
        Type::Tuple(elems) => {
            let mut total = ExpansionCost::single_type(0);
            for elem in elems {
                let c = estimate_type_cost(elem, offset, version)?;
                total = total
                    .checked_add(c)
                    .ok_or_else(|| cost_overflow_err(offset, version))?;
            }
            Ok(total)
        }
        Type::Function { inputs, results } => {
            let mut total = ExpansionCost::single_type(0);
            for inp in inputs {
                let c = estimate_type_cost(inp, offset, version)?;
                total = total
                    .checked_add(c)
                    .ok_or_else(|| cost_overflow_err(offset, version))?;
            }
            for res in results {
                let c = estimate_type_cost(res, offset, version)?;
                total = total
                    .checked_add(c)
                    .ok_or_else(|| cost_overflow_err(offset, version))?;
            }
            Ok(total)
        }
    }
}

fn estimate_attr_cost_with_mode(
    attr: &Attribute,
    offset: usize,
    version: u64,
    include_shared_dense_bytes: bool,
) -> Result<ExpansionCost, BytecodeError> {
    match attr {
        Attribute::Bool(_) | Attribute::Int(_) | Attribute::Float(_) => {
            Ok(ExpansionCost::single_attr(0))
        }
        Attribute::String(s) | Attribute::SymbolRef(s) | Attribute::Opaque(s) => {
            Ok(ExpansionCost::single_attr(s.len()))
        }
        Attribute::Type(ty) => {
            let ty_cost = estimate_type_cost(ty, offset, version)?;
            ExpansionCost::single_attr(0)
                .checked_add(ty_cost)
                .ok_or_else(|| cost_overflow_err(offset, version))
        }
        Attribute::Array(items) => {
            let mut total = ExpansionCost::single_attr(0);
            for item in items {
                let c = estimate_attr_cost_with_mode(
                    item,
                    offset,
                    version,
                    include_shared_dense_bytes,
                )?;
                total = total
                    .checked_add(c)
                    .ok_or_else(|| cost_overflow_err(offset, version))?;
            }
            Ok(total)
        }
        Attribute::DenseIntArray(vals) => {
            let extra = vals
                .len()
                .checked_mul(size_of::<i64>())
                .ok_or_else(|| cost_overflow_err(offset, version))?;
            Ok(ExpansionCost::single_attr(extra))
        }
        Attribute::DenseF64Array(vals) => {
            let extra = vals
                .len()
                .checked_mul(size_of::<f64>())
                .ok_or_else(|| cost_overflow_err(offset, version))?;
            Ok(ExpansionCost::single_attr(extra))
        }
        Attribute::DenseElements { ty, raw_literal } => {
            let ty_bytes = estimate_tensor_type_extra_bytes(ty, offset, version)?;
            let extra = if include_shared_dense_bytes {
                ty_bytes
                    .checked_add(raw_literal.len())
                    .ok_or_else(|| cost_overflow_err(offset, version))?
            } else {
                ty_bytes
            };
            Ok(ExpansionCost::single_attr(extra))
        }
        Attribute::TensorRef { key, ty } => {
            let ty_bytes = estimate_tensor_type_extra_bytes(ty, offset, version)?;
            let extra = ty_bytes
                .checked_add(key.len())
                .ok_or_else(|| cost_overflow_err(offset, version))?;
            Ok(ExpansionCost::single_attr(extra))
        }
        Attribute::Dictionary(map) => {
            let mut total = ExpansionCost::single_attr(0);
            for (k, v) in map {
                let key_cost = ExpansionCost {
                    nodes: 0,
                    bytes: size_of::<String>().saturating_add(k.len()),
                };
                total = total
                    .checked_add(key_cost)
                    .ok_or_else(|| cost_overflow_err(offset, version))?;
                let val_cost =
                    estimate_attr_cost_with_mode(v, offset, version, include_shared_dense_bytes)?;
                total = total
                    .checked_add(val_cost)
                    .ok_or_else(|| cost_overflow_err(offset, version))?;
            }
            Ok(total)
        }
    }
}

fn estimate_resolved_attr_cost(
    resolved: &ResolvedAttr,
    offset: usize,
    version: u64,
) -> Result<ExpansionCost, BytecodeError> {
    match resolved {
        ResolvedAttr::Attr(a) => estimate_attr_cost_with_mode(a, offset, version, true),
        ResolvedAttr::Loc(loc) => match loc {
            Location::Unknown => Ok(ExpansionCost::single_loc(0)),
            Location::Named(s) => Ok(ExpansionCost::single_loc(s.len())),
            Location::FileLineCol { file, .. } => Ok(ExpansionCost::single_loc(file.len())),
        },
    }
}

fn estimate_resolved_attr_clone_cost(
    resolved: &ResolvedAttr,
    offset: usize,
    version: u64,
) -> Result<ExpansionCost, BytecodeError> {
    match resolved {
        ResolvedAttr::Attr(a) => estimate_attr_cost_with_mode(a, offset, version, false),
        ResolvedAttr::Loc(loc) => match loc {
            Location::Unknown => Ok(ExpansionCost::single_loc(0)),
            Location::Named(s) => Ok(ExpansionCost::single_loc(s.len())),
            Location::FileLineCol { file, .. } => Ok(ExpansionCost::single_loc(file.len())),
        },
    }
}

#[cfg(test)]
mod expansion_budget_tests {
    use super::*;
    use crate::bytecode::encoding::{DEFAULT_BYTECODE_VERSION, emit_section, encode_varint};

    fn build_dag_mlirbc(
        strings: &[&str],
        attr_entries: &[Vec<u8>],
        type_entries: &[Vec<u8>],
        module_dict_attr_idx: u64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MLIR_BYTECODE_MAGIC);
        encode_varint(DEFAULT_BYTECODE_VERSION, &mut out);
        out.extend_from_slice(b"CastForge-test\0");

        let mut str_sec = Vec::new();
        encode_varint(strings.len() as u64, &mut str_sec);
        for s in strings {
            encode_varint((s.len() + 1) as u64, &mut str_sec);
        }
        for s in strings.iter().rev() {
            str_sec.extend_from_slice(s.as_bytes());
            str_sec.push(0);
        }
        emit_section(&mut out, SectionId::String, &str_sec, None);

        // Dialect section: dialect 0 = "builtin" (str 0), op 0 = "module" (str 1)
        let mut dial_sec = Vec::new();
        encode_varint(1, &mut dial_sec); // 1 dialect
        encode_varint(0, &mut dial_sec); // str 0 ("builtin"), has_ver = 0
        encode_varint(0, &mut dial_sec); // op group dialect 0
        encode_varint(1, &mut dial_sec); // 1 op
        encode_varint(1 << 1, &mut dial_sec); // str 1 ("module"), registered = 0
        emit_section(&mut out, SectionId::Dialect, &dial_sec, None);

        // AttrType and AttrTypeOffset sections
        let mut at_sec = Vec::new();
        let mut off_sec = Vec::new();
        encode_varint(attr_entries.len() as u64, &mut off_sec);
        encode_varint(type_entries.len() as u64, &mut off_sec);
        let total = attr_entries.len() + type_entries.len();
        encode_varint(0, &mut off_sec); // dialect 0 ("builtin")
        encode_varint(total as u64, &mut off_sec);
        for entry in attr_entries.iter().chain(type_entries.iter()) {
            encode_varint(((entry.len() as u64) << 1) | 1, &mut off_sec);
            at_sec.extend_from_slice(entry);
        }
        emit_section(&mut out, SectionId::AttrType, &at_sec, None);
        emit_section(&mut out, SectionId::AttrTypeOffset, &off_sec, None);

        // IR section: builtin.module (op 0), HAS_ATTRS, loc=0, attr=module_dict_attr_idx
        let mut ir_sec = Vec::new();
        encode_varint(0, &mut ir_sec); // op 0 (builtin.module)
        ir_sec.push(op_mask::HAS_ATTRS);
        encode_varint(0, &mut ir_sec); // loc = attr 0 (UNKNOWN_LOC)
        encode_varint(module_dict_attr_idx, &mut ir_sec);
        emit_section(&mut out, SectionId::Ir, &ir_sec, None);
        out
    }

    fn build_array_attr_dag(depth: usize) -> Vec<u8> {
        let mut attrs = Vec::new();
        // attr 0: UNKNOWN_LOC
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        attrs.push(loc);
        // attr 1: STRING("x")
        let mut leaf = Vec::new();
        encode_varint(builtin_attr::STRING, &mut leaf);
        encode_varint(2, &mut leaf);
        attrs.push(leaf);
        // attrs 2..=depth+1: ARRAY([prev, prev])
        for k in 0..depth {
            let prev = (1 + k) as u64;
            let mut arr = Vec::new();
            encode_varint(builtin_attr::ARRAY, &mut arr);
            encode_varint(2, &mut arr);
            encode_varint(prev, &mut arr);
            encode_varint(prev, &mut arr);
            attrs.push(arr);
        }
        // top dict attr: { "x": root }
        let root_idx = (1 + depth) as u64;
        let mut dict = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut dict);
        encode_varint(1, &mut dict);
        encode_varint(2, &mut dict);
        encode_varint(root_idx, &mut dict);
        attrs.push(dict);
        let dict_idx = (attrs.len() - 1) as u64;
        build_dag_mlirbc(&["builtin", "module", "x"], &attrs, &[], dict_idx)
    }

    fn build_dict_attr_dag(depth: usize) -> Vec<u8> {
        let mut attrs = Vec::new();
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        attrs.push(loc);
        let mut leaf = Vec::new();
        encode_varint(builtin_attr::UNIT, &mut leaf);
        attrs.push(leaf);
        for k in 0..depth {
            let prev = (1 + k) as u64;
            let mut d = Vec::new();
            encode_varint(builtin_attr::DICTIONARY, &mut d);
            encode_varint(2, &mut d);
            encode_varint(2, &mut d); // key "a"
            encode_varint(prev, &mut d);
            encode_varint(3, &mut d); // key "b"
            encode_varint(prev, &mut d);
            attrs.push(d);
        }
        let dict_idx = (attrs.len() - 1) as u64;
        build_dag_mlirbc(&["builtin", "module", "a", "b"], &attrs, &[], dict_idx)
    }

    fn build_symbol_ref_dag(depth: usize) -> Vec<u8> {
        let mut attrs = Vec::new();
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        attrs.push(loc);
        let mut leaf = Vec::new();
        encode_varint(builtin_attr::FLAT_SYMBOL_REF, &mut leaf);
        encode_varint(2, &mut leaf); // "s"
        attrs.push(leaf);
        for k in 0..depth {
            let prev = (1 + k) as u64;
            let mut sym = Vec::new();
            encode_varint(builtin_attr::SYMBOL_REF, &mut sym);
            encode_varint(2, &mut sym); // root "s"
            encode_varint(2, &mut sym); // 2 nested refs
            encode_varint(prev, &mut sym);
            encode_varint(prev, &mut sym);
            attrs.push(sym);
        }
        let root_idx = (1 + depth) as u64;
        let mut dict = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut dict);
        encode_varint(1, &mut dict);
        encode_varint(2, &mut dict);
        encode_varint(root_idx, &mut dict);
        attrs.push(dict);
        let dict_idx = (attrs.len() - 1) as u64;
        build_dag_mlirbc(&["builtin", "module", "s"], &attrs, &[], dict_idx)
    }

    fn build_tuple_type_dag(depth: usize) -> Vec<u8> {
        let mut types = Vec::new();
        // type 0: F32
        let mut f32_ty = Vec::new();
        encode_varint(builtin_type::F32, &mut f32_ty);
        types.push(f32_ty);
        // types 1..=depth: TUPLE([prev, prev])
        for k in 0..depth {
            let prev = k as u64;
            let mut tup = Vec::new();
            encode_varint(builtin_type::TUPLE, &mut tup);
            encode_varint(2, &mut tup);
            encode_varint(prev, &mut tup);
            encode_varint(prev, &mut tup);
            types.push(tup);
        }
        let root_tid = depth as u64;
        let mut attrs = Vec::new();
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        attrs.push(loc);
        let mut ty_attr = Vec::new();
        encode_varint(builtin_attr::TYPE, &mut ty_attr);
        encode_varint(root_tid, &mut ty_attr);
        attrs.push(ty_attr);
        let mut dict = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut dict);
        encode_varint(1, &mut dict);
        encode_varint(2, &mut dict);
        encode_varint(1, &mut dict);
        attrs.push(dict);
        build_dag_mlirbc(&["builtin", "module", "t"], &attrs, &types, 2)
    }

    fn build_function_type_dag(depth: usize) -> Vec<u8> {
        let mut types = Vec::new();
        let mut f32_ty = Vec::new();
        encode_varint(builtin_type::F32, &mut f32_ty);
        types.push(f32_ty);
        for k in 0..depth {
            let prev = k as u64;
            let mut func = Vec::new();
            encode_varint(builtin_type::FUNCTION, &mut func);
            encode_varint(1, &mut func); // 1 input
            encode_varint(prev, &mut func);
            encode_varint(1, &mut func); // 1 result
            encode_varint(prev, &mut func);
            types.push(func);
        }
        let root_tid = depth as u64;
        let mut attrs = Vec::new();
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        attrs.push(loc);
        let mut ty_attr = Vec::new();
        encode_varint(builtin_attr::TYPE, &mut ty_attr);
        encode_varint(root_tid, &mut ty_attr);
        attrs.push(ty_attr);
        let mut dict = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut dict);
        encode_varint(1, &mut dict);
        encode_varint(2, &mut dict);
        encode_varint(1, &mut dict);
        attrs.push(dict);
        build_dag_mlirbc(&["builtin", "module", "f"], &attrs, &types, 2)
    }

    #[test]
    fn test_array_attr_dag_enforces_expansion_budget() {
        let control = build_array_attr_dag(2);
        assert!(parse_mlir_bytecode(&control).is_ok());

        let bomb = build_array_attr_dag(26);
        let err = parse_mlir_bytecode(&bomb).expect_err("depth-26 ArrayAttr DAG must fail");
        assert!(
            matches!(err, BytecodeError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got: {err:?}"
        );
    }

    #[test]
    fn test_dictionary_attr_dag_enforces_expansion_budget() {
        let control = build_dict_attr_dag(2);
        assert!(parse_mlir_bytecode(&control).is_ok());

        let bomb = build_dict_attr_dag(26);
        let err = parse_mlir_bytecode(&bomb).expect_err("depth-26 DictionaryAttr DAG must fail");
        assert!(
            matches!(err, BytecodeError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got: {err:?}"
        );
    }

    #[test]
    fn test_symbol_ref_attr_dag_enforces_expansion_budget() {
        let control = build_symbol_ref_dag(2);
        assert!(parse_mlir_bytecode(&control).is_ok());

        let bomb = build_symbol_ref_dag(26);
        let err = parse_mlir_bytecode(&bomb).expect_err("depth-26 SymbolRefAttr DAG must fail");
        assert!(
            matches!(err, BytecodeError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got: {err:?}"
        );
    }

    #[test]
    fn test_tuple_type_dag_enforces_expansion_budget() {
        let control = build_tuple_type_dag(2);
        assert!(parse_mlir_bytecode(&control).is_ok());

        let bomb = build_tuple_type_dag(26);
        let err = parse_mlir_bytecode(&bomb).expect_err("depth-26 TupleType DAG must fail");
        assert!(
            matches!(err, BytecodeError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got: {err:?}"
        );
    }

    #[test]
    fn test_function_type_dag_enforces_expansion_budget() {
        let control = build_function_type_dag(2);
        assert!(parse_mlir_bytecode(&control).is_ok());

        let bomb = build_function_type_dag(26);
        let err = parse_mlir_bytecode(&bomb).expect_err("depth-26 FunctionType DAG must fail");
        assert!(
            matches!(err, BytecodeError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got: {err:?}"
        );
    }

    #[test]
    fn test_shared_dense_elements_reuse_charges_raw_literal_once() {
        // Build a single 1024-element f32 DenseElements attr and reuse it 8 times via ArrayAttr.
        // Because `raw_literal` is stored in `Arc<str>`, cache hits must not re-charge its bytes.
        let mut types = Vec::new();
        let mut f32_ty = Vec::new();
        encode_varint(builtin_type::F32, &mut f32_ty);
        types.push(f32_ty);

        let mut tensor_ty = Vec::new();
        encode_varint(builtin_type::RANKED_TENSOR, &mut tensor_ty);
        encode_varint(1, &mut tensor_ty);
        crate::bytecode::encoding::encode_signed_varint(1024, &mut tensor_ty);
        encode_varint(0, &mut tensor_ty); // f32
        types.push(tensor_ty);

        let mut blob = Vec::with_capacity(1024 * 4);
        for i in 0..1024u32 {
            blob.extend_from_slice(&(i as f32 + 0.25).to_le_bytes());
        }
        let mut attrs = Vec::new();
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);
        attrs.push(loc); // attr 0

        let mut dense = Vec::new();
        encode_varint(builtin_attr::DENSE_INT_OR_FP_ELEMENTS, &mut dense);
        encode_varint(1, &mut dense); // tensor<1024xf32>
        encode_varint(blob.len() as u64, &mut dense);
        dense.extend_from_slice(&blob);
        attrs.push(dense); // attr 1

        let mut arr = Vec::new();
        encode_varint(builtin_attr::ARRAY, &mut arr);
        encode_varint(8, &mut arr);
        for _ in 0..8 {
            encode_varint(1, &mut arr);
        }
        attrs.push(arr); // attr 2

        let mut dict = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut dict);
        encode_varint(1, &mut dict);
        encode_varint(2, &mut dict); // key "d"
        encode_varint(2, &mut dict); // attr 2 (array of 8 shared dense refs)
        attrs.push(dict); // attr 3

        let bytes = build_dag_mlirbc(&["builtin", "module", "d"], &attrs, &types, 3);
        let mut reader = MlirBytecodeReader::new(&bytes, DEFAULT_MAX_TENSOR_STORE_BYTES);
        let _module = reader
            .parse()
            .expect("shared DenseElements reuse should parse cleanly");
        let Some(CachedAttr {
            value: ResolvedAttr::Attr(Attribute::DenseElements { raw_literal, .. }),
            cost: clone_cost,
        }) = reader.resolved_attrs.get(1).and_then(|o| o.as_ref())
        else {
            panic!("expected cached DenseElements attribute at index 1");
        };
        let raw_len = raw_literal.len();
        assert!(raw_len > 2048, "expected large raw_literal, got {raw_len}");
        assert!(
            clone_cost.bytes < raw_len,
            "expected clone_cost ({}) to exclude Arc<str> raw_literal ({raw_len})",
            clone_cost.bytes
        );
        assert!(
            reader.expanded_bytes < raw_len * 2,
            "expected raw_literal charged once (expanded_bytes={}, raw_len={raw_len})",
            reader.expanded_bytes
        );
    }

    #[test]
    fn test_scalar_fp8_float_attr_decoding() {
        use crate::bytecode::encoding::encode_varint;

        // Types: 0 = f8E4M3FN, 1 = f8E5M2
        let mut t_e4m3 = Vec::new();
        encode_varint(builtin_type::F8E4M3FN, &mut t_e4m3);
        let mut t_e5m2 = Vec::new();
        encode_varint(builtin_type::F8E5M2, &mut t_e5m2);
        let types = vec![t_e4m3, t_e5m2];

        // Attr 0: UnknownLoc
        let mut loc = Vec::new();
        encode_varint(builtin_attr::UNKNOWN_LOC, &mut loc);

        // Attr 1: Float(f8E4M3FN, 0xBC == -1.5)
        let mut a_e4m3 = Vec::new();
        encode_varint(builtin_attr::FLOAT, &mut a_e4m3);
        encode_varint(0, &mut a_e4m3);
        a_e4m3.push(0xbc);

        // Attr 2: Float(f8E5M2, 0xBE == -1.5)
        let mut a_e5m2 = Vec::new();
        encode_varint(builtin_attr::FLOAT, &mut a_e5m2);
        encode_varint(1, &mut a_e5m2);
        a_e5m2.push(0xbe);

        // Attr 3: Dictionary { "e4m3": attr 1, "e5m2": attr 2 }
        let mut dict = Vec::new();
        encode_varint(builtin_attr::DICTIONARY, &mut dict);
        encode_varint(2, &mut dict);
        encode_varint(2, &mut dict); // "e4m3"
        encode_varint(1, &mut dict);
        encode_varint(3, &mut dict); // "e5m2"
        encode_varint(2, &mut dict);

        let attrs = vec![loc, a_e4m3, a_e5m2, dict];
        let bytes = build_dag_mlirbc(&["builtin", "module", "e4m3", "e5m2"], &attrs, &types, 3);
        let mut reader = MlirBytecodeReader::new(&bytes, DEFAULT_MAX_TENSOR_STORE_BYTES);
        let _module = reader.parse().expect("parse scalar fp8 float attrs");
        let resolved_e4m3 = reader.resolved_attrs.get(1).and_then(|o| o.as_ref());
        let resolved_e5m2 = reader.resolved_attrs.get(2).and_then(|o| o.as_ref());
        assert!(matches!(
            resolved_e4m3,
            Some(CachedAttr {
                value: ResolvedAttr::Attr(Attribute::Float(v)),
                ..
            }) if *v == -1.5
        ));
        assert!(matches!(
            resolved_e5m2,
            Some(CachedAttr {
                value: ResolvedAttr::Attr(Attribute::Float(v)),
                ..
            }) if *v == -1.5
        ));
    }
}
