//! Zero-dependency pure-Rust protobuf v3 wire codec (decoder & encoder) and ONNX schema
//! message serializers.

use crate::tensor_store::resolve_relative_file_in_dir;
use crate::{DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType};
use anyhow::{Context, Result, anyhow, bail};
use std::path::Path;

/// Maximum nested protobuf message depth allowed to prevent stack overflow on crafted inputs.
const MAX_PROTO_DEPTH: usize = 64;

/// Maximum number of repeated items in a single ONNX collection to guard against OOM.
const MAX_REPEATED_ITEMS: usize = 1_048_576;

fn push_capped<T>(out: &mut Vec<T>, val: T, ctx: &str) -> Result<()> {
    if out.len() >= MAX_REPEATED_ITEMS {
        bail!("ONNX {ctx} exceeds maximum repeated item limit ({MAX_REPEATED_ITEMS})");
    }
    out.push(val);
    Ok(())
}

/// Protobuf v3 wire types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireType {
    Varint = 0,
    Fixed64 = 1,
    LengthDelimited = 2,
    Fixed32 = 5,
}

impl WireType {
    fn from_u64(v: u64) -> Result<Self> {
        match v {
            0 => Ok(Self::Varint),
            1 => Ok(Self::Fixed64),
            2 => Ok(Self::LengthDelimited),
            5 => Ok(Self::Fixed32),
            other => bail!("Unsupported or invalid protobuf wire type {other}"),
        }
    }
}

/// Safe, bounds-checked protobuf v3 wire reader operating on a byte slice.
struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let byte = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| anyhow!("Truncated protobuf varint at byte offset {}", self.pos))?;
            self.pos += 1;
            let low = u64::from(byte & 0x7f);
            if shift == 63 && low > 1 {
                bail!("Protobuf varint overflows 64 bits at offset {}", self.pos);
            }
            result |= low << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        bail!("Protobuf varint exceeds 10 bytes at offset {}", self.pos)
    }

    fn read_tag(&mut self) -> Result<(u32, WireType)> {
        let raw = self.read_varint()?;
        let wire = WireType::from_u64(raw & 0x07)?;
        let field_u64 = raw >> 3;
        if field_u64 == 0 || field_u64 > u64::from(u32::MAX) {
            bail!("Invalid protobuf field number {field_u64}");
        }
        Ok((field_u64 as u32, wire))
    }

    fn read_fixed32(&mut self) -> Result<[u8; 4]> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| anyhow!("Protobuf fixed32 offset overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("Truncated protobuf fixed32 at offset {}", self.pos))?;
        self.pos = end;
        Ok([slice[0], slice[1], slice[2], slice[3]])
    }

    fn read_fixed64(&mut self) -> Result<[u8; 8]> {
        let end = self
            .pos
            .checked_add(8)
            .ok_or_else(|| anyhow!("Protobuf fixed64 offset overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("Truncated protobuf fixed64 at offset {}", self.pos))?;
        self.pos = end;
        Ok([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_fixed32()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_fixed64()?))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8]> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| anyhow!("Protobuf length-delimited size {len_u64} overflows usize"))?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| anyhow!("Protobuf length-delimited offset overflow"))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            anyhow!(
                "Truncated protobuf length-delimited field: need {len} bytes at offset {}, \
                 buffer len is {}",
                self.pos,
                self.buf.len()
            )
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<String> {
        let bytes = self.read_bytes()?;
        let s = std::str::from_utf8(bytes)
            .map_err(|e| anyhow!("Invalid UTF-8 in protobuf string field: {e}"))?;
        Ok(s.to_string())
    }

    fn skip_field(&mut self, wire: WireType) -> Result<()> {
        match wire {
            WireType::Varint => {
                let _ = self.read_varint()?;
            }
            WireType::Fixed64 => {
                let _ = self.read_fixed64()?;
            }
            WireType::LengthDelimited => {
                let _ = self.read_bytes()?;
            }
            WireType::Fixed32 => {
                let _ = self.read_fixed32()?;
            }
        }
        Ok(())
    }
}

fn check_depth(depth: usize) -> Result<()> {
    if depth > MAX_PROTO_DEPTH {
        bail!("Protobuf message nesting depth exceeds safety limit ({MAX_PROTO_DEPTH})");
    }
    Ok(())
}

fn expect_wire(actual: WireType, expected: WireType, ctx: &str) -> Result<()> {
    if actual != expected {
        bail!("Unexpected protobuf wire type {actual:?} for {ctx} (expected {expected:?})");
    }
    Ok(())
}

fn read_packed_varints(bytes: &[u8], out: &mut Vec<u64>, ctx: &str) -> Result<()> {
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        if out.len() >= MAX_REPEATED_ITEMS {
            bail!("ONNX {ctx} exceeds maximum repeated item limit ({MAX_REPEATED_ITEMS})");
        }
        out.push(r.read_varint()?);
    }
    Ok(())
}

fn read_packed_i64(bytes: &[u8], out: &mut Vec<i64>, ctx: &str) -> Result<()> {
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        if out.len() >= MAX_REPEATED_ITEMS {
            bail!("ONNX {ctx} exceeds maximum repeated item limit ({MAX_REPEATED_ITEMS})");
        }
        out.push(r.read_varint()? as i64);
    }
    Ok(())
}

fn read_packed_i32(bytes: &[u8], out: &mut Vec<i32>, ctx: &str) -> Result<()> {
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        if out.len() >= MAX_REPEATED_ITEMS {
            bail!("ONNX {ctx} exceeds maximum repeated item limit ({MAX_REPEATED_ITEMS})");
        }
        out.push(r.read_varint()? as i32);
    }
    Ok(())
}

fn read_packed_f32(bytes: &[u8], out: &mut Vec<f32>, ctx: &str) -> Result<()> {
    if !bytes.len().is_multiple_of(4) {
        bail!(
            "ONNX packed float field `{ctx}` byte length {} is not divisible by 4",
            bytes.len()
        );
    }
    let count = bytes.len() / 4;
    if out.len().saturating_add(count) > MAX_REPEATED_ITEMS {
        bail!("ONNX {ctx} exceeds maximum repeated item limit ({MAX_REPEATED_ITEMS})");
    }
    out.reserve(count);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(())
}

fn read_packed_f64(bytes: &[u8], out: &mut Vec<f64>, ctx: &str) -> Result<()> {
    if !bytes.len().is_multiple_of(8) {
        bail!(
            "ONNX packed double field `{ctx}` byte length {} is not divisible by 8",
            bytes.len()
        );
    }
    let count = bytes.len() / 8;
    if out.len().saturating_add(count) > MAX_REPEATED_ITEMS {
        bail!("ONNX {ctx} exceeds maximum repeated item limit ({MAX_REPEATED_ITEMS})");
    }
    out.reserve(count);
    for chunk in bytes.as_chunks::<8>().0 {
        out.push(f64::from_le_bytes(*chunk));
    }
    Ok(())
}

/// Decoded ONNX `OperatorSetIdProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxOpsetIdProto {
    pub(crate) domain: String,
    pub(crate) version: i64,
}

/// Decoded ONNX `TensorShapeProto.Dimension`.
#[derive(Debug, Clone)]
pub(crate) enum OnnxDim {
    Value(i64),
    Param(String),
    Unknown,
}

/// Decoded ONNX `ValueInfoProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxValueInfoProto {
    pub(crate) name: String,
    pub(crate) elem_type: i32,
    pub(crate) dims: Option<Vec<OnnxDim>>,
}

/// Decoded ONNX `TensorProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxTensorProto {
    pub(crate) dims: Vec<i64>,
    pub(crate) data_type: i32,
    pub(crate) float_data: Vec<f32>,
    pub(crate) int32_data: Vec<i32>,
    pub(crate) int64_data: Vec<i64>,
    pub(crate) double_data: Vec<f64>,
    pub(crate) uint64_data: Vec<u64>,
    pub(crate) raw_data: Vec<u8>,
    pub(crate) name: String,
    pub(crate) external_data: Vec<(String, String)>,
    pub(crate) data_location: i32,
    pub(crate) has_segment: bool,
}

/// Decoded ONNX `AttributeProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxAttributeProto {
    pub(crate) name: String,
    pub(crate) attr_type: i32,
    pub(crate) f: Option<f32>,
    pub(crate) i: Option<i64>,
    pub(crate) s: Option<Vec<u8>>,
    pub(crate) t: Option<OnnxTensorProto>,
    pub(crate) g: Option<Box<OnnxGraphProto>>,
    pub(crate) floats: Vec<f32>,
    pub(crate) ints: Vec<i64>,
    pub(crate) strings: Vec<Vec<u8>>,
    pub(crate) graphs: Vec<OnnxGraphProto>,
}

/// Decoded ONNX `NodeProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxNodeProto {
    pub(crate) input: Vec<String>,
    pub(crate) output: Vec<String>,
    pub(crate) name: String,
    pub(crate) op_type: String,
    pub(crate) domain: String,
    pub(crate) attribute: Vec<OnnxAttributeProto>,
}

/// Decoded ONNX `GraphProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxGraphProto {
    pub(crate) node: Vec<OnnxNodeProto>,
    pub(crate) name: String,
    pub(crate) initializer: Vec<OnnxTensorProto>,
    pub(crate) input: Vec<OnnxValueInfoProto>,
    pub(crate) output: Vec<OnnxValueInfoProto>,
    pub(crate) value_info: Vec<OnnxValueInfoProto>,
}

/// Decoded ONNX `ModelProto`.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxModelProto {
    pub(crate) ir_version: i64,
    pub(crate) producer_name: String,
    pub(crate) domain: String,
    pub(crate) model_version: i64,
    pub(crate) graph: Option<OnnxGraphProto>,
    pub(crate) opset_import: Vec<OnnxOpsetIdProto>,
}

/// Decodes a binary ONNX `ModelProto` from raw protobuf bytes.
pub(crate) fn decode_model_proto(bytes: &[u8]) -> Result<OnnxModelProto> {
    if bytes.is_empty() {
        bail!("Empty ONNX protobuf payload");
    }
    decode_model_proto_depth(bytes, 0)
}

fn decode_model_proto_depth(bytes: &[u8], depth: usize) -> Result<OnnxModelProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut model = OnnxModelProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::Varint, "ModelProto.ir_version")?;
                model.ir_version = r.read_varint()? as i64;
            }
            2 => {
                expect_wire(wire, WireType::LengthDelimited, "ModelProto.producer_name")?;
                model.producer_name = r.read_string()?;
            }
            4 => {
                expect_wire(wire, WireType::LengthDelimited, "ModelProto.domain")?;
                model.domain = r.read_string()?;
            }
            5 => {
                expect_wire(wire, WireType::Varint, "ModelProto.model_version")?;
                model.model_version = r.read_varint()? as i64;
            }
            7 => {
                expect_wire(wire, WireType::LengthDelimited, "ModelProto.graph")?;
                let sub = r.read_bytes()?;
                model.graph = Some(decode_graph_proto(sub, depth + 1)?);
            }
            8 => {
                expect_wire(wire, WireType::LengthDelimited, "ModelProto.opset_import")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut model.opset_import,
                    decode_opset_id(sub, depth + 1)?,
                    "ModelProto.opset_import",
                )?;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(model)
}

fn decode_opset_id(bytes: &[u8], depth: usize) -> Result<OnnxOpsetIdProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut opset = OnnxOpsetIdProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "OperatorSetIdProto.domain")?;
                opset.domain = r.read_string()?;
            }
            2 => {
                expect_wire(wire, WireType::Varint, "OperatorSetIdProto.version")?;
                opset.version = r.read_varint()? as i64;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(opset)
}

fn decode_graph_proto(bytes: &[u8], depth: usize) -> Result<OnnxGraphProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut graph = OnnxGraphProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "GraphProto.node")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut graph.node,
                    decode_node_proto(sub, depth + 1)?,
                    "GraphProto.node",
                )?;
            }
            2 => {
                expect_wire(wire, WireType::LengthDelimited, "GraphProto.name")?;
                graph.name = r.read_string()?;
            }
            5 => {
                expect_wire(wire, WireType::LengthDelimited, "GraphProto.initializer")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut graph.initializer,
                    decode_tensor_proto(sub, depth + 1)?,
                    "GraphProto.initializer",
                )?;
            }
            11 => {
                expect_wire(wire, WireType::LengthDelimited, "GraphProto.input")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut graph.input,
                    decode_value_info(sub, depth + 1)?,
                    "GraphProto.input",
                )?;
            }
            12 => {
                expect_wire(wire, WireType::LengthDelimited, "GraphProto.output")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut graph.output,
                    decode_value_info(sub, depth + 1)?,
                    "GraphProto.output",
                )?;
            }
            13 => {
                expect_wire(wire, WireType::LengthDelimited, "GraphProto.value_info")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut graph.value_info,
                    decode_value_info(sub, depth + 1)?,
                    "GraphProto.value_info",
                )?;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(graph)
}

fn decode_node_proto(bytes: &[u8], depth: usize) -> Result<OnnxNodeProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut node = OnnxNodeProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "NodeProto.input")?;
                push_capped(&mut node.input, r.read_string()?, "NodeProto.input")?;
            }
            2 => {
                expect_wire(wire, WireType::LengthDelimited, "NodeProto.output")?;
                push_capped(&mut node.output, r.read_string()?, "NodeProto.output")?;
            }
            3 => {
                expect_wire(wire, WireType::LengthDelimited, "NodeProto.name")?;
                node.name = r.read_string()?;
            }
            4 => {
                expect_wire(wire, WireType::LengthDelimited, "NodeProto.op_type")?;
                node.op_type = r.read_string()?;
            }
            5 => {
                expect_wire(wire, WireType::LengthDelimited, "NodeProto.attribute")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut node.attribute,
                    decode_attribute_proto(sub, depth + 1)?,
                    "NodeProto.attribute",
                )?;
            }
            7 => {
                expect_wire(wire, WireType::LengthDelimited, "NodeProto.domain")?;
                node.domain = r.read_string()?;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(node)
}

fn decode_attribute_proto(bytes: &[u8], depth: usize) -> Result<OnnxAttributeProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut attr = OnnxAttributeProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "AttributeProto.name")?;
                attr.name = r.read_string()?;
            }
            2 => {
                expect_wire(wire, WireType::Fixed32, "AttributeProto.f")?;
                attr.f = Some(r.read_f32()?);
            }
            3 => {
                expect_wire(wire, WireType::Varint, "AttributeProto.i")?;
                attr.i = Some(r.read_varint()? as i64);
            }
            4 => {
                expect_wire(wire, WireType::LengthDelimited, "AttributeProto.s")?;
                attr.s = Some(r.read_bytes()?.to_vec());
            }
            5 => {
                expect_wire(wire, WireType::LengthDelimited, "AttributeProto.t")?;
                let sub = r.read_bytes()?;
                attr.t = Some(decode_tensor_proto(sub, depth + 1)?);
            }
            6 => {
                expect_wire(wire, WireType::LengthDelimited, "AttributeProto.g")?;
                let sub = r.read_bytes()?;
                attr.g = Some(Box::new(decode_graph_proto(sub, depth + 1)?));
            }
            7 => match wire {
                WireType::Fixed32 => {
                    push_capped(&mut attr.floats, r.read_f32()?, "AttributeProto.floats")?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_f32(sub, &mut attr.floats, "AttributeProto.floats")?;
                }
                other => {
                    bail!("Unexpected wire type {other:?} for AttributeProto.floats");
                }
            },
            8 => match wire {
                WireType::Varint => {
                    push_capped(
                        &mut attr.ints,
                        r.read_varint()? as i64,
                        "AttributeProto.ints",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_i64(sub, &mut attr.ints, "AttributeProto.ints")?;
                }
                other => {
                    bail!("Unexpected wire type {other:?} for AttributeProto.ints");
                }
            },
            9 => {
                expect_wire(wire, WireType::LengthDelimited, "AttributeProto.strings")?;
                push_capped(
                    &mut attr.strings,
                    r.read_bytes()?.to_vec(),
                    "AttributeProto.strings",
                )?;
            }
            10 => {
                expect_wire(wire, WireType::LengthDelimited, "AttributeProto.graphs")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut attr.graphs,
                    decode_graph_proto(sub, depth + 1)?,
                    "AttributeProto.graphs",
                )?;
            }
            20 => {
                expect_wire(wire, WireType::Varint, "AttributeProto.type")?;
                attr.attr_type = r.read_varint()? as i32;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(attr)
}

fn decode_tensor_proto(bytes: &[u8], depth: usize) -> Result<OnnxTensorProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut tensor = OnnxTensorProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => match wire {
                WireType::Varint => {
                    push_capped(
                        &mut tensor.dims,
                        r.read_varint()? as i64,
                        "TensorProto.dims",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_i64(sub, &mut tensor.dims, "TensorProto.dims")?;
                }
                other => bail!("Unexpected wire type {other:?} for TensorProto.dims"),
            },
            2 => {
                expect_wire(wire, WireType::Varint, "TensorProto.data_type")?;
                tensor.data_type = r.read_varint()? as i32;
            }
            3 => {
                expect_wire(wire, WireType::LengthDelimited, "TensorProto.segment")?;
                let _ = r.read_bytes()?;
                tensor.has_segment = true;
            }
            4 => match wire {
                WireType::Fixed32 => {
                    push_capped(
                        &mut tensor.float_data,
                        r.read_f32()?,
                        "TensorProto.float_data",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_f32(sub, &mut tensor.float_data, "TensorProto.float_data")?;
                }
                other => bail!("Unexpected wire type {other:?} for TensorProto.float_data"),
            },
            5 => match wire {
                WireType::Varint => {
                    push_capped(
                        &mut tensor.int32_data,
                        r.read_varint()? as i32,
                        "TensorProto.int32_data",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_i32(sub, &mut tensor.int32_data, "TensorProto.int32_data")?;
                }
                other => bail!("Unexpected wire type {other:?} for TensorProto.int32_data"),
            },
            7 => match wire {
                WireType::Varint => {
                    push_capped(
                        &mut tensor.int64_data,
                        r.read_varint()? as i64,
                        "TensorProto.int64_data",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_i64(sub, &mut tensor.int64_data, "TensorProto.int64_data")?;
                }
                other => bail!("Unexpected wire type {other:?} for TensorProto.int64_data"),
            },
            8 => {
                expect_wire(wire, WireType::LengthDelimited, "TensorProto.name")?;
                tensor.name = r.read_string()?;
            }
            9 => {
                expect_wire(wire, WireType::LengthDelimited, "TensorProto.raw_data")?;
                tensor.raw_data = r.read_bytes()?.to_vec();
            }
            10 => match wire {
                WireType::Fixed64 => {
                    push_capped(
                        &mut tensor.double_data,
                        r.read_f64()?,
                        "TensorProto.double_data",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_f64(sub, &mut tensor.double_data, "TensorProto.double_data")?;
                }
                other => bail!("Unexpected wire type {other:?} for TensorProto.double_data"),
            },
            11 => match wire {
                WireType::Varint => {
                    push_capped(
                        &mut tensor.uint64_data,
                        r.read_varint()?,
                        "TensorProto.uint64_data",
                    )?;
                }
                WireType::LengthDelimited => {
                    let sub = r.read_bytes()?;
                    read_packed_varints(sub, &mut tensor.uint64_data, "TensorProto.uint64_data")?;
                }
                other => bail!("Unexpected wire type {other:?} for TensorProto.uint64_data"),
            },
            13 => {
                expect_wire(wire, WireType::LengthDelimited, "TensorProto.external_data")?;
                let sub = r.read_bytes()?;
                let entry = decode_string_string_entry(sub, depth + 1)?;
                push_capped(
                    &mut tensor.external_data,
                    entry,
                    "TensorProto.external_data",
                )?;
            }
            14 => {
                expect_wire(wire, WireType::Varint, "TensorProto.data_location")?;
                tensor.data_location = r.read_varint()? as i32;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(tensor)
}

fn decode_string_string_entry(bytes: &[u8], depth: usize) -> Result<(String, String)> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut key = String::new();
    let mut value = String::new();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(
                    wire,
                    WireType::LengthDelimited,
                    "StringStringEntryProto.key",
                )?;
                key = r.read_string()?;
            }
            2 => {
                expect_wire(
                    wire,
                    WireType::LengthDelimited,
                    "StringStringEntryProto.value",
                )?;
                value = r.read_string()?;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok((key, value))
}

fn decode_value_info(bytes: &[u8], depth: usize) -> Result<OnnxValueInfoProto> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut vi = OnnxValueInfoProto::default();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "ValueInfoProto.name")?;
                vi.name = r.read_string()?;
            }
            2 => {
                expect_wire(wire, WireType::LengthDelimited, "ValueInfoProto.type")?;
                let sub = r.read_bytes()?;
                let (elem_type, dims) = decode_type_proto(sub, depth + 1)?;
                vi.elem_type = elem_type;
                vi.dims = dims;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(vi)
}

fn decode_type_proto(bytes: &[u8], depth: usize) -> Result<(i32, Option<Vec<OnnxDim>>)> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut elem_type = 0i32;
    let mut dims = None;
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "TypeProto.tensor_type")?;
                let sub = r.read_bytes()?;
                let (et, sh) = decode_tensor_type_proto(sub, depth + 1)?;
                elem_type = et;
                dims = sh;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok((elem_type, dims))
}

fn decode_tensor_type_proto(bytes: &[u8], depth: usize) -> Result<(i32, Option<Vec<OnnxDim>>)> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut elem_type = 0i32;
    let mut dims = None;
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::Varint, "TypeProto.Tensor.elem_type")?;
                elem_type = r.read_varint()? as i32;
            }
            2 => {
                expect_wire(wire, WireType::LengthDelimited, "TypeProto.Tensor.shape")?;
                let sub = r.read_bytes()?;
                dims = Some(decode_tensor_shape_proto(sub, depth + 1)?);
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok((elem_type, dims))
}

fn decode_tensor_shape_proto(bytes: &[u8], depth: usize) -> Result<Vec<OnnxDim>> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut dims = Vec::new();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::LengthDelimited, "TensorShapeProto.dim")?;
                let sub = r.read_bytes()?;
                push_capped(
                    &mut dims,
                    decode_dimension(sub, depth + 1)?,
                    "TensorShapeProto.dim",
                )?;
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(dims)
}

fn decode_dimension(bytes: &[u8], depth: usize) -> Result<OnnxDim> {
    check_depth(depth)?;
    let mut r = WireReader::new(bytes);
    let mut dim = OnnxDim::Unknown;
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => {
                expect_wire(wire, WireType::Varint, "Dimension.dim_value")?;
                dim = OnnxDim::Value(r.read_varint()? as i64);
            }
            2 => {
                expect_wire(wire, WireType::LengthDelimited, "Dimension.dim_param")?;
                dim = OnnxDim::Param(r.read_string()?);
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(dim)
}

/// Maps an ONNX `TensorProto.DataType` integer enum to CastForge [`DType`].
pub(crate) fn onnx_dtype_to_ir(code: i32) -> Result<DType> {
    match code {
        1 => Ok(DType::F32),
        2 => Ok(DType::U8),
        3 => Ok(DType::I8),
        4 => Ok(DType::U16),
        5 => Ok(DType::I16),
        6 => Ok(DType::I32),
        7 => Ok(DType::I64),
        9 => Ok(DType::I1),
        10 => Ok(DType::F16),
        11 => Ok(DType::F64),
        12 => Ok(DType::U32),
        13 => Ok(DType::U64),
        16 => Ok(DType::BF16),
        17 => Ok(DType::F8E4M3FN),
        19 => Ok(DType::F8E5M2),
        21 => Ok(DType::U4),
        22 => Ok(DType::I4),
        other => bail!("Unsupported ONNX TensorProto.DataType code {other}"),
    }
}

pub(crate) fn dtype_byte_width(dtype: &DType) -> usize {
    match dtype {
        DType::I1
        | DType::I4
        | DType::U4
        | DType::I8
        | DType::U8
        | DType::F8E4M3FN
        | DType::F8E5M2 => 1,
        DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 2,
        DType::I32 | DType::U32 | DType::F32 => 4,
        DType::I64 | DType::U64 | DType::F64 | DType::Index => 8,
        DType::QuantUniform { .. } => 1,
    }
}

/// Validates static ONNX dimensions against `TensorType::MAX_TENSOR_RANK` and
/// `TensorType::max_tensor_elements()`, returning the exact element count (returning `1` for 0-D
/// scalar tensors and `0` if any dim is `0`).
pub(crate) fn validate_static_dims(dims: &[i64], context: &str) -> Result<usize> {
    if dims.len() > TensorType::MAX_TENSOR_RANK {
        bail!(
            "ONNX {context} rank ({}) exceeds MAX_TENSOR_RANK ({})",
            dims.len(),
            TensorType::MAX_TENSOR_RANK
        );
    }
    let max_elems = TensorType::max_tensor_elements();
    let mut prod: i64 = 1;
    let mut has_zero = false;
    for &d in dims {
        if d < 0 {
            bail!("ONNX {context} has negative static dimension {d}");
        }
        if d == 0 {
            has_zero = true;
            continue;
        }
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| anyhow!("ONNX {context} element count overflow"))?;
        if prod > max_elems {
            bail!(
                "ONNX {context} element count ({prod}) exceeds MAX_TENSOR_ELEMENTS ({max_elems})"
            );
        }
    }
    if has_zero {
        return Ok(0);
    }
    usize::try_from(prod).map_err(|_| anyhow!("ONNX {context} element count overflows usize"))
}

/// Decodes an [`OnnxTensorProto`] into a CastForge [`TensorEntry`] plus optional small-integer
/// values (for shape/axis/split inference when the tensor is `I64` or `I32`).
#[cfg(test)]
pub(crate) fn decode_tensor_entry(
    tensor: &OnnxTensorProto,
    store_key: String,
) -> Result<(TensorEntry, Option<Vec<i64>>)> {
    decode_tensor_entry_with_base_dir(tensor, store_key, None)
}

/// Decodes an [`OnnxTensorProto`] with an optional canonicalized base directory for resolving
/// `TensorProto.data_location == EXTERNAL` sidecar weight files into lazy
/// [`TensorBacking::ExternalFile`] slices.
pub(crate) fn decode_tensor_entry_with_base_dir(
    tensor: &OnnxTensorProto,
    store_key: String,
    base_dir: Option<&Path>,
) -> Result<(TensorEntry, Option<Vec<i64>>)> {
    let label = if tensor.name.is_empty() {
        store_key.as_str()
    } else {
        tensor.name.as_str()
    };
    if tensor.has_segment {
        bail!("ONNX tensor `{label}` uses unsupported segmented storage (TensorProto.segment)");
    }
    let dtype =
        onnx_dtype_to_ir(tensor.data_type).map_err(|e| anyhow!("ONNX tensor `{label}`: {e}"))?;
    let num_elems = validate_static_dims(&tensor.dims, &format!("tensor `{label}`"))?;
    let is_4bit = matches!(tensor.data_type, 21 | 22);
    let elem_bytes = dtype_byte_width(&dtype);
    let expected_bytes = if is_4bit {
        num_elems.div_ceil(2)
    } else {
        num_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| anyhow!("ONNX tensor `{label}` byte length overflow"))?
    };
    let shape: Vec<Dim> = tensor.dims.iter().copied().map(Dim::Static).collect();
    let ty = TensorType::new(shape, dtype.clone());

    let (backing, const_ints) = match tensor.data_location {
        0 => {
            if !tensor.raw_data.is_empty() {
                if tensor.raw_data.len() != expected_bytes {
                    bail!(
                        "ONNX tensor `{label}` raw_data byte length ({}) does not match shape \
                         {:?} and dtype {} (expected {expected_bytes} bytes)",
                        tensor.raw_data.len(),
                        tensor.dims,
                        dtype
                    );
                }
                if is_4bit {
                    let unpacked =
                        unpack_4bit_nibbles(&tensor.raw_data, num_elems, tensor.data_type == 22);
                    (TensorBacking::InMemory(unpacked), None)
                } else {
                    decode_from_raw_bytes(&tensor.raw_data, &dtype, num_elems)
                }
            } else {
                decode_from_typed_fields(tensor, &dtype, num_elems, label)?
            }
        }
        1 => {
            let Some(canonical_base) = base_dir else {
                bail!(
                    "ONNX tensor `{label}` uses external data \
                     (TensorProto.data_location == 1 [EXTERNAL]), which requires loading the \
                     model from an on-disk file path rather than stdin or raw bytes"
                );
            };
            decode_external_tensor(
                tensor,
                canonical_base,
                &dtype,
                num_elems,
                expected_bytes,
                label,
            )?
        }
        other => {
            bail!(
                "ONNX tensor `{label}` uses unsupported external/non-default data \
                 (TensorProto.data_location == {other} [non-DEFAULT])"
            );
        }
    };

    let entry = TensorEntry {
        name: store_key,
        ty,
        backing,
    };
    Ok((entry, const_ints))
}

/// Resolves an ONNX `data_location == EXTERNAL` tensor into a lazy [`TensorBacking::ExternalFile`]
/// slice. Optional `checksum` metadata in `external_data` is intentionally ignored in this phase
/// (SHA-1 verification is out of scope).
fn decode_external_tensor(
    tensor: &OnnxTensorProto,
    canonical_base: &Path,
    dtype: &DType,
    num_elems: usize,
    expected_bytes: usize,
    label: &str,
) -> Result<(TensorBacking, Option<Vec<i64>>)> {
    let mut location: Option<&str> = None;
    let mut offset: Option<u64> = None;
    let mut length: Option<u64> = None;

    for (key, value) in &tensor.external_data {
        match key.as_str() {
            "location" => {
                if location.is_some() {
                    bail!("ONNX tensor `{label}` has duplicate external_data `location` metadata");
                }
                location = Some(value.as_str());
            }
            "offset" => {
                if offset.is_some() {
                    bail!("ONNX tensor `{label}` has duplicate external_data `offset` metadata");
                }
                let parsed = value.parse::<u64>().map_err(|e| {
                    anyhow!(
                        "ONNX tensor `{label}` has invalid external_data `offset` `{value}`: {e}"
                    )
                })?;
                offset = Some(parsed);
            }
            "length" => {
                if length.is_some() {
                    bail!("ONNX tensor `{label}` has duplicate external_data `length` metadata");
                }
                let parsed = value.parse::<u64>().map_err(|e| {
                    anyhow!(
                        "ONNX tensor `{label}` has invalid external_data `length` `{value}`: {e}"
                    )
                })?;
                length = Some(parsed);
            }
            // Optional `checksum` (SHA-1) is ignored in this phase; other keys are ignored.
            _ => {}
        }
    }

    let loc = location.ok_or_else(|| {
        anyhow!(
            "ONNX tensor `{label}` has data_location == EXTERNAL but is missing required \
             external_data `location`"
        )
    })?;

    let path = resolve_relative_file_in_dir(canonical_base, loc, "ONNX external data")
        .map_err(|e| anyhow!("ONNX tensor `{label}`: {e}"))?;

    let expected_bytes_u64 = u64::try_from(expected_bytes)
        .map_err(|_| anyhow!("ONNX tensor `{label}` byte length overflows u64"))?;
    let offset = offset.unwrap_or(0);
    let length = length.unwrap_or(expected_bytes_u64);
    if length != expected_bytes_u64 {
        bail!(
            "ONNX tensor `{label}` external_data length ({length}) does not match shape {:?} \
             and dtype {dtype} (expected {expected_bytes_u64} bytes)",
            tensor.dims
        );
    }
    let end = offset.checked_add(length).ok_or_else(|| {
        anyhow!(
            "ONNX tensor `{label}` external_data offset ({offset}) + length ({length}) \
             overflows u64"
        )
    })?;
    let meta = std::fs::metadata(&path).with_context(|| {
        format!(
            "ONNX tensor `{label}` failed to stat external data file `{}`",
            path.display()
        )
    })?;
    let file_len = meta.len();
    if end > file_len {
        bail!(
            "ONNX tensor `{label}` external_data range [{offset}..{end}) exceeds sidecar file \
             `{loc}` size ({file_len} bytes)"
        );
    }

    let const_ints = if matches!(dtype, DType::I64 | DType::I32) && num_elems <= 64 {
        if num_elems == 0 {
            Some(Vec::new())
        } else {
            let raw =
                TensorStore::read_external_slice(&path, offset, length).with_context(|| {
                    format!("ONNX tensor `{label}` failed to read small integer slice from `{loc}`")
                })?;
            let ints = match dtype {
                DType::I64 => raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect(),
                DType::I32 => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i64::from(i32::from_le_bytes(*c)))
                    .collect(),
                _ => Vec::new(),
            };
            Some(ints)
        }
    } else {
        None
    };

    if matches!(tensor.data_type, 21 | 22) {
        let raw = TensorStore::read_external_slice(&path, offset, length).with_context(|| {
            format!(
                "Failed to read external 4-bit ONNX tensor `{label}` from {}",
                path.display()
            )
        })?;
        let unpacked = unpack_4bit_nibbles(&raw, num_elems, tensor.data_type == 22);
        return Ok((TensorBacking::InMemory(unpacked), None));
    }

    Ok((
        TensorBacking::ExternalFile {
            path,
            offset,
            length,
        },
        const_ints,
    ))
}

/// Unpacks ONNX opset-21 nibble-packed 4-bit raw bytes (low nibble first) into 1 byte per
/// element. Signed `INT4` values (`-8..=7`) are sign-extended to `i8` bytes; unsigned `UINT4`
/// values (`0..=15`) are zero-extended.
pub(crate) fn unpack_4bit_nibbles(raw: &[u8], num_elems: usize, signed: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(num_elems);
    for &byte in raw {
        if out.len() >= num_elems {
            break;
        }
        let lo = byte & 0x0f;
        out.push(if signed {
            (((lo << 4) as i8) >> 4) as u8
        } else {
            lo
        });
        if out.len() >= num_elems {
            break;
        }
        let hi = (byte >> 4) & 0x0f;
        out.push(if signed {
            (((hi << 4) as i8) >> 4) as u8
        } else {
            hi
        });
    }
    out
}

/// Packs 1-byte-per-element 4-bit values (two's-complement `i8` bytes for `INT4` or `0..=15`
/// `u8` bytes for `UINT4`) into ONNX opset-21 low-nibble-first packed bytes of length
/// `unpacked.len().div_ceil(2)`.
pub(crate) fn pack_4bit_nibbles(unpacked: &[u8]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(unpacked.len().div_ceil(2));
    for chunk in unpacked.chunks(2) {
        let lo = chunk[0] & 0x0f;
        let hi = chunk.get(1).copied().unwrap_or(0) & 0x0f;
        packed.push(lo | (hi << 4));
    }
    packed
}

fn decode_from_raw_bytes(
    raw: &[u8],
    dtype: &DType,
    num_elems: usize,
) -> (TensorBacking, Option<Vec<i64>>) {
    match dtype {
        DType::F32 => {
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            (TensorBacking::F32Data(vals), None)
        }
        DType::I64 => {
            let ints = (num_elems <= 64).then(|| {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect()
            });
            (TensorBacking::InMemory(raw.to_vec()), ints)
        }
        DType::I32 => {
            let ints = (num_elems <= 64).then(|| {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i64::from(i32::from_le_bytes(*c)))
                    .collect()
            });
            (TensorBacking::InMemory(raw.to_vec()), ints)
        }
        _ => (TensorBacking::InMemory(raw.to_vec()), None),
    }
}

fn decode_from_typed_fields(
    tensor: &OnnxTensorProto,
    dtype: &DType,
    num_elems: usize,
    label: &str,
) -> Result<(TensorBacking, Option<Vec<i64>>)> {
    if num_elems == 0 {
        let backing = if *dtype == DType::F32 {
            TensorBacking::F32Data(Vec::new())
        } else {
            TensorBacking::InMemory(Vec::new())
        };
        return Ok((backing, Some(Vec::new())));
    }
    match dtype {
        DType::F32 => {
            if tensor.float_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` float_data length ({}) != expected {num_elems}",
                    tensor.float_data.len()
                );
            }
            Ok((TensorBacking::F32Data(tensor.float_data.clone()), None))
        }
        DType::F64 => {
            if tensor.double_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` double_data length ({}) != expected {num_elems}",
                    tensor.double_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems * 8);
            for &v in &tensor.double_data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok((TensorBacking::InMemory(raw), None))
        }
        DType::I64 => {
            if tensor.int64_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` int64_data length ({}) != expected {num_elems}",
                    tensor.int64_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems * 8);
            for &v in &tensor.int64_data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let ints = (num_elems <= 64).then(|| tensor.int64_data.clone());
            Ok((TensorBacking::InMemory(raw), ints))
        }
        DType::U64 => {
            if tensor.uint64_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` uint64_data length ({}) != expected {num_elems}",
                    tensor.uint64_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems * 8);
            for &v in &tensor.uint64_data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok((TensorBacking::InMemory(raw), None))
        }
        DType::U32 => {
            if tensor.uint64_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` uint64_data length ({}) != expected {num_elems}",
                    tensor.uint64_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems * 4);
            for &v in &tensor.uint64_data {
                raw.extend_from_slice(&(v as u32).to_le_bytes());
            }
            Ok((TensorBacking::InMemory(raw), None))
        }
        DType::I32 => {
            if tensor.int32_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` int32_data length ({}) != expected {num_elems}",
                    tensor.int32_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems * 4);
            for &v in &tensor.int32_data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let ints = (num_elems <= 64)
                .then(|| tensor.int32_data.iter().map(|&v| i64::from(v)).collect());
            Ok((TensorBacking::InMemory(raw), ints))
        }
        DType::F16 | DType::BF16 | DType::U16 | DType::I16 => {
            if tensor.int32_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` int32_data length ({}) != expected {num_elems}",
                    tensor.int32_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems * 2);
            for &v in &tensor.int32_data {
                raw.extend_from_slice(&(v as u16).to_le_bytes());
            }
            Ok((TensorBacking::InMemory(raw), None))
        }
        DType::I4 | DType::U4 => {
            let signed = tensor.data_type == 22;
            let packed_len = num_elems.div_ceil(2);
            if tensor.int32_data.len() == num_elems {
                let mut raw = Vec::with_capacity(num_elems);
                for &v in &tensor.int32_data {
                    let nib = (v & 0x0f) as u8;
                    let b = if signed {
                        (((nib << 4) as i8) >> 4) as u8
                    } else {
                        nib
                    };
                    raw.push(b);
                }
                Ok((TensorBacking::InMemory(raw), None))
            } else if tensor.int32_data.len() == packed_len {
                let packed: Vec<u8> = tensor.int32_data.iter().map(|&v| v as u8).collect();
                let raw = unpack_4bit_nibbles(&packed, num_elems, signed);
                Ok((TensorBacking::InMemory(raw), None))
            } else {
                bail!(
                    "ONNX tensor `{label}` int32_data length ({}) != expected {num_elems} \
                     (or packed {packed_len})",
                    tensor.int32_data.len()
                );
            }
        }
        DType::I8 | DType::U8 | DType::I1 | DType::F8E4M3FN | DType::F8E5M2 => {
            if tensor.int32_data.len() != num_elems {
                bail!(
                    "ONNX tensor `{label}` int32_data length ({}) != expected {num_elems}",
                    tensor.int32_data.len()
                );
            }
            let mut raw = Vec::with_capacity(num_elems);
            for &v in &tensor.int32_data {
                let b = if *dtype == DType::I1 {
                    u8::from(v != 0)
                } else {
                    v as u8
                };
                raw.push(b);
            }
            Ok((TensorBacking::InMemory(raw), None))
        }
        other => bail!("ONNX tensor `{label}` has unsupported dtype {other}"),
    }
}

/// Maps a CastForge [`DType`] to the corresponding ONNX `TensorProto.DataType` integer enum.
pub(crate) fn ir_dtype_to_onnx(dtype: &DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(1),
        DType::U8 => Ok(2),
        DType::I8 => Ok(3),
        DType::U16 => Ok(4),
        DType::I16 => Ok(5),
        DType::I32 => Ok(6),
        DType::I64 => Ok(7),
        DType::I1 => Ok(9),
        DType::F16 => Ok(10),
        DType::F64 => Ok(11),
        DType::U32 => Ok(12),
        DType::U64 => Ok(13),
        DType::BF16 => Ok(16),
        DType::F8E4M3FN => Ok(17),
        DType::F8E5M2 => Ok(19),
        DType::U4 => Ok(21),
        DType::I4 => Ok(22),
        other => bail!("Unsupported dtype `{other}` for binary ONNX protobuf export"),
    }
}

/// Pure-Rust protobuf v3 wire writer.
#[derive(Default)]
struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    fn write_varint(&mut self, mut val: u64) {
        loop {
            let mut b = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                b |= 0x80;
            }
            self.buf.push(b);
            if val == 0 {
                break;
            }
        }
    }

    fn write_tag(&mut self, field: u32, wire: WireType) {
        self.write_varint((u64::from(field) << 3) | (wire as u64));
    }

    fn write_i64(&mut self, field: u32, val: i64) {
        self.write_tag(field, WireType::Varint);
        self.write_varint(val as u64);
    }

    fn write_i32(&mut self, field: u32, val: i32) {
        self.write_tag(field, WireType::Varint);
        self.write_varint(i64::from(val) as u64);
    }

    fn write_f32(&mut self, field: u32, val: f32) {
        self.write_tag(field, WireType::Fixed32);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_bytes(&mut self, field: u32, data: &[u8]) {
        self.write_tag(field, WireType::LengthDelimited);
        self.write_varint(data.len() as u64);
        self.buf.extend_from_slice(data);
    }

    fn write_string(&mut self, field: u32, s: &str) {
        self.write_bytes(field, s.as_bytes());
    }

    pub(crate) fn write_packed_i64(&mut self, field: u32, vals: &[i64]) {
        if vals.is_empty() {
            return;
        }
        let mut packed = WireWriter::new();
        for &v in vals {
            packed.write_varint(v as u64);
        }
        self.write_bytes(field, &packed.into_bytes());
    }

    pub(crate) fn write_packed_i32(&mut self, field: u32, vals: &[i32]) {
        if vals.is_empty() {
            return;
        }
        let mut packed = WireWriter::new();
        for &v in vals {
            packed.write_varint(i64::from(v) as u64);
        }
        self.write_bytes(field, &packed.into_bytes());
    }

    pub(crate) fn write_packed_u64(&mut self, field: u32, vals: &[u64]) {
        if vals.is_empty() {
            return;
        }
        let mut packed = WireWriter::new();
        for &v in vals {
            packed.write_varint(v);
        }
        self.write_bytes(field, &packed.into_bytes());
    }

    pub(crate) fn write_packed_f32(&mut self, field: u32, vals: &[f32]) {
        if vals.is_empty() {
            return;
        }
        let mut packed = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            packed.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(field, &packed);
    }

    pub(crate) fn write_packed_f64(&mut self, field: u32, vals: &[f64]) {
        if vals.is_empty() {
            return;
        }
        let mut packed = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            packed.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(field, &packed);
    }
}

/// Encodes an [`OnnxModelProto`] into standard binary ONNX protobuf v3 bytes.
pub(crate) fn encode_model_proto(model: &OnnxModelProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    if model.ir_version != 0 {
        w.write_i64(1, model.ir_version);
    }
    if !model.producer_name.is_empty() {
        w.write_string(2, &model.producer_name);
    }
    if !model.domain.is_empty() {
        w.write_string(4, &model.domain);
    }
    if model.model_version != 0 {
        w.write_i64(5, model.model_version);
    }
    if let Some(graph) = &model.graph {
        w.write_bytes(7, &encode_graph_proto(graph));
    }
    for opset in &model.opset_import {
        w.write_bytes(8, &encode_opset_id(opset));
    }
    w.into_bytes()
}

fn encode_opset_id(opset: &OnnxOpsetIdProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    if !opset.domain.is_empty() {
        w.write_string(1, &opset.domain);
    }
    if opset.version != 0 {
        w.write_i64(2, opset.version);
    }
    w.into_bytes()
}

fn encode_graph_proto(graph: &OnnxGraphProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    for node in &graph.node {
        w.write_bytes(1, &encode_node_proto(node));
    }
    if !graph.name.is_empty() {
        w.write_string(2, &graph.name);
    }
    for init in &graph.initializer {
        w.write_bytes(5, &encode_tensor_proto(init));
    }
    for inp in &graph.input {
        w.write_bytes(11, &encode_value_info(inp));
    }
    for out in &graph.output {
        w.write_bytes(12, &encode_value_info(out));
    }
    for vi in &graph.value_info {
        w.write_bytes(13, &encode_value_info(vi));
    }
    w.into_bytes()
}

fn encode_node_proto(node: &OnnxNodeProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    for inp in &node.input {
        w.write_string(1, inp);
    }
    for out in &node.output {
        w.write_string(2, out);
    }
    if !node.name.is_empty() {
        w.write_string(3, &node.name);
    }
    if !node.op_type.is_empty() {
        w.write_string(4, &node.op_type);
    }
    for attr in &node.attribute {
        w.write_bytes(5, &encode_attribute_proto(attr));
    }
    if !node.domain.is_empty() {
        w.write_string(7, &node.domain);
    }
    w.into_bytes()
}

fn encode_attribute_proto(attr: &OnnxAttributeProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    if !attr.name.is_empty() {
        w.write_string(1, &attr.name);
    }
    if let Some(f) = attr.f {
        w.write_f32(2, f);
    }
    if let Some(i) = attr.i {
        w.write_i64(3, i);
    }
    if let Some(s) = &attr.s {
        w.write_bytes(4, s);
    }
    if let Some(t) = &attr.t {
        w.write_bytes(5, &encode_tensor_proto(t));
    }
    if let Some(g) = &attr.g {
        w.write_bytes(6, &encode_graph_proto(g));
    }
    w.write_packed_f32(7, &attr.floats);
    w.write_packed_i64(8, &attr.ints);
    for s in &attr.strings {
        w.write_bytes(9, s);
    }
    for g in &attr.graphs {
        w.write_bytes(10, &encode_graph_proto(g));
    }
    if attr.attr_type != 0 {
        w.write_i32(20, attr.attr_type);
    }
    w.into_bytes()
}

fn encode_tensor_proto(tensor: &OnnxTensorProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    w.write_packed_i64(1, &tensor.dims);
    if tensor.data_type != 0 {
        w.write_i32(2, tensor.data_type);
    }
    w.write_packed_f32(4, &tensor.float_data);
    w.write_packed_i32(5, &tensor.int32_data);
    w.write_packed_i64(7, &tensor.int64_data);
    if !tensor.name.is_empty() {
        w.write_string(8, &tensor.name);
    }
    if !tensor.raw_data.is_empty() {
        w.write_bytes(9, &tensor.raw_data);
    }
    w.write_packed_f64(10, &tensor.double_data);
    w.write_packed_u64(11, &tensor.uint64_data);
    for (key, value) in &tensor.external_data {
        let mut entry = WireWriter::new();
        if !key.is_empty() {
            entry.write_string(1, key);
        }
        if !value.is_empty() {
            entry.write_string(2, value);
        }
        w.write_bytes(13, &entry.into_bytes());
    }
    if tensor.data_location != 0 {
        w.write_i32(14, tensor.data_location);
    }
    w.into_bytes()
}

fn encode_value_info(vi: &OnnxValueInfoProto) -> Vec<u8> {
    let mut w = WireWriter::new();
    if !vi.name.is_empty() {
        w.write_string(1, &vi.name);
    }
    if vi.elem_type != 0 || vi.dims.is_some() {
        let mut tensor_ty = WireWriter::new();
        if vi.elem_type != 0 {
            tensor_ty.write_i32(1, vi.elem_type);
        }
        if let Some(dims) = &vi.dims {
            let mut shape_w = WireWriter::new();
            for d in dims {
                let mut dim_w = WireWriter::new();
                match d {
                    OnnxDim::Value(v) => dim_w.write_i64(1, *v),
                    OnnxDim::Param(p) => dim_w.write_string(2, p),
                    OnnxDim::Unknown => {}
                }
                shape_w.write_bytes(1, &dim_w.into_bytes());
            }
            tensor_ty.write_bytes(2, &shape_w.into_bytes());
        }
        let mut type_w = WireWriter::new();
        type_w.write_bytes(1, &tensor_ty.into_bytes());
        w.write_bytes(2, &type_w.into_bytes());
    }
    w.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

    fn enc_varint(buf: &mut Vec<u8>, mut val: u64) {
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

    fn enc_tag(buf: &mut Vec<u8>, field: u32, wire: u32) {
        enc_varint(buf, u64::from((field << 3) | wire));
    }

    fn enc_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        enc_tag(buf, field, 2);
        enc_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    fn enc_tensor(
        name: &str,
        dims: &[i64],
        data_type: i32,
        raw_data: Option<&[u8]>,
        extra: impl FnOnce(&mut Vec<u8>),
    ) -> Vec<u8> {
        let mut t = Vec::new();
        let mut packed_dims = Vec::new();
        for &d in dims {
            enc_varint(&mut packed_dims, d as u64);
        }
        if !packed_dims.is_empty() {
            enc_bytes(&mut t, 1, &packed_dims);
        }
        enc_tag(&mut t, 2, 0);
        enc_varint(&mut t, data_type as u64);
        enc_bytes(&mut t, 8, name.as_bytes());
        if let Some(raw) = raw_data {
            enc_bytes(&mut t, 9, raw);
        }
        extra(&mut t);
        t
    }

    #[test]
    fn test_decode_raw_data_and_typed_fields_all_dtypes() {
        // 1. F32 via raw_data and float_data
        let f32_vals = [1.5_f32, -2.25, 0.0, 42.0];
        let mut f32_raw = Vec::new();
        for v in f32_vals {
            f32_raw.extend_from_slice(&v.to_le_bytes());
        }
        let tp_raw = decode_tensor_proto(
            &enc_tensor("w_f32_raw", &[2, 2], 1, Some(&f32_raw), |_| {}),
            0,
        )
        .expect("decode f32 raw");
        let (entry, _) = decode_tensor_entry(&tp_raw, "w_f32_raw".into()).expect("entry");
        assert_eq!(entry.ty.dtype, DType::F32);
        assert_eq!(entry.as_f32_slice(), Some(&f32_vals[..]));

        let tp_typed = decode_tensor_proto(
            &enc_tensor("w_f32_typed", &[4], 1, None, |t| {
                enc_bytes(t, 4, &f32_raw);
            }),
            0,
        )
        .expect("decode f32 float_data");
        let (entry, _) = decode_tensor_entry(&tp_typed, "w_f32_typed".into()).expect("entry");
        assert_eq!(entry.as_f32_slice(), Some(&f32_vals[..]));

        // 2. F16 via raw_data and int32_data
        let f16_bits = [f32_to_f16_bits(1.25), f32_to_f16_bits(-3.5)];
        let mut f16_raw = Vec::new();
        for b in f16_bits {
            f16_raw.extend_from_slice(&b.to_le_bytes());
        }
        let tp_f16 = decode_tensor_proto(&enc_tensor("w_f16", &[2], 10, Some(&f16_raw), |_| {}), 0)
            .expect("decode f16 raw");
        let (entry, _) = decode_tensor_entry(&tp_f16, "w_f16".into()).expect("entry");
        assert_eq!(entry.ty.dtype, DType::F16);
        assert_eq!(entry.backing, TensorBacking::InMemory(f16_raw.clone()));
        assert_eq!(f16_bits_to_f32(f16_bits[0]), 1.25);

        let tp_f16_i32 = decode_tensor_proto(
            &enc_tensor("w_f16_i32", &[2], 10, None, |t| {
                let mut packed = Vec::new();
                for b in f16_bits {
                    enc_varint(&mut packed, u64::from(b));
                }
                enc_bytes(t, 5, &packed);
            }),
            0,
        )
        .expect("decode f16 int32_data");
        let (entry, _) = decode_tensor_entry(&tp_f16_i32, "w_f16_i32".into()).expect("entry");
        assert_eq!(entry.backing, TensorBacking::InMemory(f16_raw));

        // 3. BF16 via raw_data
        let bf16_bits = [f32_to_bf16_bits(2.0), f32_to_bf16_bits(-0.5)];
        let mut bf16_raw = Vec::new();
        for b in bf16_bits {
            bf16_raw.extend_from_slice(&b.to_le_bytes());
        }
        let tp_bf16 =
            decode_tensor_proto(&enc_tensor("w_bf16", &[2], 16, Some(&bf16_raw), |_| {}), 0)
                .expect("decode bf16");
        let (entry, _) = decode_tensor_entry(&tp_bf16, "w_bf16".into()).expect("entry");
        assert_eq!(entry.ty.dtype, DType::BF16);
        assert_eq!(entry.backing, TensorBacking::InMemory(bf16_raw));
        assert_eq!(bf16_bits_to_f32(bf16_bits[1]), -0.5);

        // 4. I8 via int32_data
        let tp_i8 = decode_tensor_proto(
            &enc_tensor("w_i8", &[3], 3, None, |t| {
                for &v in &[-128_i32, 0, 127] {
                    enc_tag(t, 5, 0);
                    enc_varint(t, v as u64);
                }
            }),
            0,
        )
        .expect("decode i8");
        let (entry, _) = decode_tensor_entry(&tp_i8, "w_i8".into()).expect("entry");
        assert_eq!(entry.ty.dtype, DType::I8);
        assert_eq!(
            entry.backing,
            TensorBacking::InMemory(vec![0x80, 0x00, 0x7f])
        );

        // 5. I32 via int32_data (packed)
        let tp_i32 = decode_tensor_proto(
            &enc_tensor("w_i32", &[2], 6, None, |t| {
                let mut packed = Vec::new();
                enc_varint(&mut packed, (-7_i32) as u64);
                enc_varint(&mut packed, 1024_u64);
                enc_bytes(t, 5, &packed);
            }),
            0,
        )
        .expect("decode i32");
        let (entry, ints) = decode_tensor_entry(&tp_i32, "w_i32".into()).expect("entry");
        assert_eq!(entry.ty.dtype, DType::I32);
        assert_eq!(ints, Some(vec![-7, 1024]));

        // 6. I64 via int64_data (packed) and raw_data
        let tp_i64 = decode_tensor_proto(
            &enc_tensor("w_i64", &[3], 7, None, |t| {
                let mut packed = Vec::new();
                for &v in &[2_i64, -1, 8] {
                    enc_varint(&mut packed, v as u64);
                }
                enc_bytes(t, 7, &packed);
            }),
            0,
        )
        .expect("decode i64");
        let (entry, ints) = decode_tensor_entry(&tp_i64, "w_i64".into()).expect("entry");
        assert_eq!(entry.ty.dtype, DType::I64);
        assert_eq!(ints, Some(vec![2, -1, 8]));
    }

    #[test]
    fn test_malformed_truncated_external_and_oversized_errors() {
        // Empty payload
        assert!(decode_model_proto(&[]).is_err());

        // Truncated varint
        assert!(decode_model_proto(&[0x08, 0x80]).is_err());

        // Length-delimited field exceeding buffer
        assert!(decode_model_proto(&[0x3a, 0x7f, 0x01, 0x02]).is_err());

        // Invalid wire type (group start = 3)
        assert!(decode_model_proto(&[(1 << 3) | 3]).is_err());

        // External data_location == 1 returns descriptive error naming tensor
        let ext_bytes = enc_tensor("huge_weight", &[4], 1, None, |t| {
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_ext = decode_tensor_proto(&ext_bytes, 0).expect("proto decodes");
        let err = decode_tensor_entry(&tp_ext, "huge_weight".into())
            .expect_err("external data must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("huge_weight"),
            "error should name tensor: {msg}"
        );
        assert!(
            msg.contains("EXTERNAL"),
            "error should mention EXTERNAL: {msg}"
        );

        // Oversized tensor shape rejected
        let big_bytes = enc_tensor("oversized", &[100_000, 100_000], 1, None, |_| {});
        let tp_big = decode_tensor_proto(&big_bytes, 0).expect("proto decodes");
        let err = decode_tensor_entry(&tp_big, "oversized".into())
            .expect_err("oversized tensor must fail");
        assert!(err.to_string().contains("MAX_TENSOR_ELEMENTS"));

        // Unknown fields are skipped safely
        let mut model = Vec::new();
        enc_tag(&mut model, 99, 0);
        enc_varint(&mut model, 12345);
        enc_tag(&mut model, 100, 1);
        model.extend_from_slice(&42.0_f64.to_le_bytes());
        enc_bytes(&mut model, 101, b"unknown_payload");
        enc_tag(&mut model, 102, 5);
        model.extend_from_slice(&1.0_f32.to_le_bytes());
        enc_tag(&mut model, 1, 0);
        enc_varint(&mut model, 9);
        let decoded = decode_model_proto(&model).expect("unknown fields skipped");
        assert_eq!(decoded.ir_version, 9);

        // Non-DEFAULT data_location (e.g., 2) is rejected
        let non_default_loc = enc_tensor("bad_loc", &[2], 1, None, |t| {
            enc_tag(t, 14, 0);
            enc_varint(t, 2);
        });
        let tp_loc = decode_tensor_proto(&non_default_loc, 0).expect("proto decodes");
        let loc_err = decode_tensor_entry(&tp_loc, "bad_loc".into())
            .expect_err("non-DEFAULT data_location must fail");
        assert!(loc_err.to_string().contains("data_location"));

        // Segmented tensor (field 3) is rejected
        let seg_bytes = enc_tensor("segmented", &[4], 1, None, |t| {
            let mut seg = Vec::new();
            enc_tag(&mut seg, 1, 0);
            enc_varint(&mut seg, 0);
            enc_tag(&mut seg, 2, 0);
            enc_varint(&mut seg, 3);
            enc_bytes(t, 3, &seg);
        });
        let tp_seg = decode_tensor_proto(&seg_bytes, 0).expect("proto decodes");
        let seg_err = decode_tensor_entry(&tp_seg, "segmented".into())
            .expect_err("segmented tensor must fail");
        assert!(seg_err.to_string().contains("segment"));

        // Unpacked repeated field cap is enforced
        let mut unpacked = Vec::new();
        for _ in 0..=MAX_REPEATED_ITEMS {
            unpacked.push((1 << 3) as u8);
            unpacked.push(1);
        }
        let cap_err = decode_tensor_proto(&unpacked, 0).expect_err("unpacked cap must trigger");
        assert!(
            cap_err.to_string().contains("MAX_REPEATED_ITEMS")
                || cap_err.to_string().contains("maximum repeated item limit")
        );
    }

    fn enc_ext_kv(buf: &mut Vec<u8>, key: &str, val: &str) {
        let mut kv = Vec::new();
        enc_bytes(&mut kv, 1, key.as_bytes());
        enc_bytes(&mut kv, 2, val.as_bytes());
        enc_bytes(buf, 13, &kv);
    }

    #[test]
    fn test_decode_external_data_field13_and_validation() {
        let dir =
            std::env::temp_dir().join(format!("castforge_onnx_proto_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let canonical_dir = std::fs::canonicalize(&dir).expect("canonicalize temp dir");

        let sidecar = canonical_dir.join("weights.bin");
        let mut payload = vec![0u8; 8];
        for v in [1.5_f32, -2.25_f32, 3.0_f32] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let i64_offset = payload.len();
        for v in [2_i64, 3_i64] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&sidecar, &payload).expect("write sidecar");

        // Valid external tensor with location, offset, length, and ignored checksum
        let ext_f32 = enc_tensor("ext_w", &[3], 1, None, |t| {
            enc_ext_kv(t, "location", "weights.bin");
            enc_ext_kv(t, "offset", "8");
            enc_ext_kv(t, "length", "12");
            enc_ext_kv(t, "checksum", "deadbeef");
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_f32 = decode_tensor_proto(&ext_f32, 0).expect("decode external f32");
        assert_eq!(tp_f32.external_data.len(), 4);
        assert_eq!(
            tp_f32.external_data[0],
            ("location".to_string(), "weights.bin".to_string())
        );
        let (entry, ints) =
            decode_tensor_entry_with_base_dir(&tp_f32, "ext_w".into(), Some(&canonical_dir))
                .expect("decode external f32 entry");
        assert!(ints.is_none());
        assert_eq!(entry.backing.materialized_bytes(), 0);
        assert_eq!(
            entry.backing,
            TensorBacking::ExternalFile {
                path: sidecar,
                offset: 8,
                length: 12,
            }
        );

        // Small I64 external tensor populates const_ints while staying ExternalFile
        let ext_i64 = enc_tensor("ext_shape", &[2], 7, None, |t| {
            enc_ext_kv(t, "location", "weights.bin");
            enc_ext_kv(t, "offset", &i64_offset.to_string());
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_i64 = decode_tensor_proto(&ext_i64, 0).expect("decode external i64");
        let (i64_entry, ints) =
            decode_tensor_entry_with_base_dir(&tp_i64, "ext_shape".into(), Some(&canonical_dir))
                .expect("decode external i64 entry");
        assert_eq!(ints, Some(vec![2, 3]));
        assert_eq!(i64_entry.backing.materialized_bytes(), 0);
        assert!(matches!(
            i64_entry.backing,
            TensorBacking::ExternalFile { .. }
        ));

        // Missing location error
        let missing_loc = enc_tensor("no_loc", &[2], 1, None, |t| {
            enc_ext_kv(t, "offset", "0");
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_missing = decode_tensor_proto(&missing_loc, 0).expect("proto decodes");
        let err =
            decode_tensor_entry_with_base_dir(&tp_missing, "no_loc".into(), Some(&canonical_dir))
                .expect_err("missing location must fail");
        assert!(err.to_string().contains("no_loc"));
        assert!(err.to_string().contains("location"));

        // Duplicate location error
        let dup_loc = enc_tensor("dup_loc", &[2], 1, None, |t| {
            enc_ext_kv(t, "location", "weights.bin");
            enc_ext_kv(t, "location", "weights.bin");
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_dup = decode_tensor_proto(&dup_loc, 0).expect("proto decodes");
        let err =
            decode_tensor_entry_with_base_dir(&tp_dup, "dup_loc".into(), Some(&canonical_dir))
                .expect_err("duplicate location must fail");
        assert!(err.to_string().contains("dup_loc"));
        assert!(err.to_string().contains("duplicate"));

        // Mismatched length error
        let bad_len = enc_tensor("bad_len", &[3], 1, None, |t| {
            enc_ext_kv(t, "location", "weights.bin");
            enc_ext_kv(t, "offset", "0");
            enc_ext_kv(t, "length", "4");
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_bad_len = decode_tensor_proto(&bad_len, 0).expect("proto decodes");
        let err =
            decode_tensor_entry_with_base_dir(&tp_bad_len, "bad_len".into(), Some(&canonical_dir))
                .expect_err("mismatched length must fail");
        assert!(err.to_string().contains("bad_len"));

        // Offset + length u64 overflow error
        let overflow = enc_tensor("overflow_t", &[2], 1, None, |t| {
            enc_ext_kv(t, "location", "weights.bin");
            enc_ext_kv(t, "offset", &u64::MAX.to_string());
            enc_ext_kv(t, "length", "8");
            enc_tag(t, 14, 0);
            enc_varint(t, 1);
        });
        let tp_overflow = decode_tensor_proto(&overflow, 0).expect("proto decodes");
        let err = decode_tensor_entry_with_base_dir(
            &tp_overflow,
            "overflow_t".into(),
            Some(&canonical_dir),
        )
        .expect_err("offset overflow must fail");
        assert!(err.to_string().contains("overflow"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_encode_decode_model_proto_roundtrip_and_dtypes() {
        for dt in [
            DType::F32,
            DType::U8,
            DType::I8,
            DType::U16,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::I1,
            DType::F16,
            DType::F64,
            DType::U32,
            DType::U64,
            DType::BF16,
            DType::F8E4M3FN,
            DType::F8E5M2,
            DType::U4,
            DType::I4,
        ] {
            let code = ir_dtype_to_onnx(&dt).expect("supported dtype");
            assert_eq!(onnx_dtype_to_ir(code).expect("round-trip dtype"), dt);
        }
        assert_eq!(ir_dtype_to_onnx(&DType::U4).expect("UINT4"), 21);
        assert_eq!(ir_dtype_to_onnx(&DType::I4).expect("INT4"), 22);
        assert!(ir_dtype_to_onnx(&DType::Index).is_err());

        let model = OnnxModelProto {
            ir_version: 9,
            producer_name: "castforge".to_string(),
            domain: "ai.castforge".to_string(),
            model_version: 2,
            opset_import: vec![OnnxOpsetIdProto {
                domain: String::new(),
                version: 18,
            }],
            graph: Some(OnnxGraphProto {
                name: "rt_graph".to_string(),
                input: vec![OnnxValueInfoProto {
                    name: "x".to_string(),
                    elem_type: 1,
                    dims: Some(vec![
                        OnnxDim::Param("B".to_string()),
                        OnnxDim::Value(4),
                        OnnxDim::Unknown,
                    ]),
                }],
                output: vec![OnnxValueInfoProto {
                    name: "y".to_string(),
                    elem_type: 1,
                    dims: Some(vec![OnnxDim::Value(2), OnnxDim::Value(4)]),
                }],
                value_info: vec![OnnxValueInfoProto {
                    name: "h".to_string(),
                    elem_type: 1,
                    dims: Some(vec![OnnxDim::Value(2), OnnxDim::Value(4)]),
                }],
                initializer: vec![OnnxTensorProto {
                    name: "w".to_string(),
                    dims: vec![4],
                    data_type: 1,
                    raw_data: [1.0_f32, 2.0, 3.0, 4.0]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                    ..Default::default()
                }],
                node: vec![OnnxNodeProto {
                    input: vec!["x".to_string(), "w".to_string()],
                    output: vec!["y".to_string()],
                    name: "add_0".to_string(),
                    op_type: "Add".to_string(),
                    domain: String::new(),
                    attribute: vec![
                        OnnxAttributeProto {
                            name: "axis".to_string(),
                            attr_type: 2,
                            i: Some(-1),
                            ..Default::default()
                        },
                        OnnxAttributeProto {
                            name: "alpha".to_string(),
                            attr_type: 1,
                            f: Some(0.5),
                            ..Default::default()
                        },
                        OnnxAttributeProto {
                            name: "perm".to_string(),
                            attr_type: 7,
                            ints: vec![1, 0],
                            ..Default::default()
                        },
                        OnnxAttributeProto {
                            name: "mode".to_string(),
                            attr_type: 3,
                            s: Some(b"constant".to_vec()),
                            ..Default::default()
                        },
                    ],
                }],
            }),
        };

        let encoded = encode_model_proto(&model);
        let decoded = decode_model_proto(&encoded).expect("decode encoded model");
        assert_eq!(decoded.ir_version, 9);
        assert_eq!(decoded.producer_name, "castforge");
        assert_eq!(decoded.domain, "ai.castforge");
        assert_eq!(decoded.model_version, 2);
        assert_eq!(decoded.opset_import.len(), 1);
        assert_eq!(decoded.opset_import[0].version, 18);

        let g = decoded.graph.expect("graph present");
        assert_eq!(g.name, "rt_graph");
        assert_eq!(g.input.len(), 1);
        assert_eq!(g.output.len(), 1);
        assert_eq!(g.value_info.len(), 1);
        assert_eq!(g.initializer.len(), 1);
        assert_eq!(g.initializer[0].dims, vec![4]);
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].attribute.len(), 4);
        assert_eq!(g.node[0].attribute[0].i, Some(-1));
        assert_eq!(g.node[0].attribute[1].f, Some(0.5));
        assert_eq!(g.node[0].attribute[2].ints, vec![1, 0]);
        assert_eq!(g.node[0].attribute[3].s.as_deref(), Some(&b"constant"[..]));
    }

    #[test]
    fn test_encode_decode_external_data_tensor_proto() {
        let model = OnnxModelProto {
            ir_version: 9,
            producer_name: "castforge".to_string(),
            domain: String::new(),
            model_version: 1,
            opset_import: vec![OnnxOpsetIdProto {
                domain: String::new(),
                version: 18,
            }],
            graph: Some(OnnxGraphProto {
                name: "ext_graph".to_string(),
                input: vec![],
                output: vec![],
                value_info: vec![],
                node: vec![],
                initializer: vec![OnnxTensorProto {
                    name: "big_weight".to_string(),
                    dims: vec![16, 32],
                    data_type: 1, // FLOAT
                    data_location: 1,
                    external_data: vec![
                        ("location".to_string(), "model.onnx.data".to_string()),
                        ("offset".to_string(), "4096".to_string()),
                        ("length".to_string(), "2048".to_string()),
                    ],
                    ..Default::default()
                }],
            }),
        };

        let encoded = encode_model_proto(&model);
        let decoded = decode_model_proto(&encoded).expect("decode external_data model");
        let g = decoded.graph.expect("graph present");
        assert_eq!(g.initializer.len(), 1);
        let init = &g.initializer[0];
        assert_eq!(init.name, "big_weight");
        assert_eq!(init.dims, vec![16, 32]);
        assert_eq!(init.data_type, 1);
        assert_eq!(init.data_location, 1);
        assert!(init.raw_data.is_empty());
        assert_eq!(
            init.external_data,
            vec![
                ("location".to_string(), "model.onnx.data".to_string()),
                ("offset".to_string(), "4096".to_string()),
                ("length".to_string(), "2048".to_string()),
            ]
        );
    }

    #[test]
    fn test_decode_attribute_subgraphs_and_max_proto_depth() {
        let leaf = OnnxGraphProto {
            name: "leaf_sub".to_string(),
            output: vec![OnnxValueInfoProto {
                name: "y".to_string(),
                elem_type: 1,
                dims: Some(vec![OnnxDim::Value(2)]),
            }],
            ..Default::default()
        };
        let model = OnnxModelProto {
            ir_version: 9,
            graph: Some(OnnxGraphProto {
                name: "parent".to_string(),
                node: vec![OnnxNodeProto {
                    op_type: "If".to_string(),
                    input: vec!["cond".to_string()],
                    output: vec!["out".to_string()],
                    attribute: vec![
                        OnnxAttributeProto {
                            name: "then_branch".to_string(),
                            attr_type: 5, // GRAPH
                            g: Some(Box::new(leaf.clone())),
                            ..Default::default()
                        },
                        OnnxAttributeProto {
                            name: "branches".to_string(),
                            attr_type: 10, // GRAPHS
                            graphs: vec![leaf.clone(), leaf],
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };

        let bytes = encode_model_proto(&model);
        let decoded = decode_model_proto(&bytes).expect("decode subgraph attributes");
        let root = decoded.graph.expect("root graph");
        let attrs = &root.node[0].attribute;
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs[0].g.as_ref().expect("g present").name, "leaf_sub");
        assert_eq!(attrs[1].graphs.len(), 2);
        assert_eq!(attrs[1].graphs[1].name, "leaf_sub");

        // Nest subgraphs beyond MAX_PROTO_DEPTH (each nesting adds 3 levels:
        // Graph -> Node -> Attribute -> Graph, so 24 nested graphs > 64).
        let mut cur = OnnxGraphProto {
            name: "deep_leaf".to_string(),
            ..Default::default()
        };
        for level in 0..24 {
            cur = OnnxGraphProto {
                name: format!("lvl_{level}"),
                node: vec![OnnxNodeProto {
                    op_type: "If".to_string(),
                    attribute: vec![OnnxAttributeProto {
                        name: "then_branch".to_string(),
                        attr_type: 5,
                        g: Some(Box::new(cur)),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            };
        }
        let deep_model = OnnxModelProto {
            ir_version: 9,
            graph: Some(cur),
            ..Default::default()
        };
        let deep_bytes = encode_model_proto(&deep_model);
        let err = decode_model_proto(&deep_bytes)
            .expect_err("subgraphs deeper than MAX_PROTO_DEPTH must fail");
        assert!(
            err.to_string().contains("nesting depth"),
            "unexpected depth error: {err}"
        );
    }

    #[test]
    fn test_decode_opset21_uint4_and_int4_nibble_unpacking() {
        assert_eq!(onnx_dtype_to_ir(21).expect("UINT4"), DType::U4);
        assert_eq!(onnx_dtype_to_ir(22).expect("INT4"), DType::I4);

        // UINT4 (code 21), odd element count 5: [1, 15, 0, 9, 7]
        // Packed low-nibble-first: 0xF1, 0x90, 0x07 (high nibble of last byte is padding)
        let u4_tensor = OnnxTensorProto {
            name: "u4_w".to_string(),
            dims: vec![5],
            data_type: 21,
            raw_data: vec![0xF1, 0x90, 0x07],
            ..Default::default()
        };
        let (u4_entry, _) =
            decode_tensor_entry(&u4_tensor, "u4_w".to_string()).expect("decode UINT4");
        assert_eq!(u4_entry.ty.dtype, DType::U4);
        assert_eq!(
            u4_entry.to_f32_vec().expect("u4 to f32"),
            vec![1.0, 15.0, 0.0, 9.0, 7.0]
        );

        // INT4 (code 22), even element count 4: [-8 (0x8), 7 (0x7), -1 (0xF), 0 (0x0)]
        // Packed low-nibble-first: 0x78, 0x0F
        let i4_tensor = OnnxTensorProto {
            name: "i4_w".to_string(),
            dims: vec![2, 2],
            data_type: 22,
            raw_data: vec![0x78, 0x0F],
            ..Default::default()
        };
        let (i4_entry, _) =
            decode_tensor_entry(&i4_tensor, "i4_w".to_string()).expect("decode INT4");
        assert_eq!(i4_entry.ty.dtype, DType::I4);
        assert_eq!(
            i4_entry.to_f32_vec().expect("i4 to f32"),
            vec![-8.0, 7.0, -1.0, 0.0]
        );
    }

    #[test]
    fn test_validate_static_dims_enforces_max_tensor_rank() {
        let mut at_limit = vec![1i64; TensorType::MAX_TENSOR_RANK - 1];
        at_limit.push(2);
        assert_eq!(
            validate_static_dims(&at_limit, "weight").expect("rank at limit must succeed"),
            2
        );

        let over_limit = vec![1i64; TensorType::MAX_TENSOR_RANK + 1];
        let err = validate_static_dims(&over_limit, "weight")
            .expect_err("rank exceeding MAX_TENSOR_RANK must fail");
        assert!(
            err.to_string().contains("MAX_TENSOR_RANK"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_binary_onnx_int4_and_uint4_roundtrip_odd_and_even() {
        use crate::formats::{
            OnnxExportOptions, OnnxExternalDataMode, export_onnx_binary_file_with_options,
            export_onnx_bytes, import_onnx_bytes, import_onnx_file,
        };

        // Direct nibble pack/unpack round-trips for odd (5) and even (4) counts.
        let u4_odd_unpacked = vec![1u8, 15, 0, 9, 7];
        let u4_odd_packed = pack_4bit_nibbles(&u4_odd_unpacked);
        assert_eq!(u4_odd_packed, vec![0xF1, 0x90, 0x07]);
        assert_eq!(
            unpack_4bit_nibbles(&u4_odd_packed, u4_odd_unpacked.len(), false),
            u4_odd_unpacked
        );

        let u4_even_unpacked = vec![0u8, 8, 15, 3];
        let u4_even_packed = pack_4bit_nibbles(&u4_even_unpacked);
        assert_eq!(u4_even_packed, vec![0x80, 0x3F]);
        assert_eq!(
            unpack_4bit_nibbles(&u4_even_packed, u4_even_unpacked.len(), false),
            u4_even_unpacked
        );

        let i4_even_unpacked: Vec<u8> = [-8i8, 7, -1, 0].into_iter().map(|v| v as u8).collect();
        let i4_even_packed = pack_4bit_nibbles(&i4_even_unpacked);
        assert_eq!(i4_even_packed, vec![0x78, 0x0F]);
        assert_eq!(
            unpack_4bit_nibbles(&i4_even_packed, i4_even_unpacked.len(), true),
            i4_even_unpacked
        );

        let i4_odd_unpacked: Vec<u8> = [-8i8, 7, -1, 0, -5].into_iter().map(|v| v as u8).collect();
        let i4_odd_packed = pack_4bit_nibbles(&i4_odd_unpacked);
        assert_eq!(i4_odd_packed, vec![0x78, 0x0F, 0x0B]);
        assert_eq!(
            unpack_4bit_nibbles(&i4_odd_packed, i4_odd_unpacked.len(), true),
            i4_odd_unpacked
        );

        // Build binary ONNX models containing INT4 & UINT4 initializers (odd and even counts),
        // import -> export -> re-import, and verify identical tensors & packed raw_data lengths.
        type FourBitCase<'a> = (&'a str, i32, DType, &'a [i64], &'a [u8], &'a [f32]);
        let cases: &[FourBitCase<'_>] = &[
            (
                "u4_odd",
                21,
                DType::U4,
                &[5],
                &[0xF1, 0x90, 0x07],
                &[1.0, 15.0, 0.0, 9.0, 7.0],
            ),
            (
                "u4_even",
                21,
                DType::U4,
                &[2, 2],
                &[0x80, 0x3F],
                &[0.0, 8.0, 15.0, 3.0],
            ),
            (
                "i4_even",
                22,
                DType::I4,
                &[2, 2],
                &[0x78, 0x0F],
                &[-8.0, 7.0, -1.0, 0.0],
            ),
            (
                "i4_odd",
                22,
                DType::I4,
                &[5],
                &[0x78, 0x0F, 0x0B],
                &[-8.0, 7.0, -1.0, 0.0, -5.0],
            ),
        ];

        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_4bit_rt_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp_dir");

        for &(name, onnx_code, ref expected_dt, dims, packed_bytes, expected_vals) in cases {
            let model = OnnxModelProto {
                ir_version: 10,
                opset_import: vec![OnnxOpsetIdProto {
                    domain: String::new(),
                    version: 21,
                }],
                graph: Some(OnnxGraphProto {
                    name: format!("g_{name}"),
                    input: vec![],
                    output: vec![OnnxValueInfoProto {
                        name: "y".to_string(),
                        elem_type: 1,
                        dims: Some(dims.iter().copied().map(OnnxDim::Value).collect()),
                    }],
                    initializer: vec![OnnxTensorProto {
                        name: "w".to_string(),
                        dims: dims.to_vec(),
                        data_type: onnx_code,
                        raw_data: packed_bytes.to_vec(),
                        ..Default::default()
                    }],
                    node: vec![OnnxNodeProto {
                        input: vec!["w".to_string()],
                        output: vec!["y".to_string()],
                        name: "cast0".to_string(),
                        op_type: "Cast".to_string(),
                        domain: String::new(),
                        attribute: vec![OnnxAttributeProto {
                            name: "to".to_string(),
                            attr_type: 2,
                            i: Some(1),
                            ..Default::default()
                        }],
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            };

            let orig_bytes = encode_model_proto(&model);
            let imported = import_onnx_bytes(&orig_bytes).expect("import orig 4-bit model");
            imported.verify_strict().expect("verify imported");

            // 1. Inline raw_data export & re-import round-trip.
            let exported_bytes = export_onnx_bytes(&imported).expect("export inline 4-bit model");
            let decoded_proto = decode_model_proto(&exported_bytes).expect("decode exported proto");
            let graph = decoded_proto.graph.expect("exported graph");
            assert_eq!(graph.initializer.len(), 1);
            assert_eq!(graph.initializer[0].data_type, onnx_code);
            assert_eq!(graph.initializer[0].raw_data, packed_bytes);

            let reimported = import_onnx_bytes(&exported_bytes).expect("reimport inline 4-bit");
            reimported.verify_strict().expect("verify reimported");
            let (_, entry) = reimported
                .tensor_store
                .iter()
                .next()
                .expect("reimported initializer");
            assert_eq!(&entry.ty.dtype, expected_dt);
            assert_eq!(
                entry.to_f32_vec().expect("reimported f32"),
                expected_vals,
                "inline round-trip mismatch for {name}"
            );

            // 2. External sidecar export (threshold = 1 byte) & re-import round-trip.
            let onnx_path = tmp_dir.join(format!("{name}.onnx"));
            let data_name = format!("{name}.onnx.data");
            let opts = OnnxExportOptions {
                external_data_mode: OnnxExternalDataMode::Always,
                size_threshold_bytes: 1,
                external_data_location: Some(data_name.clone()),
                ..Default::default()
            };
            export_onnx_binary_file_with_options(&imported, &onnx_path, &opts)
                .expect("export external 4-bit model");
            let sidecar_bytes =
                std::fs::read(tmp_dir.join(&data_name)).expect("read 4-bit sidecar");
            assert_eq!(
                sidecar_bytes, packed_bytes,
                "sidecar packed bytes mismatch for {name}"
            );
            let reloaded = import_onnx_file(&onnx_path).expect("reimport external 4-bit");
            reloaded.verify_strict().expect("verify reloaded external");
            let (_, ext_entry) = reloaded
                .tensor_store
                .iter()
                .next()
                .expect("reloaded initializer");
            assert_eq!(&ext_entry.ty.dtype, expected_dt);
            assert_eq!(
                ext_entry.to_f32_vec().expect("reloaded f32"),
                expected_vals,
                "external sidecar round-trip mismatch for {name}"
            );
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
