//! Pure-Rust MLIR printer and `MlirPrintTranslator` (`castforge::ir::printer`).

use crate::{
    Attribute, BlockId, DType, MAX_INLINE_DENSE_ELEMENTS, Module, OpId, TensorBacking, TensorEntry,
    TensorType, Type, ValueId, f32_to_bf16_bits, f32_to_f16_bits,
};
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write};
use std::str::FromStr;

/// Default cumulative byte cap for inline `dialect_resources` emission under
/// [`ResourceEmitPolicy::Auto`] (16 MiB).
pub const DEFAULT_MAX_INLINE_RESOURCE_BYTES: usize = 16 * 1024 * 1024;

/// Policy controlling emission of trailing MLIR 17+ `{-# dialect_resources: ... #-}` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResourceEmitPolicy {
    /// Emit eligible in-memory resources up to [`PrintOptions::max_inline_resource_bytes`].
    #[default]
    Auto,
    /// Emit all eligible in-memory resources regardless of
    /// [`PrintOptions::max_inline_resource_bytes`].
    Always,
    /// Never emit `dialect_resources` blocks.
    Never,
}

impl ResourceEmitPolicy {
    /// Returns the canonical lowercase CLI string for this policy.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Never => "never",
        }
    }
}

impl fmt::Display for ResourceEmitPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ResourceEmitPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            other => Err(format!(
                "Invalid `--emit-resources` policy `{other}` (expected: auto, always, or never)"
            )),
        }
    }
}

/// Reason a referenced `TensorRef` entry was omitted from `dialect_resources`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OmittedResourceReason {
    /// Omitted because [`PrintOptions::emit_resources`] is [`ResourceEmitPolicy::Never`].
    PolicyNever,
    /// Omitted because the tensor is backed by an external file (`TensorBacking::ExternalFile`).
    ExternalFile,
    /// Omitted because the tensor is symbolic (`TensorBacking::Symbolic`).
    Symbolic,
    /// Omitted because the tensor uses GGML block-quantized storage
    /// (`TensorBacking::QuantizedBlocks`).
    QuantizedBlocks,
    /// Omitted because serializing the tensor would exceed
    /// [`PrintOptions::max_inline_resource_bytes`] or the splat materialization bound.
    ExceedsByteCap,
}

impl fmt::Display for OmittedResourceReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PolicyNever => f.write_str("policy=never"),
            Self::ExternalFile => f.write_str("external-file"),
            Self::Symbolic => f.write_str("symbolic"),
            Self::QuantizedBlocks => f.write_str("quantized-blocks"),
            Self::ExceedsByteCap => f.write_str("over-byte-cap"),
        }
    }
}

/// Diagnostic entry for a referenced `TensorRef` omitted from printed `dialect_resources`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmittedResource {
    pub key: String,
    pub byte_len: usize,
    pub reason: OmittedResourceReason,
}

/// Summary of `dialect_resources` emission returned by [`print_mlir_with_report`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResourcePrintReport {
    /// Number of referenced resources serialized into `dialect_resources`.
    pub emitted_count: usize,
    /// Cumulative raw payload bytes serialized into `dialect_resources`.
    pub emitted_bytes: usize,
    /// Referenced `TensorStore` entries omitted from `dialect_resources`.
    pub omitted: Vec<OmittedResource>,
}

impl ResourcePrintReport {
    /// Total raw payload bytes across all omitted referenced resources.
    pub fn omitted_bytes(&self) -> usize {
        self.omitted
            .iter()
            .map(|r| r.byte_len)
            .fold(0usize, usize::saturating_add)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrintOptions {
    /// Print all operations in canonical MLIR Generic syntax (`"dialect.op"(...) : ...`).
    pub generic_form: bool,
    /// Include `loc(...)` annotations on operations.
    pub print_locations: bool,
    /// Policy controlling emission of trailing `{-# dialect_resources: ... #-}` blocks.
    pub emit_resources: ResourceEmitPolicy,
    /// Maximum cumulative inline payload bytes emitted under [`ResourceEmitPolicy::Auto`]
    /// (default: 16 MiB).
    pub max_inline_resource_bytes: usize,
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self {
            generic_form: false,
            print_locations: false,
            emit_resources: ResourceEmitPolicy::Auto,
            max_inline_resource_bytes: DEFAULT_MAX_INLINE_RESOURCE_BYTES,
        }
    }
}

pub struct MlirPrinter<'a> {
    module: &'a Module,
    opts: PrintOptions,
    value_names: HashMap<ValueId, String>,
    used_names: HashSet<String>,
    next_suffix: HashMap<&'a str, usize>,
    next_anon_id: usize,
}

impl<'a> MlirPrinter<'a> {
    pub fn new(module: &'a Module, opts: PrintOptions) -> Self {
        Self {
            module,
            opts,
            value_names: HashMap::new(),
            used_names: HashSet::new(),
            next_suffix: HashMap::new(),
            next_anon_id: 0,
        }
    }

    pub fn print_module(&mut self) -> Result<String, fmt::Error> {
        let (out, _) = self.print_module_with_report()?;
        Ok(out)
    }

    pub fn print_module_with_report(
        &mut self,
    ) -> Result<(String, ResourcePrintReport), fmt::Error> {
        let mut out = String::new();
        if let Some(name) = &self.module.name {
            writeln!(out, "module @{name} {{")?;
        } else {
            writeln!(out, "module {{")?;
        }
        let body = self.module.body_block();
        for &op_id in &self.module.blocks[body].ops {
            self.print_op(&mut out, op_id, 1)?;
        }
        writeln!(out, "}}")?;
        let report = self.emit_dialect_resources(&mut out)?;
        Ok((out, report))
    }

    fn emit_dialect_resources(&self, out: &mut String) -> Result<ResourcePrintReport, fmt::Error> {
        let mut referenced: IndexMap<String, TensorType> = IndexMap::new();
        collect_referenced_tensor_refs_in_block(
            self.module,
            self.module.body_block(),
            &mut referenced,
        );
        if referenced.is_empty() {
            return Ok(ResourcePrintReport::default());
        }

        let mut report = ResourcePrintReport::default();
        let mut entries_to_emit: Vec<(&str, &TensorEntry)> = Vec::new();

        for (key, _ref_ty) in &referenced {
            let Some(entry) = self.module.tensor_store.get(key) else {
                continue;
            };
            if self.opts.emit_resources == ResourceEmitPolicy::Never {
                report.omitted.push(OmittedResource {
                    key: key.clone(),
                    byte_len: entry.storage_bytes(),
                    reason: OmittedResourceReason::PolicyNever,
                });
                continue;
            }
            match &entry.backing {
                TensorBacking::ExternalFile { .. } => {
                    report.omitted.push(OmittedResource {
                        key: key.clone(),
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::ExternalFile,
                    });
                }
                TensorBacking::Symbolic => {
                    report.omitted.push(OmittedResource {
                        key: key.clone(),
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::Symbolic,
                    });
                }
                TensorBacking::QuantizedBlocks { .. } => {
                    report.omitted.push(OmittedResource {
                        key: key.clone(),
                        byte_len: entry.storage_bytes(),
                        reason: OmittedResourceReason::QuantizedBlocks,
                    });
                }
                TensorBacking::InMemory(_)
                | TensorBacking::F32Data(_)
                | TensorBacking::SplatF32(_)
                | TensorBacking::QuantizedI8 { .. } => {
                    let Some(payload_len) = serialized_resource_byte_len(entry) else {
                        report.omitted.push(OmittedResource {
                            key: key.clone(),
                            byte_len: entry.storage_bytes(),
                            reason: OmittedResourceReason::ExceedsByteCap,
                        });
                        continue;
                    };
                    let within_cap = match self.opts.emit_resources {
                        ResourceEmitPolicy::Auto => report
                            .emitted_bytes
                            .checked_add(payload_len)
                            .is_some_and(|total| total <= self.opts.max_inline_resource_bytes),
                        ResourceEmitPolicy::Always => true,
                        ResourceEmitPolicy::Never => false,
                    };
                    if !within_cap {
                        report.omitted.push(OmittedResource {
                            key: key.clone(),
                            byte_len: payload_len,
                            reason: OmittedResourceReason::ExceedsByteCap,
                        });
                        continue;
                    }
                    report.emitted_count += 1;
                    report.emitted_bytes = report.emitted_bytes.saturating_add(payload_len);
                    entries_to_emit.push((key.as_str(), entry));
                }
            }
        }

        if entries_to_emit.is_empty() {
            return Ok(report);
        }

        writeln!(out, "{{-#")?;
        writeln!(out, "  dialect_resources: {{")?;
        writeln!(out, "    builtin: {{")?;
        for (idx, (key, entry)) in entries_to_emit.iter().enumerate() {
            write!(out, "      ")?;
            write_metadata_key(out, key)?;
            write!(out, ": \"0x")?;
            write_entry_hex_payload(out, entry);
            if idx + 1 < entries_to_emit.len() {
                writeln!(out, "\",")?;
            } else {
                writeln!(out, "\"")?;
            }
        }
        writeln!(out, "    }}")?;
        writeln!(out, "  }}")?;
        writeln!(out, "#-}}")?;
        Ok(report)
    }

    fn assign_value_name(&mut self, val_id: ValueId) -> String {
        if let Some(existing) = self.value_names.get(&val_id) {
            return existing.clone();
        }
        let ssa_name = self.module.values[val_id].ssa_name.as_deref();
        let name = if let Some(ssa) = ssa_name {
            let base = format!("%{ssa}");
            if !self.used_names.contains(&base) {
                base
            } else {
                let next = self.next_suffix.entry(ssa).or_insert(1);
                loop {
                    let suffix = *next;
                    *next += 1;
                    let candidate = format!("%{ssa}_{suffix}");
                    if !self.used_names.contains(&candidate) {
                        break candidate;
                    }
                }
            }
        } else {
            loop {
                let n = format!("%{}", self.next_anon_id);
                self.next_anon_id += 1;
                if !self.used_names.contains(&n) {
                    break n;
                }
            }
        };
        self.used_names.insert(name.clone());
        self.value_names.insert(val_id, name.clone());
        name
    }

    fn print_op(&mut self, out: &mut String, op_id: OpId, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);
        let op = &self.module.ops[op_id];

        if op.is_op("func", "func") {
            return self.print_func_op(out, op_id, indent);
        }

        // Assign result names
        let mut res_names = Vec::with_capacity(op.results.len());
        for &res_id in &op.results {
            res_names.push(self.assign_value_name(res_id));
        }

        write!(out, "{pad}")?;
        if !res_names.is_empty() {
            write!(out, "{} = ", res_names.join(", "))?;
        }

        let operand_names: Vec<String> = op
            .operands
            .iter()
            .map(|&v| self.assign_value_name(v))
            .collect();

        let operand_types: Vec<Type> = op
            .operands
            .iter()
            .map(|&v| self.module.values[v].ty.clone())
            .collect();
        let result_types: Vec<Type> = op
            .results
            .iter()
            .map(|&v| self.module.values[v].ty.clone())
            .collect();

        if self.opts.generic_form {
            write!(out, "\"{}\"({})", op.name, operand_names.join(", "))?;
            if !op.attributes.is_empty() {
                Self::print_attr_dict(out, &op.attributes)?;
            }
            let fn_ty = Type::Function {
                inputs: operand_types,
                results: result_types,
            };
            write!(out, " : {fn_ty}")?;
        } else if op.is_op("func", "return") {
            if operand_names.is_empty() {
                write!(out, "return")?;
            } else {
                let types_str: Vec<String> = operand_types.iter().map(|t| t.to_string()).collect();
                write!(
                    out,
                    "return {} : {}",
                    operand_names.join(", "),
                    types_str.join(", ")
                )?;
            }
        } else if op.is_op("stablehlo", "return") {
            if operand_names.is_empty() {
                write!(out, "stablehlo.return")?;
            } else {
                let types_str: Vec<String> = operand_types.iter().map(|t| t.to_string()).collect();
                write!(
                    out,
                    "stablehlo.return {} : {}",
                    operand_names.join(", "),
                    types_str.join(", ")
                )?;
            }
        } else if op.is_op("func", "call") {
            let callee = op
                .attributes
                .get("callee")
                .and_then(|a| a.as_str())
                .unwrap_or("callee");
            let fn_ty = Type::Function {
                inputs: operand_types,
                results: result_types,
            };
            write!(
                out,
                "func.call @{callee}({}) : {fn_ty}",
                operand_names.join(", ")
            )?;
        } else if op.is_op("stablehlo", "constant") {
            if let Some(val_attr) = op.attributes.get("value") {
                write!(out, "stablehlo.constant {val_attr}")?;
            } else {
                write!(out, "stablehlo.constant")?;
            }
        } else if op.is_op("stablehlo", "transpose")
            && op.operands.len() == 1
            && op.results.len() == 1
        {
            let in_ty = &operand_types[0];
            let out_ty = &result_types[0];
            let dims = op
                .attributes
                .get("permutation")
                .and_then(|a| a.as_int_slice())
                .map(|s| {
                    s.iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            write!(
                out,
                "stablehlo.transpose {}, dims = [{}]",
                operand_names.join(", "),
                dims
            )?;
            Self::print_extra_attrs(out, &op.attributes, &["permutation"])?;
            write!(out, " : ({in_ty}) -> {out_ty}")?;
        } else if op.is_op("stablehlo", "reshape")
            && op.operands.len() == 1
            && op.results.len() == 1
        {
            let in_ty = &operand_types[0];
            let out_ty = &result_types[0];
            write!(out, "stablehlo.reshape {}", operand_names.join(", "))?;
            Self::print_extra_attrs(out, &op.attributes, &[])?;
            write!(out, " : ({in_ty}) -> {out_ty}")?;
        } else if op.is_op("stablehlo", "convert")
            && op.operands.len() == 1
            && op.results.len() == 1
        {
            let in_ty = &operand_types[0];
            let out_ty = &result_types[0];
            write!(out, "stablehlo.convert {}", operand_names.join(", "))?;
            Self::print_extra_attrs(out, &op.attributes, &[])?;
            write!(out, " : ({in_ty}) -> {out_ty}")?;
        } else if op.is_op("stablehlo", "uniform_dequantize")
            && op.operands.len() == 1
            && op.results.len() == 1
        {
            let in_ty = &operand_types[0];
            let out_ty = &result_types[0];
            write!(
                out,
                "stablehlo.uniform_dequantize {}",
                operand_names.join(", ")
            )?;
            Self::print_extra_attrs(out, &op.attributes, &[])?;
            write!(out, " : ({in_ty}) -> {out_ty}")?;
        } else if op.is_op("stablehlo", "iota") && op.results.len() == 1 {
            let dim = match op.attributes.get("iota_dimension") {
                Some(Attribute::Int(d)) => *d,
                _ => 0,
            };
            write!(out, "stablehlo.iota dim = {dim}")?;
            Self::print_extra_attrs(out, &op.attributes, &["iota_dimension"])?;
            write!(out, " : {}", result_types[0])?;
        } else if op.is_op("stablehlo", "reduce")
            && op.operands.len() == 2
            && op.results.len() == 1
            && op.attributes.contains_key("reducer")
        {
            let reducer = op
                .attributes
                .get("reducer")
                .and_then(|a| a.as_str())
                .unwrap_or("stablehlo.add");
            let dims = op
                .attributes
                .get("dimensions")
                .and_then(|a| a.as_int_slice())
                .map(|s| {
                    s.iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            let lhs = &operand_names[0];
            let init = &operand_names[1];
            let in0 = &operand_types[0];
            let in1 = &operand_types[1];
            let res0 = &result_types[0];
            write!(
                out,
                "stablehlo.reduce({lhs} init: {init}) applies {reducer} \
                 across dimensions = [{dims}]"
            )?;
            Self::print_extra_attrs(out, &op.attributes, &["reducer", "dimensions"])?;
            write!(out, " : ({in0}, {in1}) -> {res0}")?;
        } else if op.is_op("stablehlo", "reduce_window")
            && op.operands.len() == 2
            && op.results.len() == 1
            && op.regions.is_empty()
            && op.attributes.contains_key("reducer")
        {
            let reducer = op
                .attributes
                .get("reducer")
                .and_then(|a| a.as_str())
                .unwrap_or("stablehlo.add");
            let lhs = &operand_names[0];
            let init = &operand_names[1];
            let in0 = &operand_types[0];
            let in1 = &operand_types[1];
            let res0 = &result_types[0];
            write!(
                out,
                "stablehlo.reduce_window({lhs} init: {init}) applies {reducer}"
            )?;
            Self::print_extra_attrs(out, &op.attributes, &["reducer"])?;
            write!(out, " : ({in0}, {in1}) -> {res0}")?;
        } else if op.is_op("stablehlo", "broadcast_in_dim")
            && op.operands.len() == 1
            && op.results.len() == 1
        {
            let in_ty = &operand_types[0];
            let out_ty = &result_types[0];
            let dims = op
                .attributes
                .get("broadcast_dimensions")
                .and_then(|a| a.as_int_slice())
                .map(|s| {
                    s.iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            write!(
                out,
                "stablehlo.broadcast_in_dim {}, dims = [{}]",
                operand_names.join(", "),
                dims
            )?;
            Self::print_extra_attrs(out, &op.attributes, &["broadcast_dimensions"])?;
            write!(out, " : ({in_ty}) -> {out_ty}")?;
        } else if op.name.dialect == "stablehlo"
            && op.results.len() == 1
            && !operand_types.is_empty()
            && operand_types.iter().all(|t| t == &result_types[0])
            && op.attributes.is_empty()
        {
            // Homogeneous elementwise/unary op sugar: `stablehlo.add %0, %1 : tensor<...>`
            write!(
                out,
                "{} {} : {}",
                op.name,
                operand_names.join(", "),
                result_types[0]
            )?;
        } else {
            write!(out, "{}", op.name)?;
            if !operand_names.is_empty() {
                write!(out, " {}", operand_names.join(", "))?;
            }
            if !op.attributes.is_empty() {
                write!(out, " ")?;
                Self::print_attr_dict(out, &op.attributes)?;
            }
            let fn_ty = Type::Function {
                inputs: operand_types,
                results: result_types,
            };
            write!(out, " : {fn_ty}")?;
        }

        let op_regions = op.regions.clone();
        let op_loc = op.location.clone();
        if !op_regions.is_empty() {
            writeln!(out, " {{")?;
            for (reg_idx, reg_id) in op_regions.into_iter().enumerate() {
                if reg_idx > 0 {
                    writeln!(out, "{pad}}} {{")?;
                }
                if let Some(reg) = self.module.regions.get(reg_id) {
                    let blocks = reg.blocks.clone();
                    for blk_id in blocks {
                        let blk_label = self.module.blocks[blk_id].label.clone();
                        let blk_args = self.module.blocks[blk_id].arguments.clone();
                        if blk_label.is_some() || !blk_args.is_empty() {
                            let label = blk_label.unwrap_or_else(|| "bb0".to_string());
                            let mut arg_strs = Vec::with_capacity(blk_args.len());
                            for arg_id in blk_args {
                                let name = self.assign_value_name(arg_id);
                                let ty = &self.module.values[arg_id].ty;
                                arg_strs.push(format!("{name}: {ty}"));
                            }
                            let inner_pad = "  ".repeat(indent + 1);
                            if arg_strs.is_empty() {
                                writeln!(out, "{inner_pad}^{label}:")?;
                            } else {
                                writeln!(out, "{inner_pad}^{label}({}):", arg_strs.join(", "))?;
                            }
                        }
                        let ops = self.module.blocks[blk_id].ops.clone();
                        for child_op in ops {
                            self.print_op(out, child_op, indent + 1)?;
                        }
                    }
                }
            }
            write!(out, "{pad}}}")?;
        }

        if self.opts.print_locations {
            write!(out, " {op_loc}")?;
        }
        writeln!(out)?;
        Ok(())
    }

    fn print_func_op(&mut self, out: &mut String, op_id: OpId, indent: usize) -> fmt::Result {
        self.value_names.clear();
        self.used_names.clear();
        self.next_suffix.clear();
        self.next_anon_id = 0;

        let pad = "  ".repeat(indent);
        let op = &self.module.ops[op_id];
        let sym_name = op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("main");

        let ret_str = match op.attributes.get("function_type") {
            Some(Attribute::Type(Type::Function { results, .. })) if !results.is_empty() => {
                if results.len() == 1 {
                    format!(" -> {}", results[0])
                } else {
                    let s: Vec<String> = results.iter().map(|r| r.to_string()).collect();
                    format!(" -> ({})", s.join(", "))
                }
            }
            _ => String::new(),
        };

        let vis_str = match op.attributes.get("sym_visibility").and_then(|a| a.as_str()) {
            Some("private") => "private ",
            _ => "",
        };

        let extra_fn_attrs: Vec<(&String, &Attribute)> = op
            .attributes
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "sym_name" | "function_type" | "sym_visibility"))
            .collect();
        let mut fn_attrs_str = String::new();
        if !extra_fn_attrs.is_empty() {
            fn_attrs_str.push_str(" attributes {");
            for (i, (k, v)) in extra_fn_attrs.iter().enumerate() {
                if i > 0 {
                    fn_attrs_str.push_str(", ");
                }
                let _ = write!(fn_attrs_str, "{k} = {v}");
            }
            fn_attrs_str.push('}');
        }

        let loc_str = if self.opts.print_locations {
            format!(" {}", op.location)
        } else {
            String::new()
        };

        let Some(&fn_reg) = op.regions.first() else {
            let decl_args = match op.attributes.get("function_type") {
                Some(Attribute::Type(Type::Function { inputs, .. })) => inputs
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| format!("%arg{i}: {ty}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                _ => String::new(),
            };
            writeln!(
                out,
                "{pad}func.func {vis_str}@{sym_name}({decl_args}){ret_str}{fn_attrs_str}{loc_str}"
            )?;
            return Ok(());
        };
        let blocks = self.module.regions[fn_reg].blocks.clone();
        let Some(&entry_block) = blocks.first() else {
            writeln!(
                out,
                "{pad}func.func {vis_str}@{sym_name}(){ret_str}{fn_attrs_str}{loc_str} {{}}"
            )?;
            return Ok(());
        };
        let args = &self.module.blocks[entry_block].arguments;

        let mut arg_strs = Vec::with_capacity(args.len());
        for &arg_id in args {
            let name = self.assign_value_name(arg_id);
            let ty = &self.module.values[arg_id].ty;
            arg_strs.push(format!("{name}: {ty}"));
        }

        writeln!(
            out,
            "{pad}func.func {vis_str}@{sym_name}({}){ret_str}{fn_attrs_str}{loc_str} {{",
            arg_strs.join(", ")
        )?;

        for (blk_idx, blk_id) in blocks.into_iter().enumerate() {
            if blk_idx > 0 {
                let blk_label = self.module.blocks[blk_id]
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("bb{blk_idx}"));
                let blk_args = self.module.blocks[blk_id].arguments.clone();
                let mut blk_arg_strs = Vec::with_capacity(blk_args.len());
                for arg_id in blk_args {
                    let name = self.assign_value_name(arg_id);
                    let ty = &self.module.values[arg_id].ty;
                    blk_arg_strs.push(format!("{name}: {ty}"));
                }
                let inner_pad = "  ".repeat(indent + 1);
                if blk_arg_strs.is_empty() {
                    writeln!(out, "{inner_pad}^{blk_label}:")?;
                } else {
                    writeln!(out, "{inner_pad}^{blk_label}({}):", blk_arg_strs.join(", "))?;
                }
            }
            let ops = self.module.blocks[blk_id].ops.clone();
            for child_op in ops {
                self.print_op(out, child_op, indent + 1)?;
            }
        }

        writeln!(out, "{pad}}}")?;
        Ok(())
    }

    fn print_extra_attrs(
        out: &mut String,
        attrs: &IndexMap<String, Attribute>,
        skip_keys: &[&str],
    ) -> fmt::Result {
        let extra: Vec<(&String, &Attribute)> = attrs
            .iter()
            .filter(|(k, _)| !skip_keys.contains(&k.as_str()))
            .collect();
        if extra.is_empty() {
            return Ok(());
        }
        write!(out, " {{")?;
        for (i, (k, v)) in extra.iter().enumerate() {
            if i > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{k} = {v}")?;
        }
        write!(out, "}}")
    }

    fn print_attr_dict(out: &mut String, attrs: &IndexMap<String, Attribute>) -> fmt::Result {
        write!(out, "{{")?;
        for (i, (k, v)) in attrs.iter().enumerate() {
            if i > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{k} = {v}")?;
        }
        write!(out, "}}")
    }
}

/// Format a CastForge `Module` into MLIR text with default pretty syntax.
pub fn print_mlir(module: &Module) -> String {
    let mut printer = MlirPrinter::new(module, PrintOptions::default());
    printer.print_module().unwrap_or_default()
}

/// Format a CastForge `Module` into MLIR text with custom `PrintOptions`.
pub fn print_mlir_with_options(module: &Module, opts: PrintOptions) -> String {
    let mut printer = MlirPrinter::new(module, opts);
    printer.print_module().unwrap_or_default()
}

/// Format a CastForge `Module` into MLIR text with custom `PrintOptions` and return a
/// [`ResourcePrintReport`] summarizing emitted and omitted `dialect_resources` entries.
pub fn print_mlir_with_report(
    module: &Module,
    opts: PrintOptions,
) -> (String, ResourcePrintReport) {
    let mut printer = MlirPrinter::new(module, opts);
    printer.print_module_with_report().unwrap_or_default()
}

fn collect_referenced_tensor_refs_in_block(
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
            collect_referenced_tensor_refs_in_attr(attr, out);
        }
        for &reg_id in &op.regions {
            if let Some(reg) = module.regions.get(reg_id) {
                for &child_blk in &reg.blocks {
                    collect_referenced_tensor_refs_in_block(module, child_blk, out);
                }
            }
        }
    }
}

fn collect_referenced_tensor_refs_in_attr(
    attr: &Attribute,
    out: &mut IndexMap<String, TensorType>,
) {
    match attr {
        Attribute::TensorRef { key, ty } => {
            out.entry(key.clone()).or_insert_with(|| ty.clone());
        }
        Attribute::Array(items) => {
            for item in items {
                collect_referenced_tensor_refs_in_attr(item, out);
            }
        }
        Attribute::Dictionary(map) => {
            for val in map.values() {
                collect_referenced_tensor_refs_in_attr(val, out);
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
            // Keep 4-byte accounting for FP8 splats to match the 4-byte `val.to_le_bytes()`
            // fallback in `write_entry_hex_payload` (`TensorBacking::SplatF32`).
            let elem_bytes = match entry.ty.dtype {
                DType::F8E4M3FN | DType::F8E5M2 => 4,
                _ => entry.ty.dtype.storage_byte_width(),
            };
            count.checked_mul(elem_bytes)
        }
        TensorBacking::QuantizedI8 { data, .. } => Some(data.len()),
        TensorBacking::ExternalFile { .. }
        | TensorBacking::Symbolic
        | TensorBacking::QuantizedBlocks { .. } => None,
    }
}

fn is_valid_metadata_bare_id(key: &str) -> bool {
    let mut bytes = key.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
}

fn write_metadata_key(out: &mut String, key: &str) -> fmt::Result {
    if is_valid_metadata_bare_id(key) {
        out.push_str(key);
        Ok(())
    } else {
        write!(out, "\"{}\"", key.escape_default())
    }
}

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

const HEX_BYTE_PAIRS: [[u8; 2]; 256] = {
    let mut table = [[0u8; 2]; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = [HEX_DIGITS[i >> 4], HEX_DIGITS[i & 0x0f]];
        i += 1;
    }
    table
};

const HEX_CHUNK_BYTES: usize = 4096;

fn push_hex_bytes(out: &mut String, bytes: &[u8]) {
    out.reserve(bytes.len().saturating_mul(2));
    let mut buf = [0u8; HEX_CHUNK_BYTES * 2];
    for chunk in bytes.chunks(HEX_CHUNK_BYTES) {
        let written = chunk.len() * 2;
        for (&b, dst) in chunk.iter().zip(buf.as_chunks_mut::<2>().0.iter_mut()) {
            *dst = HEX_BYTE_PAIRS[b as usize];
        }
        if let Ok(s) = std::str::from_utf8(&buf[..written]) {
            out.push_str(s);
        }
    }
}

fn push_hex_mapped<T, const N: usize>(
    out: &mut String,
    items: &[T],
    mut to_bytes: impl FnMut(&T) -> [u8; N],
) {
    const { assert!(N > 0 && N <= HEX_CHUNK_BYTES) };
    if items.is_empty() {
        return;
    }
    out.reserve(items.len().saturating_mul(N).saturating_mul(2));
    let mut buf = [0u8; HEX_CHUNK_BYTES * 2];
    let items_per_chunk = HEX_CHUNK_BYTES / N;
    for chunk in items.chunks(items_per_chunk) {
        let written = chunk.len() * N * 2;
        let pairs = buf.as_chunks_mut::<2>().0;
        for (item, dst_pairs) in chunk.iter().zip(pairs.as_chunks_mut::<N>().0.iter_mut()) {
            let elem = to_bytes(item);
            for (b, dst) in elem.into_iter().zip(dst_pairs.iter_mut()) {
                *dst = HEX_BYTE_PAIRS[b as usize];
            }
        }
        if let Ok(s) = std::str::from_utf8(&buf[..written]) {
            out.push_str(s);
        }
    }
}

fn push_hex_repeated(out: &mut String, elem_bytes: &[u8], count: usize) {
    if count == 0 || elem_bytes.is_empty() {
        return;
    }
    let elem_hex_len = elem_bytes.len().saturating_mul(2);
    out.reserve(count.saturating_mul(elem_hex_len));
    if elem_bytes.len() > HEX_CHUNK_BYTES {
        for _ in 0..count {
            push_hex_bytes(out, elem_bytes);
        }
        return;
    }

    let mut buf = [0u8; HEX_CHUNK_BYTES * 2];
    let reps_per_chunk = (buf.len() / elem_hex_len).min(count);
    let mut pair_idx = 0usize;
    {
        let pairs = buf.as_chunks_mut::<2>().0;
        for _ in 0..reps_per_chunk {
            for &b in elem_bytes {
                pairs[pair_idx] = HEX_BYTE_PAIRS[b as usize];
                pair_idx += 1;
            }
        }
    }
    let chunk_hex_len = pair_idx * 2;
    if let Ok(chunk_str) = std::str::from_utf8(&buf[..chunk_hex_len]) {
        let full_chunks = count / reps_per_chunk;
        for _ in 0..full_chunks {
            out.push_str(chunk_str);
        }
        let rem = count % reps_per_chunk;
        if rem > 0 {
            out.push_str(&chunk_str[..rem * elem_hex_len]);
        }
    }
}

fn write_entry_hex_payload(out: &mut String, entry: &TensorEntry) {
    match &entry.backing {
        TensorBacking::InMemory(bytes) => {
            push_hex_bytes(out, bytes);
        }
        TensorBacking::F32Data(vals) => match entry.ty.dtype {
            DType::F16 => push_hex_mapped(out, vals, |&v| f32_to_f16_bits(v).to_le_bytes()),
            DType::BF16 => push_hex_mapped(out, vals, |&v| f32_to_bf16_bits(v).to_le_bytes()),
            DType::F64 => push_hex_mapped(out, vals, |&v| f64::from(v).to_le_bytes()),
            _ => push_hex_mapped(out, vals, |&v| v.to_le_bytes()),
        },
        TensorBacking::SplatF32(val) => {
            let count = entry
                .ty
                .num_elements()
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0);
            match entry.ty.dtype {
                DType::F16 => push_hex_repeated(out, &f32_to_f16_bits(*val).to_le_bytes(), count),
                DType::BF16 => push_hex_repeated(out, &f32_to_bf16_bits(*val).to_le_bytes(), count),
                DType::F64 => push_hex_repeated(out, &f64::from(*val).to_le_bytes(), count),
                DType::I8 | DType::QuantUniform { .. } => {
                    push_hex_repeated(out, &[(*val as i8) as u8], count);
                }
                DType::U8 | DType::U4 | DType::I1 | DType::I4 => {
                    push_hex_repeated(out, &[*val as u8], count);
                }
                DType::I16 => push_hex_repeated(out, &(*val as i16).to_le_bytes(), count),
                DType::U16 => push_hex_repeated(out, &(*val as u16).to_le_bytes(), count),
                DType::I32 => push_hex_repeated(out, &(*val as i32).to_le_bytes(), count),
                DType::U32 => push_hex_repeated(out, &(*val as u32).to_le_bytes(), count),
                DType::I64 | DType::Index => {
                    push_hex_repeated(out, &(*val as i64).to_le_bytes(), count);
                }
                DType::U64 => push_hex_repeated(out, &(*val as u64).to_le_bytes(), count),
                _ => push_hex_repeated(out, &val.to_le_bytes(), count),
            }
        }
        TensorBacking::QuantizedI8 { data, .. } => {
            push_hex_mapped(out, data, |&q| [q as u8]);
        }
        TensorBacking::ExternalFile { .. }
        | TensorBacking::Symbolic
        | TensorBacking::QuantizedBlocks { .. } => {}
    }
}

/// A-to-B Translator (`Ir(Module) -> Text(MLIR)`).
#[derive(Default)]
pub struct MlirPrintTranslator {
    pub options: PrintOptions,
}

impl crate::Translator for MlirPrintTranslator {
    fn name(&self) -> &str {
        "print-mlir"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::Payload) -> anyhow::Result<crate::Payload> {
        let module = input.into_ir()?;
        Ok(crate::Payload::Text(print_mlir_with_options(
            &module,
            self.options,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgmlBlockStorage, GgmlType, parse_mlir};
    use std::path::PathBuf;

    #[test]
    fn test_dialect_resources_roundtrip_all_eligible_backings_and_filters_dead_weights() {
        let src = concat!(
            "module @res_roundtrip {\n",
            "  func.func @main() -> tensor<4xf32> {\n",
            "    %a = stablehlo.constant dense_resource<w_f32> : tensor<4xf32>\n",
            "    %b = stablehlo.constant dense_resource<w_splat> : tensor<4xf32>\n",
            "    %c = stablehlo.constant dense_resource<w_mem> : tensor<4xf16>\n",
            "    %q = stablehlo.constant dense_resource<w_q8> : ",
            "tensor<4x!quant.uniform<i8:f32,0.5:1>>\n",
            "    %k = stablehlo.constant dense_resource<layer-0/w> : tensor<2xf32>\n",
            "    %s = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    return %s : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut module = parse_mlir(src).expect("parse template");

        let f32_vals = vec![1.0_f32, -2.5, 3.25, 0.0];
        let f16_bytes: Vec<u8> = [1.0_f32, 2.0, -0.5, 4.0]
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let q8_vals = vec![-2_i8, 0, 3, 5];

        module.tensor_store.insert(TensorEntry::from_f32(
            "w_f32",
            TensorType::static_shape(&[4], DType::F32),
            f32_vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_splat_f32(
            "w_splat",
            TensorType::static_shape(&[4], DType::F32),
            2.25,
        ));
        module.tensor_store.insert(TensorEntry {
            name: "w_mem".to_string(),
            ty: TensorType::static_shape(&[4], DType::F16),
            backing: TensorBacking::InMemory(f16_bytes.clone()),
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: TensorType::static_shape(
                &[4],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I8),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.5".to_string(),
                    zero_point: 1,
                },
            ),
            backing: TensorBacking::QuantizedI8 {
                data: q8_vals.clone(),
                scale: 0.5,
                zero_point: 1,
            },
        });
        module.tensor_store.insert(TensorEntry::from_f32(
            "layer-0/w",
            TensorType::static_shape(&[2], DType::F32),
            vec![7.0, -8.0],
        ));
        // Unreferenced weight must be excluded from dialect_resources.
        module.tensor_store.insert(TensorEntry::from_f32(
            "dead_unused_weight",
            TensorType::static_shape(&[4], DType::F32),
            vec![99.0; 4],
        ));

        let (printed, report) = print_mlir_with_report(&module, PrintOptions::default());
        assert_eq!(report.emitted_count, 5);
        assert!(report.omitted.is_empty());
        assert!(printed.contains("dialect_resources"));
        assert!(printed.contains("\"layer-0/w\": \"0x"));
        assert!(!printed.contains("dead_unused_weight"));

        let reparsed = parse_mlir(&printed).expect("reparse printed MLIR with dialect_resources");
        assert!(reparsed.tensor_store.get("dead_unused_weight").is_none());

        let w_f32 = reparsed.tensor_store.get("w_f32").expect("w_f32 present");
        assert_eq!(w_f32.ty, TensorType::static_shape(&[4], DType::F32));
        assert_eq!(w_f32.to_f32_vec().expect("decode w_f32"), f32_vals);

        let w_splat = reparsed
            .tensor_store
            .get("w_splat")
            .expect("w_splat present");
        assert_eq!(w_splat.to_f32_vec().expect("decode w_splat"), vec![2.25; 4]);

        let w_mem = reparsed.tensor_store.get("w_mem").expect("w_mem present");
        assert_eq!(w_mem.ty, TensorType::static_shape(&[4], DType::F16));
        assert_eq!(w_mem.backing, TensorBacking::InMemory(f16_bytes));

        let q8_attr = Attribute::TensorRef {
            key: "w_q8".to_string(),
            ty: reparsed
                .tensor_store
                .get("w_q8")
                .expect("w_q8 present")
                .ty
                .clone(),
        };
        assert_eq!(
            reparsed.tensor_store.resolve_i8_attr(&q8_attr, 4),
            Some(q8_vals)
        );
        assert_eq!(
            reparsed
                .tensor_store
                .get("w_q8")
                .expect("w_q8")
                .to_f32_vec()
                .expect("dequantize w_q8"),
            vec![-1.5, -0.5, 1.0, 2.0]
        );

        let w_quoted = reparsed
            .tensor_store
            .get("layer-0/w")
            .expect("quoted key present");
        assert_eq!(
            w_quoted.to_f32_vec().expect("decode quoted key"),
            vec![7.0, -8.0]
        );
    }

    #[test]
    fn test_dialect_resources_omission_reasons_cap_and_policies() {
        let src = concat!(
            "module @omissions {\n",
            "  func.func @main() -> tensor<4xf32> {\n",
            "    %a = stablehlo.constant dense_resource<small_w> : tensor<2xf32>\n",
            "    %b = stablehlo.constant dense_resource<big_w> : tensor<4xf32>\n",
            "    %c = stablehlo.constant dense_resource<ext_w> : tensor<4xf32>\n",
            "    %d = stablehlo.constant dense_resource<sym_w> : tensor<4xf32>\n",
            "    %e = stablehlo.constant dense_resource<qblk_w> : tensor<4xf32>\n",
            "    return %b : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut module = parse_mlir(src).expect("parse template");
        module.tensor_store.insert(TensorEntry::from_f32(
            "small_w",
            TensorType::static_shape(&[2], DType::F32),
            vec![1.0, 2.0],
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "big_w",
            TensorType::static_shape(&[4], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        module.tensor_store.insert(TensorEntry {
            name: "ext_w".to_string(),
            ty: TensorType::static_shape(&[4], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("/tmp/nonexistent.safetensors"),
                offset: 0,
                length: 16,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "sym_w".to_string(),
            ty: TensorType::static_shape(&[4], DType::F32),
            backing: TensorBacking::Symbolic,
        });
        module.tensor_store.insert(TensorEntry {
            name: "qblk_w".to_string(),
            ty: TensorType::static_shape(&[4], DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_0,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 18]),
            },
        });

        // Auto with 8-byte cap emits only small_w (8 bytes) and omits the rest with exact reasons.
        let (auto_mlir, auto_rep) = print_mlir_with_report(
            &module,
            PrintOptions {
                emit_resources: ResourceEmitPolicy::Auto,
                max_inline_resource_bytes: 8,
                ..PrintOptions::default()
            },
        );
        assert_eq!(auto_rep.emitted_count, 1);
        assert_eq!(auto_rep.emitted_bytes, 8);
        assert!(auto_mlir.contains("small_w: \"0x"));
        assert!(!auto_mlir.contains("big_w: \"0x"));
        assert_eq!(auto_rep.omitted.len(), 4);
        assert_eq!(auto_rep.omitted[0].key, "big_w");
        assert_eq!(
            auto_rep.omitted[0].reason,
            OmittedResourceReason::ExceedsByteCap
        );
        assert_eq!(
            auto_rep.omitted[1].reason,
            OmittedResourceReason::ExternalFile
        );
        assert_eq!(auto_rep.omitted[2].reason, OmittedResourceReason::Symbolic);
        assert_eq!(
            auto_rep.omitted[3].reason,
            OmittedResourceReason::QuantizedBlocks
        );

        // Always bypasses the 8-byte cap for eligible in-memory tensors.
        let (always_mlir, always_rep) = print_mlir_with_report(
            &module,
            PrintOptions {
                emit_resources: ResourceEmitPolicy::Always,
                max_inline_resource_bytes: 8,
                ..PrintOptions::default()
            },
        );
        assert_eq!(always_rep.emitted_count, 2);
        assert_eq!(always_rep.emitted_bytes, 24);
        assert!(always_mlir.contains("big_w: \"0x"));
        assert_eq!(always_rep.omitted.len(), 3);

        // Never omits all referenced entries with PolicyNever and prints no metadata block.
        let (never_mlir, never_rep) = print_mlir_with_report(
            &module,
            PrintOptions {
                emit_resources: ResourceEmitPolicy::Never,
                ..PrintOptions::default()
            },
        );
        assert_eq!(never_rep.emitted_count, 0);
        assert!(!never_mlir.contains("dialect_resources"));
        assert_eq!(never_rep.omitted.len(), 5);
        assert!(
            never_rep
                .omitted
                .iter()
                .all(|o| o.reason == OmittedResourceReason::PolicyNever)
        );
    }

    #[test]
    fn test_module_without_tensor_refs_emits_no_dialect_resources() {
        let src = concat!(
            "module @plain {\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n",
            "    %y = stablehlo.add %x, %c : tensor<4xf32>\n",
            "    return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(src).expect("parse plain");
        let (printed, report) = print_mlir_with_report(&module, PrintOptions::default());
        assert_eq!(report, ResourcePrintReport::default());
        assert!(!printed.contains("dialect_resources"));
    }

    #[test]
    fn test_dialect_resources_roundtrip_all_dtypes_and_multichunk_backings() {
        let count = 5000usize;
        let src = format!(
            concat!(
                "module @multi_chunk {{\n",
                "  func.func @main() -> tensor<{n}xf32> {{\n",
                "    %m = stablehlo.constant dense_resource<w_mem> : tensor<{n}xui8>\n",
                "    %f16 = stablehlo.constant dense_resource<w_f16> : tensor<{n}xf16>\n",
                "    %bf16 = stablehlo.constant dense_resource<w_bf16> : tensor<{n}xbf16>\n",
                "    %f32 = stablehlo.constant dense_resource<w_f32> : tensor<{n}xf32>\n",
                "    %f64 = stablehlo.constant dense_resource<w_f64> : tensor<{n}xf64>\n",
                "    %sf16 = stablehlo.constant dense_resource<w_splat_f16> : tensor<{n}xf16>\n",
                "    %sf32 = stablehlo.constant dense_resource<w_splat_f32> : tensor<{n}xf32>\n",
                "    %si64 = stablehlo.constant dense_resource<w_splat_i64> : tensor<{n}xi64>\n",
                "    %q8 = stablehlo.constant dense_resource<w_q8> : ",
                "tensor<{n}x!quant.uniform<i8:f32,0.25:-3>>\n",
                "    return %f32 : tensor<{n}xf32>\n",
                "  }}\n",
                "}}\n",
            ),
            n = count
        );
        let mut module = parse_mlir(&src).expect("parse multi-chunk template");

        let mem_bytes: Vec<u8> = (0..count).map(|i| (i * 31 + 7) as u8).collect();
        let vals: Vec<f32> = (0..count).map(|i| (i as f32 - 2500.0) * 0.125).collect();
        let q8_vals: Vec<i8> = (0..count).map(|i| ((i % 251) as i16 - 125) as i8).collect();

        let expected_f16: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let expected_bf16: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let expected_f32: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let expected_f64: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f64::from(v).to_le_bytes())
            .collect();
        let expected_splat_f16: Vec<u8> = f32_to_f16_bits(-1.5).to_le_bytes().repeat(count);
        let expected_splat_f32: Vec<u8> = 3.75_f32.to_le_bytes().repeat(count);
        let expected_splat_i64: Vec<u8> = (-42_i64).to_le_bytes().repeat(count);
        let expected_q8: Vec<u8> = q8_vals.iter().map(|&q| q as u8).collect();

        module.tensor_store.insert(TensorEntry {
            name: "w_mem".to_string(),
            ty: TensorType::static_shape(&[count as i64], DType::U8),
            backing: TensorBacking::InMemory(mem_bytes.clone()),
        });
        module.tensor_store.insert(TensorEntry::from_f32(
            "w_f16",
            TensorType::static_shape(&[count as i64], DType::F16),
            vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "w_bf16",
            TensorType::static_shape(&[count as i64], DType::BF16),
            vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "w_f32",
            TensorType::static_shape(&[count as i64], DType::F32),
            vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "w_f64",
            TensorType::static_shape(&[count as i64], DType::F64),
            vals,
        ));
        module.tensor_store.insert(TensorEntry::from_splat_f32(
            "w_splat_f16",
            TensorType::static_shape(&[count as i64], DType::F16),
            -1.5,
        ));
        module.tensor_store.insert(TensorEntry::from_splat_f32(
            "w_splat_f32",
            TensorType::static_shape(&[count as i64], DType::F32),
            3.75,
        ));
        module.tensor_store.insert(TensorEntry::from_splat_f32(
            "w_splat_i64",
            TensorType::static_shape(&[count as i64], DType::I64),
            -42.0,
        ));
        module.tensor_store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: TensorType::static_shape(
                &[count as i64],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I8),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.25".to_string(),
                    zero_point: -3,
                },
            ),
            backing: TensorBacking::QuantizedI8 {
                data: q8_vals,
                scale: 0.25,
                zero_point: -3,
            },
        });

        let (printed, report) = print_mlir_with_report(&module, PrintOptions::default());
        assert_eq!(report.emitted_count, 9);
        assert!(report.omitted.is_empty());

        let reparsed = parse_mlir(&printed).expect("reparse multi-chunk resources");
        let checks: [(&str, Vec<u8>); 9] = [
            ("w_mem", mem_bytes),
            ("w_f16", expected_f16),
            ("w_bf16", expected_bf16),
            ("w_f32", expected_f32),
            ("w_f64", expected_f64),
            ("w_splat_f16", expected_splat_f16),
            ("w_splat_f32", expected_splat_f32),
            ("w_splat_i64", expected_splat_i64),
            ("w_q8", expected_q8),
        ];
        for (name, expected) in checks {
            let entry = reparsed.tensor_store.get(name).expect("resource present");
            assert_eq!(
                entry.backing,
                TensorBacking::InMemory(expected),
                "round-trip byte mismatch for `{name}`"
            );
        }
    }

    #[test]
    fn test_serialized_resource_byte_len_fp8_splat_matches_hex_output() {
        for dtype in [DType::F8E4M3FN, DType::F8E5M2] {
            let entry = TensorEntry {
                name: format!("w_splat_{dtype}"),
                ty: TensorType::static_shape(&[3], dtype.clone()),
                backing: TensorBacking::SplatF32(1.5),
            };
            assert_eq!(
                serialized_resource_byte_len(&entry),
                Some(12),
                "FP8 SplatF32 resource length should match 4-byte hex fallback for {dtype}"
            );
            let mut hex = String::new();
            write_entry_hex_payload(&mut hex, &entry);
            assert_eq!(
                hex.len(),
                12 * 2,
                "emitted hex length should match serialized_resource_byte_len for {dtype}"
            );
        }
    }

    fn add_negate_chain_func(module: &mut Module, func_name: &str, result_names: &[Option<&str>]) {
        let tensor_ty = Type::Tensor(TensorType::static_shape(&[4], DType::F32));
        let entry = module.create_block(Some("entry".to_string()));
        let arg = module.add_block_argument(entry, Some("arg0".to_string()), tensor_ty.clone());
        let mut current = arg;
        for &name in result_names {
            let op = module.add_operation(
                entry,
                crate::OpDesc {
                    name: crate::OpName::new("stablehlo", "negate"),
                    operands: smallvec::smallvec![current],
                    result_types: vec![(name.map(str::to_string), tensor_ty.clone())],
                    attributes: IndexMap::new(),
                    regions: vec![],
                    custom_syntax: false,
                    location: crate::Location::Unknown,
                },
            );
            current = module.ops[op].results[0];
        }
        module.add_operation(
            entry,
            crate::OpDesc {
                name: crate::OpName::new("func", "return"),
                operands: smallvec::smallvec![current],
                result_types: vec![],
                attributes: IndexMap::new(),
                regions: vec![],
                custom_syntax: false,
                location: crate::Location::Unknown,
            },
        );
        let region = module.create_region(vec![entry]);
        let mut attrs = IndexMap::new();
        attrs.insert(
            "sym_name".to_string(),
            Attribute::String(func_name.to_string()),
        );
        attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: vec![tensor_ty.clone()],
                results: vec![tensor_ty],
            }),
        );
        let body = module.body_block();
        module.add_operation(
            body,
            crate::OpDesc {
                name: crate::OpName::new("func", "func"),
                operands: smallvec::smallvec![],
                result_types: vec![],
                attributes: attrs,
                regions: vec![region],
                custom_syntax: false,
                location: crate::Location::Unknown,
            },
        );
    }

    fn build_negate_chain_module(func_name: &str, result_names: &[Option<&str>]) -> Module {
        let mut module = Module::new(Some("ssa_collision_test".to_string()));
        add_negate_chain_func(&mut module, func_name, result_names);
        module
    }

    #[test]
    fn test_ssa_collision_disambiguation_with_preexisting_suffixes_and_anon_values() {
        let module = build_negate_chain_module(
            "main",
            &[
                Some("x"),
                Some("x_2"),
                Some("x"),
                Some("x"),
                None,
                Some("0"),
                None,
                Some("x"),
            ],
        );
        let printed = print_mlir(&module);
        let expected = concat!(
            "module @ssa_collision_test {\n",
            "  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %x = stablehlo.negate %arg0 : tensor<4xf32>\n",
            "    %x_2 = stablehlo.negate %x : tensor<4xf32>\n",
            "    %x_1 = stablehlo.negate %x_2 : tensor<4xf32>\n",
            "    %x_3 = stablehlo.negate %x_1 : tensor<4xf32>\n",
            "    %0 = stablehlo.negate %x_3 : tensor<4xf32>\n",
            "    %0_1 = stablehlo.negate %0 : tensor<4xf32>\n",
            "    %1 = stablehlo.negate %0_1 : tensor<4xf32>\n",
            "    %x_4 = stablehlo.negate %1 : tensor<4xf32>\n",
            "    return %x_4 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        assert_eq!(printed, expected);

        let reparsed = parse_mlir(&printed).expect("reparse colliding SSA names");
        assert_eq!(print_mlir(&reparsed), expected);

        // Pre-existing explicit `%x_2` appearing before the first `%x` must also be skipped.
        let pre_module =
            build_negate_chain_module("main", &[Some("x_2"), Some("x"), Some("x"), Some("x")]);
        let pre_printed = print_mlir(&pre_module);
        let pre_expected = concat!(
            "module @ssa_collision_test {\n",
            "  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %x_2 = stablehlo.negate %arg0 : tensor<4xf32>\n",
            "    %x = stablehlo.negate %x_2 : tensor<4xf32>\n",
            "    %x_1 = stablehlo.negate %x : tensor<4xf32>\n",
            "    %x_3 = stablehlo.negate %x_1 : tensor<4xf32>\n",
            "    return %x_3 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        assert_eq!(pre_printed, pre_expected);
    }

    #[test]
    fn test_ssa_collision_suffix_resets_per_function() {
        let mut module = build_negate_chain_module(
            "first",
            &[Some("layout_in"), Some("layout_in"), Some("layout_in")],
        );
        add_negate_chain_func(
            &mut module,
            "second",
            &[Some("layout_in"), Some("layout_in"), Some("layout_in")],
        );

        let printed = print_mlir(&module);
        let expected = concat!(
            "module @ssa_collision_test {\n",
            "  func.func @first(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %layout_in = stablehlo.negate %arg0 : tensor<4xf32>\n",
            "    %layout_in_1 = stablehlo.negate %layout_in : tensor<4xf32>\n",
            "    %layout_in_2 = stablehlo.negate %layout_in_1 : tensor<4xf32>\n",
            "    return %layout_in_2 : tensor<4xf32>\n",
            "  }\n",
            "  func.func @second(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %layout_in = stablehlo.negate %arg0 : tensor<4xf32>\n",
            "    %layout_in_1 = stablehlo.negate %layout_in : tensor<4xf32>\n",
            "    %layout_in_2 = stablehlo.negate %layout_in_1 : tensor<4xf32>\n",
            "    return %layout_in_2 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        assert_eq!(printed, expected);
    }

    #[test]
    fn test_ssa_collision_scaling_thousands_of_duplicate_names() {
        let count = 5_000usize;
        let names = vec![Some("layout_in"); count];
        let module = build_negate_chain_module("main", &names);

        let printed = print_mlir(&module);
        assert!(printed.contains("    %layout_in = stablehlo.negate %arg0 : tensor<4xf32>\n"));
        assert!(
            printed.contains("    %layout_in_1 = stablehlo.negate %layout_in : tensor<4xf32>\n")
        );
        assert!(
            printed.contains(
                "    %layout_in_2500 = stablehlo.negate %layout_in_2499 : tensor<4xf32>\n"
            )
        );
        assert!(
            printed.contains(
                "    %layout_in_4999 = stablehlo.negate %layout_in_4998 : tensor<4xf32>\n"
            )
        );
        assert!(printed.contains("    return %layout_in_4999 : tensor<4xf32>\n"));

        let reparsed = parse_mlir(&printed).expect("reparse large duplicate-name module");
        assert_eq!(print_mlir(&reparsed), printed);
    }
}
