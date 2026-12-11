//! Zero-C++ MLIR & StableHLO text parser and [`MlirParseTranslator`] (`castforge::ir::parser`).

use crate::ir::{
    Attribute, BlockId, DType, Dim, Location, Module, OpName, RegionId, TensorType, Type, ValueId,
};
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ParseError {
    #[error("Line {line}: {message}")]
    Syntax { line: usize, message: String },

    #[error("Line {line}: Undefined SSA value `%{name}`")]
    UndefinedValue { line: usize, name: String },
}

pub struct MlirParser {
    pub(crate) value_map: HashMap<String, ValueId>,
    value_scopes: Vec<HashMap<String, ValueId>>,
    loc_aliases: HashMap<String, Location>,
}

/// Maximum nested region depth allowed during parsing to prevent stack overflow on crafted inputs.
pub const MAX_REGION_NESTING_DEPTH: usize = 64;

impl Default for MlirParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MlirParser {
    pub fn new() -> Self {
        Self {
            value_map: HashMap::new(),
            value_scopes: Vec::new(),
            loc_aliases: HashMap::new(),
        }
    }

    pub fn parse_module(&mut self, input: &str) -> Result<Module, ParseError> {
        let mut module = Module::new(None);
        let mut block_stack: Vec<BlockId> = vec![module.body_block()];
        let mut region_stack: Vec<RegionId> = vec![module.root_region];
        self.value_map.clear();
        self.value_scopes.clear();
        self.loc_aliases.clear();

        let expanded = expand_compact_mlir_lines(input);
        let mut logical_lines: Vec<(usize, String)> = Vec::new();
        for (idx, raw_line) in expanded.lines().enumerate() {
            let line_no = idx + 1;
            let line = strip_line_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            let prev_incomplete = logical_lines.last().is_some_and(|(_, prev)| {
                let open_p = prev.chars().filter(|&c| c == '(').count();
                let close_p = prev.chars().filter(|&c| c == ')').count();
                let open_b = prev.chars().filter(|&c| c == '[').count();
                let close_b = prev.chars().filter(|&c| c == ']').count();
                open_p > close_p || open_b > close_b
            });
            let is_continuation = prev_incomplete
                || line.starts_with(':')
                || line.starts_with("->")
                || line.starts_with("applies ")
                || line.starts_with("across ")
                || (line.starts_with('{') && !line.ends_with('{'))
                || line.starts_with('[');
            if is_continuation && let Some((_prev_ln, prev_text)) = logical_lines.last_mut() {
                prev_text.push(' ');
                prev_text.push_str(line);
                continue;
            }
            logical_lines.push((line_no, line.to_string()));
        }

        let mut module_brace_open = false;
        let mut last_line_no = 1usize;

        for (line_no, line_buf) in logical_lines {
            last_line_no = line_no;
            let line = line_buf.as_str();

            if line.starts_with('#') {
                if let Some((alias_raw, rhs_raw)) = line.split_once('=')
                    && let Some(loc_inner) = rhs_raw
                        .trim()
                        .strip_prefix("loc(")
                        .and_then(|s| s.strip_suffix(')'))
                {
                    let alias = alias_raw.trim().trim_start_matches('#').to_string();
                    let loc = parse_loc_inner(loc_inner, &self.loc_aliases);
                    self.loc_aliases.insert(alias, loc);
                }
                continue;
            }

            if let Some(rest) = line.strip_prefix("module") {
                let rest = rest.trim();
                if let Some(at_rest) = rest.strip_prefix('@') {
                    let name_end = at_rest
                        .find(|c: char| c.is_whitespace() || c == '{')
                        .unwrap_or(at_rest.len());
                    module.name = Some(at_rest[..name_end].to_string());
                }
                if rest.ends_with('{') {
                    module_brace_open = true;
                }
                continue;
            }

            if let Some(after_close) = line.strip_prefix('}') {
                let (after_close, _loc) = extract_trailing_loc(after_close);
                let after_close = after_close.trim();
                if after_close == "{" {
                    if block_stack.len() <= 1 {
                        return Err(ParseError::Syntax {
                            line: line_no,
                            message: "Unexpected `} {` without enclosing operation".to_string(),
                        });
                    }
                    block_stack.pop();
                    region_stack.pop();
                    if let Some(prev_map) = self.value_scopes.pop() {
                        self.value_map = prev_map;
                    }
                    let parent_blk = *block_stack.last().unwrap_or(&module.body_block());
                    if let Some(&op_id) = module.blocks[parent_blk].ops.last() {
                        let sub_blk = module.create_block(None);
                        let sub_reg = module.create_region(vec![sub_blk]);
                        module.ops[op_id].regions.push(sub_reg);
                        self.value_scopes.push(self.value_map.clone());
                        block_stack.push(sub_blk);
                        region_stack.push(sub_reg);
                    }
                    continue;
                } else if after_close.is_empty() {
                    if block_stack.len() > 1 {
                        block_stack.pop();
                        region_stack.pop();
                        if let Some(prev_map) = self.value_scopes.pop() {
                            self.value_map = prev_map;
                        }
                    } else if module_brace_open {
                        module_brace_open = false;
                    } else {
                        return Err(ParseError::Syntax {
                            line: line_no,
                            message: "Unmatched closing brace `}`".to_string(),
                        });
                    }
                    continue;
                }
            }

            if let Some(caret_rest) = line.strip_prefix('^')
                && caret_rest.ends_with(':')
            {
                let header = caret_rest[..caret_rest.len() - 1].trim();
                let current_blk = *block_stack.last().unwrap_or(&module.body_block());
                let (label, args_str) = if let Some(open_p) = header.find('(') {
                    let close_p =
                        find_matching_delim(&header[open_p + 1..], '(', ')').ok_or_else(|| {
                            ParseError::Syntax {
                                line: line_no,
                                message: format!("Unclosed `(` in block header `^{header}:`"),
                            }
                        })? + open_p
                            + 1;
                    (
                        header[..open_p].trim().to_string(),
                        Some(&header[open_p + 1..close_p]),
                    )
                } else {
                    (header.to_string(), None)
                };
                let cur_blk_ref = &module.blocks[current_blk];
                let need_new_block = cur_blk_ref.label.is_some()
                    || !cur_blk_ref.ops.is_empty()
                    || !cur_blk_ref.arguments.is_empty();
                let target_blk = if need_new_block {
                    let new_blk = module.create_block(Some(label));
                    if let Some(&cur_reg) = region_stack.last() {
                        module.regions[cur_reg].blocks.push(new_blk);
                    }
                    if let Some(top) = block_stack.last_mut() {
                        *top = new_blk;
                    }
                    new_blk
                } else {
                    module.blocks[current_blk].label = Some(label);
                    current_blk
                };
                if let Some(args_inner) = args_str {
                    for arg_item in split_top_level(args_inner, ',') {
                        let arg_item = arg_item.trim();
                        if arg_item.is_empty() {
                            continue;
                        }
                        let (val_str, ty_str) =
                            arg_item.split_once(':').ok_or_else(|| ParseError::Syntax {
                                line: line_no,
                                message: format!("Invalid block argument `{arg_item}`"),
                            })?;
                        let ssa = val_str.trim().trim_start_matches('%').to_string();
                        let ty = parse_type(strip_trailing_arg_attrs(ty_str.trim()), line_no)?;
                        let val_id = module.add_block_argument(target_blk, Some(ssa.clone()), ty);
                        self.value_map.insert(ssa, val_id);
                    }
                }
                continue;
            }

            if line.starts_with("func.func ") {
                if block_stack.len() >= MAX_REGION_NESTING_DEPTH {
                    return Err(ParseError::Syntax {
                        line: line_no,
                        message: format!(
                            "Region nesting depth exceeds limit ({MAX_REGION_NESTING_DEPTH})"
                        ),
                    });
                }
                let outer_map = std::mem::take(&mut self.value_map);
                if let Some((fn_reg, fn_blk)) =
                    self.parse_func_header(&mut module, line, line_no)?
                {
                    self.value_scopes.push(outer_map);
                    block_stack.push(fn_blk);
                    region_stack.push(fn_reg);
                } else {
                    self.value_map = outer_map;
                }
                continue;
            }

            let current_block = *block_stack.last().unwrap_or(&module.body_block());
            if let Some((sub_reg, sub_blk)) =
                self.parse_operation_line(&mut module, current_block, line, line_no)?
            {
                if block_stack.len() >= MAX_REGION_NESTING_DEPTH {
                    return Err(ParseError::Syntax {
                        line: line_no,
                        message: format!(
                            "Region nesting depth exceeds limit ({MAX_REGION_NESTING_DEPTH})"
                        ),
                    });
                }
                self.value_scopes.push(self.value_map.clone());
                block_stack.push(sub_blk);
                region_stack.push(sub_reg);
            }
        }

        if block_stack.len() > 1 || module_brace_open {
            return Err(ParseError::Syntax {
                line: last_line_no,
                message: "Unclosed region or module brace `{`".to_string(),
            });
        }

        Ok(module)
    }

    fn parse_operation_line(
        &mut self,
        module: &mut Module,
        block: BlockId,
        line: &str,
        line_no: usize,
    ) -> Result<Option<(RegionId, BlockId)>, ParseError> {
        let opens_region = line.trim_end().ends_with('{');
        let line_no_brace = if opens_region {
            line.trim_end().trim_end_matches('{').trim_end()
        } else {
            line
        };
        // Strip optional trailing `loc(...)`
        let (line, location) = extract_trailing_loc_with_aliases(line_no_brace, &self.loc_aliases);

        // Split LHS results if `=` is present before any quotes/braces
        let (lhs_names, rhs) = if let Some(eq_idx) = find_top_level_eq(line) {
            let lhs = line[..eq_idx].trim();
            let names: Vec<String> = lhs
                .split(',')
                .map(|s| s.trim().trim_start_matches('%').to_string())
                .collect();
            (names, line[eq_idx + 1..].trim())
        } else {
            (Vec::new(), line.trim())
        };

        // 1. Check if Generic MLIR form: `"dialect.op"(...)`
        if rhs.starts_with('"') {
            self.parse_generic_op(module, block, lhs_names, rhs, location, line_no)?;
            return Ok(Self::attach_nested_region_if_opened(
                module,
                block,
                opens_region,
            ));
        }

        // 2. Check `return` / `func.return` / `stablehlo.return`
        if let Some(rest) = rhs
            .strip_prefix("func.return")
            .or_else(|| rhs.strip_prefix("return"))
        {
            let rest = rest.trim();
            let mut operands = SmallVec::new();
            if !rest.is_empty() {
                let (ops_part, _tys_part) = rest.split_once(':').unwrap_or((rest, ""));
                for op_tok in split_top_level(ops_part, ',') {
                    let ssa = op_tok.trim().trim_start_matches('%');
                    if !ssa.is_empty() {
                        let val_id =
                            *self
                                .value_map
                                .get(ssa)
                                .ok_or_else(|| ParseError::UndefinedValue {
                                    line: line_no,
                                    name: ssa.to_string(),
                                })?;
                        operands.push(val_id);
                    }
                }
            }
            module.add_operation(
                block,
                OpName::new("func", "return"),
                operands,
                Vec::new(),
                IndexMap::new(),
                Vec::new(),
                true,
                location,
            );
            return Ok(None);
        }

        if let Some(rest) = rhs.strip_prefix("stablehlo.return") {
            let rest = rest.trim();
            let mut operands = SmallVec::new();
            if !rest.is_empty() {
                let (ops_part, _tys_part) = rest.split_once(':').unwrap_or((rest, ""));
                for op_tok in split_top_level(ops_part, ',') {
                    let ssa = op_tok.trim().trim_start_matches('%');
                    if !ssa.is_empty() {
                        let val_id =
                            *self
                                .value_map
                                .get(ssa)
                                .ok_or_else(|| ParseError::UndefinedValue {
                                    line: line_no,
                                    name: ssa.to_string(),
                                })?;
                        operands.push(val_id);
                    }
                }
            }
            module.add_operation(
                block,
                OpName::new("stablehlo", "return"),
                operands,
                Vec::new(),
                IndexMap::new(),
                Vec::new(),
                true,
                location,
            );
            return Ok(None);
        }

        // 3. Custom / Pretty syntax: `<op_name> ...`
        let op_end = rhs
            .find(|c: char| c.is_whitespace() || c == '(')
            .unwrap_or(rhs.len());
        let op_name = OpName::parse(&rhs[..op_end]);
        let rest = rhs[op_end..].trim();

        // Special case: `stablehlo.reduce(%in init: %init) applies <op> across dimensions = [...]`
        if op_name.dialect == "stablehlo" && op_name.name == "reduce" && rest.starts_with('(') {
            self.parse_reduce_short_op(module, block, lhs_names, rest, location, line_no)?;
            return Ok(Self::attach_nested_region_if_opened(
                module,
                block,
                opens_region,
            ));
        }

        // Special case: `func.call @callee(%a, %b) : (...) -> ...`
        if op_name.dialect == "func" && op_name.name == "call" {
            let colon_idx = find_top_level_colon(rest).ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: "Expected `:` type signature in `func.call`".to_string(),
            })?;
            let call_part = rest[..colon_idx].trim();
            let ty_part = rest[colon_idx + 1..].trim();
            let open_paren = call_part.find('(').ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: "Expected `(` in `func.call`".to_string(),
            })?;
            let callee = call_part[..open_paren]
                .trim()
                .trim_start_matches('@')
                .to_string();
            let close_paren = find_matching_delim(&call_part[open_paren + 1..], '(', ')')
                .ok_or_else(|| ParseError::Syntax {
                    line: line_no,
                    message: "Unclosed `(` in `func.call`".to_string(),
                })?
                + open_paren
                + 1;
            let args_inner = &call_part[open_paren + 1..close_paren];
            let mut operands = SmallVec::new();
            for tok in split_top_level(args_inner, ',') {
                let ssa = tok.trim().trim_start_matches('%');
                if !ssa.is_empty() {
                    let val_id =
                        *self
                            .value_map
                            .get(ssa)
                            .ok_or_else(|| ParseError::UndefinedValue {
                                line: line_no,
                                name: ssa.to_string(),
                            })?;
                    operands.push(val_id);
                }
            }
            let parsed_ty = parse_type(ty_part, line_no)?;
            let result_types = match parsed_ty {
                Type::Function { results, .. } => results,
                other => vec![other],
            };
            let named_results: Vec<(Option<String>, Type)> = result_types
                .into_iter()
                .enumerate()
                .map(|(i, t)| (lhs_names.get(i).cloned(), t))
                .collect();
            let mut attrs = IndexMap::new();
            attrs.insert("callee".to_string(), Attribute::SymbolRef(callee));
            let op_id = module.add_operation(
                block,
                op_name,
                operands,
                named_results,
                attrs,
                Vec::new(),
                true,
                location,
            );
            for (i, name) in lhs_names.into_iter().enumerate() {
                if let Some(&val_id) = module.ops[op_id].results.get(i) {
                    self.value_map.insert(name, val_id);
                }
            }
            return Ok(None);
        }

        // Special case: `stablehlo.constant dense<...> : tensor<...>`
        if op_name.dialect == "stablehlo" && op_name.name == "constant" {
            let colon_idx = find_top_level_colon(rest).ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: "Expected `: <type>` in `stablehlo.constant`".to_string(),
            })?;
            let literal_part = rest[..colon_idx].trim();
            let ty = parse_type(rest[colon_idx + 1..].trim(), line_no)?;
            let tensor_ty = ty
                .as_tensor()
                .cloned()
                .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32));

            let val_attr = if let Some(inner) = literal_part
                .strip_prefix("dense<")
                .and_then(|s| s.strip_suffix('>'))
            {
                let base_key = lhs_names
                    .first()
                    .cloned()
                    .unwrap_or_else(|| format!("const_{}", module.tensor_store.len()));
                let res_key = if module.tensor_store.get(&base_key).is_some() {
                    format!("{}_{}", base_key, module.tensor_store.len())
                } else {
                    base_key
                };
                let num_elems = tensor_ty.num_elements().unwrap_or(1) as usize;
                if let Some(f32_vals) = crate::ir::parse_dense_f32_literal(inner, num_elems) {
                    module.tensor_store.insert(crate::ir::TensorEntry::from_f32(
                        res_key,
                        tensor_ty.clone(),
                        f32_vals,
                    ));
                }
                Attribute::DenseElements {
                    ty: tensor_ty,
                    raw_literal: inner.to_string(),
                }
            } else if let Some(key) = literal_part
                .strip_prefix("dense_resource<")
                .and_then(|s| s.strip_suffix('>'))
            {
                Attribute::TensorRef {
                    key: key.trim().to_string(),
                    ty: tensor_ty,
                }
            } else {
                Attribute::Opaque(literal_part.to_string())
            };

            let mut attrs = IndexMap::new();
            attrs.insert("value".to_string(), val_attr);
            let res_name = lhs_names.into_iter().next();
            let op_id = module.add_operation(
                block,
                op_name,
                SmallVec::new(),
                vec![(res_name.clone(), ty)],
                attrs,
                Vec::new(),
                true,
                location,
            );
            if let Some(name) = res_name {
                self.value_map.insert(name, module.ops[op_id].results[0]);
            }
            return Ok(None);
        }

        // General custom syntax: `<operands> [, dims = [...]] [{attrs}] : <type_or_fn_type>`
        let colon_idx = find_top_level_colon(rest).ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: format!("Expected `:` type signature in operation `{rhs}`"),
        })?;
        let before_colon = rest[..colon_idx].trim();
        let after_colon = rest[colon_idx + 1..].trim();

        let mut operands = SmallVec::new();
        let mut attrs = IndexMap::new();

        // Extract optional `{...}` attribute dictionary in `before_colon`
        let before_attrs = if let Some(brace_idx) = before_colon.find('{') {
            let dict_str = &before_colon[brace_idx..];
            parse_attr_dict(dict_str, &mut attrs);
            before_colon[..brace_idx].trim()
        } else {
            before_colon
        };

        for item in split_top_level(before_attrs, ',') {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            if let Some(dims_rest) = item.strip_prefix("dims") {
                let dims_rest = dims_rest.trim().trim_start_matches('=').trim();
                let nums = parse_int_list(dims_rest);
                let attr_key = if op_name.name == "transpose" {
                    "permutation"
                } else {
                    "broadcast_dimensions"
                };
                attrs.insert(attr_key.to_string(), Attribute::DenseIntArray(nums));
            } else if let Some(dim_rest) = item
                .strip_prefix("dimension")
                .or_else(|| item.strip_prefix("dim"))
            {
                let dim_rest = dim_rest.trim().trim_start_matches('=').trim();
                let dim_num = dim_rest.split(':').next().unwrap_or(dim_rest).trim();
                if let Ok(d) = dim_num.parse::<i64>() {
                    let attr_key = if op_name.name == "concatenate" {
                        "dimension"
                    } else {
                        "iota_dimension"
                    };
                    attrs.insert(attr_key.to_string(), Attribute::Int(d));
                }
            } else if let Some(cd_rest) = item.strip_prefix("contracting_dims") {
                let cd_rest = cd_rest.trim().trim_start_matches('=').trim();
                if let Some((l_str, r_str)) = cd_rest.split_once('x') {
                    let l_dims = parse_int_list(l_str);
                    let r_dims = parse_int_list(r_str);
                    if l_dims != [1] || r_dims != [0] {
                        attrs.insert(
                            "lhs_contracting_dimensions".to_string(),
                            Attribute::DenseIntArray(l_dims),
                        );
                        attrs.insert(
                            "rhs_contracting_dimensions".to_string(),
                            Attribute::DenseIntArray(r_dims),
                        );
                    }
                }
            } else if let Some(bd_rest) = item.strip_prefix("batching_dims") {
                let bd_rest = bd_rest.trim().trim_start_matches('=').trim();
                if let Some((l_str, r_str)) = bd_rest.split_once('x') {
                    let l_dims = parse_int_list(l_str);
                    let r_dims = parse_int_list(r_str);
                    if !l_dims.is_empty() || !r_dims.is_empty() {
                        attrs.insert(
                            "lhs_batching_dimensions".to_string(),
                            Attribute::DenseIntArray(l_dims),
                        );
                        attrs.insert(
                            "rhs_batching_dimensions".to_string(),
                            Attribute::DenseIntArray(r_dims),
                        );
                    }
                }
            } else if let Some(ssa) = item.strip_prefix('%') {
                let val_id =
                    *self
                        .value_map
                        .get(ssa.trim())
                        .ok_or_else(|| ParseError::UndefinedValue {
                            line: line_no,
                            name: ssa.trim().to_string(),
                        })?;
                operands.push(val_id);
            } else if op_name.name == "compare"
                && matches!(item, "EQ" | "NE" | "LT" | "LE" | "GT" | "GE")
            {
                attrs.insert(
                    "comparison_direction".to_string(),
                    Attribute::String(item.to_string()),
                );
            }
        }

        let is_terminator_op = matches!(op_name.name.as_str(), "return" | "yield");
        let named_results: Vec<(Option<String>, Type)> = if lhs_names.is_empty() && is_terminator_op
        {
            Vec::new()
        } else {
            let parsed_ty = parse_type(after_colon, line_no)?;
            let result_types: Vec<Type> = match parsed_ty {
                Type::Function { results, .. } => results,
                other => vec![other],
            };
            result_types
                .into_iter()
                .enumerate()
                .map(|(i, t)| (lhs_names.get(i).cloned(), t))
                .collect()
        };

        let op_id = module.add_operation(
            block,
            op_name,
            operands,
            named_results,
            attrs,
            Vec::new(),
            true,
            location,
        );

        for (i, name) in lhs_names.into_iter().enumerate() {
            if let Some(&val_id) = module.ops[op_id].results.get(i) {
                self.value_map.insert(name, val_id);
            }
        }

        Ok(Self::attach_nested_region_if_opened(
            module,
            block,
            opens_region,
        ))
    }

    fn attach_nested_region_if_opened(
        module: &mut Module,
        block: BlockId,
        opens_region: bool,
    ) -> Option<(RegionId, BlockId)> {
        if !opens_region {
            return None;
        }
        let op_id = *module.blocks[block].ops.last()?;
        let sub_blk = module.create_block(None);
        let sub_reg = module.create_region(vec![sub_blk]);
        module.ops[op_id].regions.push(sub_reg);
        Some((sub_reg, sub_blk))
    }
}

impl MlirParser {
    pub(crate) fn parse_func_header(
        &mut self,
        module: &mut Module,
        line: &str,
        line_no: usize,
    ) -> Result<Option<(RegionId, BlockId)>, ParseError> {
        self.value_map.clear();
        let has_body = line.trim_end().ends_with('{');
        let (line, fn_loc) = extract_trailing_loc_with_aliases(
            line.trim().trim_end_matches('{').trim(),
            &self.loc_aliases,
        );
        let after_kw = line.trim_start_matches("func.func").trim();
        let is_private = after_kw.starts_with("private ");
        let at_idx = line.find('@').ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: "Expected `@func_name` in `func.func`".to_string(),
        })?;
        let after_at = &line[at_idx + 1..];
        let open_paren = after_at.find('(').ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: "Expected `(` after function name".to_string(),
        })?;
        let sym_name = after_at[..open_paren].trim().to_string();

        // Find matching close paren for argument list
        let args_part = &after_at[open_paren + 1..];
        let close_paren =
            find_matching_delim(args_part, '(', ')').ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: "Unclosed argument list in `func.func`".to_string(),
            })?;
        let args_str = &args_part[..close_paren];
        let after_args = args_part[close_paren + 1..].trim();

        let fn_block = module.create_block(None);
        let fn_region = module.create_region(vec![fn_block]);

        let mut input_types = Vec::new();
        for arg_item in split_top_level(args_str, ',') {
            let arg_item = arg_item.trim();
            if arg_item.is_empty() {
                continue;
            }
            let (val_str, ty_str) = arg_item.split_once(':').ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: format!("Invalid function argument `{arg_item}`"),
            })?;
            let ssa = val_str.trim().trim_start_matches('%').to_string();
            let ty = parse_type(strip_trailing_arg_attrs(ty_str.trim()), line_no)?;
            input_types.push(ty.clone());
            let val_id = module.add_block_argument(fn_block, Some(ssa.clone()), ty);
            self.value_map.insert(ssa, val_id);
        }

        let mut extra_fn_attrs = IndexMap::new();
        let after_args_no_attrs = if let Some(attr_kw_idx) = after_args.find("attributes")
            && let Some(brace_rel) = after_args[attr_kw_idx..].find('{')
        {
            let brace_idx = attr_kw_idx + brace_rel;
            let dict_slice = after_args[brace_idx..].trim().trim_end_matches('{').trim();
            parse_attr_dict(dict_slice, &mut extra_fn_attrs);
            after_args[..attr_kw_idx].trim()
        } else {
            after_args
        };

        let mut result_types = Vec::new();
        if let Some(arrow_rest) = after_args_no_attrs.strip_prefix("->") {
            let ret_part = arrow_rest.trim().trim_end_matches('{').trim();
            if ret_part.starts_with('(') && ret_part.ends_with(')') {
                let inner = &ret_part[1..ret_part.len() - 1];
                for item in split_top_level(inner, ',') {
                    if !item.trim().is_empty() {
                        result_types
                            .push(parse_type(strip_trailing_arg_attrs(item.trim()), line_no)?);
                    }
                }
            } else if !ret_part.is_empty() {
                result_types.push(parse_type(strip_trailing_arg_attrs(ret_part), line_no)?);
            }
        }

        let mut attrs = IndexMap::new();
        attrs.insert("sym_name".to_string(), Attribute::String(sym_name));
        if is_private {
            attrs.insert(
                "sym_visibility".to_string(),
                Attribute::String("private".to_string()),
            );
        }
        attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: input_types,
                results: result_types,
            }),
        );
        for (k, v) in extra_fn_attrs {
            attrs.insert(k, v);
        }

        let root_block = module.body_block();
        let regions = if has_body {
            vec![fn_region]
        } else {
            Vec::new()
        };
        module.add_operation(
            root_block,
            OpName::new("func", "func"),
            SmallVec::new(),
            Vec::new(),
            attrs,
            regions,
            true,
            fn_loc,
        );

        if has_body {
            Ok(Some((fn_region, fn_block)))
        } else {
            module.remove_region(fn_region);
            Ok(None)
        }
    }

    pub(crate) fn parse_reduce_short_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        rest: &str,
        location: Location,
        line_no: usize,
    ) -> Result<(), ParseError> {
        let close_paren =
            find_matching_delim(&rest[1..], '(', ')').ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: "Unclosed `(` in `stablehlo.reduce`".to_string(),
            })? + 1;
        let inside_parens = &rest[1..close_paren];
        let (in_part, init_part) =
            inside_parens
                .split_once("init:")
                .ok_or_else(|| ParseError::Syntax {
                    line: line_no,
                    message: "Expected `init:` in `stablehlo.reduce`".to_string(),
                })?;

        let mut operands = SmallVec::new();
        for tok in [in_part.trim(), init_part.trim()] {
            let ssa = tok.trim_start_matches('%').trim();
            let val_id = *self
                .value_map
                .get(ssa)
                .ok_or_else(|| ParseError::UndefinedValue {
                    line: line_no,
                    name: ssa.to_string(),
                })?;
            operands.push(val_id);
        }

        let after_parens = rest[close_paren + 1..].trim();
        let colon_idx = find_top_level_colon(after_parens).ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: "Expected `:` type signature in `stablehlo.reduce`".to_string(),
        })?;
        let spec_part = after_parens[..colon_idx].trim();
        let ty_part = after_parens[colon_idx + 1..].trim();

        let mut attrs = IndexMap::new();
        let spec_no_attrs = if let Some(brace_idx) = spec_part.find('{') {
            parse_attr_dict(&spec_part[brace_idx..], &mut attrs);
            spec_part[..brace_idx].trim()
        } else {
            spec_part
        };
        if let Some(applies_rest) = spec_no_attrs.strip_prefix("applies") {
            let applies_rest = applies_rest.trim();
            if let Some((reducer, dims_part)) = applies_rest.split_once("across") {
                attrs.insert(
                    "reducer".to_string(),
                    Attribute::String(reducer.trim().to_string()),
                );
                if let Some((_, bracket_part)) = dims_part.split_once('=') {
                    let dims = parse_int_list(bracket_part.trim());
                    attrs.insert("dimensions".to_string(), Attribute::DenseIntArray(dims));
                }
            }
        }

        let parsed_ty = parse_type(ty_part, line_no)?;
        let result_types = match parsed_ty {
            Type::Function { results, .. } => results,
            other => vec![other],
        };
        let named_results: Vec<(Option<String>, Type)> = result_types
            .into_iter()
            .enumerate()
            .map(|(i, t)| (lhs_names.get(i).cloned(), t))
            .collect();

        let op_id = module.add_operation(
            block,
            OpName::new("stablehlo", "reduce"),
            operands,
            named_results,
            attrs,
            Vec::new(),
            true,
            location,
        );
        for (i, name) in lhs_names.into_iter().enumerate() {
            if let Some(&val_id) = module.ops[op_id].results.get(i) {
                self.value_map.insert(name, val_id);
            }
        }
        Ok(())
    }

    pub(crate) fn parse_generic_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        rhs: &str,
        location: Location,
        line_no: usize,
    ) -> Result<(), ParseError> {
        let second_quote = rhs[1..].find('"').ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: "Unclosed operation name quote".to_string(),
        })? + 1;
        let op_name = OpName::parse(&rhs[1..second_quote]);
        let after_name = rhs[second_quote + 1..].trim();

        let open_paren = after_name.find('(').ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: "Expected `(` after generic operation name".to_string(),
        })?;
        let close_paren =
            find_matching_delim(&after_name[open_paren + 1..], '(', ')').ok_or_else(|| {
                ParseError::Syntax {
                    line: line_no,
                    message: "Unclosed operand list `(`".to_string(),
                }
            })? + open_paren
                + 1;

        let operands_str = &after_name[open_paren + 1..close_paren];
        let mut operands = SmallVec::new();
        for tok in split_top_level(operands_str, ',') {
            let tok = tok.trim();
            if tok.is_empty() {
                continue;
            }
            let ssa = tok.trim_start_matches('%');
            let val_id = *self
                .value_map
                .get(ssa)
                .ok_or_else(|| ParseError::UndefinedValue {
                    line: line_no,
                    name: ssa.to_string(),
                })?;
            operands.push(val_id);
        }

        let after_operands = after_name[close_paren + 1..].trim();
        let colon_idx = find_top_level_colon(after_operands).ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: "Expected `:` type signature in generic op".to_string(),
        })?;

        let attr_part = after_operands[..colon_idx].trim();
        let mut attrs = IndexMap::new();
        if !attr_part.is_empty() {
            parse_attr_dict(attr_part, &mut attrs);
        }

        let fn_ty = parse_type(after_operands[colon_idx + 1..].trim(), line_no)?;
        let result_types = match fn_ty {
            Type::Function { results, .. } => results,
            other => vec![other],
        };

        let named_results: Vec<(Option<String>, Type)> = result_types
            .into_iter()
            .enumerate()
            .map(|(i, t)| (lhs_names.get(i).cloned(), t))
            .collect();

        let op_id = module.add_operation(
            block,
            op_name,
            operands,
            named_results,
            attrs,
            Vec::new(),
            false,
            location,
        );

        for (i, name) in lhs_names.into_iter().enumerate() {
            if let Some(&val_id) = module.ops[op_id].results.get(i) {
                self.value_map.insert(name, val_id);
            }
        }

        Ok(())
    }
}

pub(crate) fn strip_line_comment(s: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                in_quotes = false;
            }
        } else if bytes[i] == b'"' {
            in_quotes = true;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            return &s[..i];
        }
        i += 1;
    }
    s
}

fn parse_loc_inner(loc_part: &str, aliases: &HashMap<String, Location>) -> Location {
    let loc_part = loc_part.trim();
    if let Some(alias) = loc_part.strip_prefix('#')
        && let Some(resolved) = aliases.get(alias.trim())
    {
        return resolved.clone();
    }
    if loc_part == "unknown" {
        Location::Unknown
    } else if let Some(after_quote) = loc_part.strip_prefix('"')
        && let Some((file, rest)) = after_quote.split_once("\":")
        && let Some((l_str, c_str)) = rest.split_once(':')
        && let (Ok(l), Ok(c)) = (l_str.parse::<u32>(), c_str.parse::<u32>())
    {
        Location::FileLineCol {
            file: file.to_string(),
            line: l,
            col: c,
        }
    } else {
        Location::Named(loc_part.trim_matches('"').to_string())
    }
}

pub(crate) fn extract_trailing_loc_with_aliases<'a>(
    line: &'a str,
    aliases: &HashMap<String, Location>,
) -> (&'a str, Location) {
    if let Some(idx) = line.rfind(" loc(") {
        let loc_part = line[idx + 5..].trim().trim_end_matches(')');
        let loc = parse_loc_inner(loc_part, aliases);
        (&line[..idx], loc)
    } else {
        (line, Location::Unknown)
    }
}

pub(crate) fn extract_trailing_loc(line: &str) -> (&str, Location) {
    let empty = HashMap::new();
    extract_trailing_loc_with_aliases(line, &empty)
}

fn strip_trailing_arg_attrs(ty_str: &str) -> &str {
    let s = ty_str.trim();
    if s.ends_with('}')
        && let Some(open_rel) = s.rfind('{')
    {
        let before = s[..open_rel].trim_end();
        if !before.is_empty()
            && !before.contains("!quant.uniform")
            && find_matching_delim(&s[open_rel + 1..], '{', '}')
                .is_some_and(|off| open_rel + 1 + off + 1 == s.len())
        {
            return before;
        }
    }
    s
}

fn expand_compact_mlir_lines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for line in input.lines() {
        let trimmed = strip_line_comment(line).trim();
        if trimmed.contains('{') || trimmed.contains('}') {
            expand_compact_single_line(trimmed, &mut out);
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn is_inline_attr_dict(header_before_brace: &str, inner: &str) -> bool {
    let inner_t = inner.trim();
    if header_before_brace.trim_end().ends_with("attributes") {
        return true;
    }
    let has_region_stmt = inner_t.starts_with("func.func")
        || inner_t.starts_with("func.return")
        || inner_t.starts_with("stablehlo.")
        || inner_t.starts_with("cf.")
        || inner_t.starts_with("scf.")
        || inner_t.starts_with("return ")
        || inner_t.starts_with('%')
        || inner_t.starts_with('^');
    !has_region_stmt && (inner_t.is_empty() || inner_t.contains('='))
}

fn expand_compact_single_line(s: &str, out: &mut String) {
    let mut cur_line = String::new();
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            let ch = s[i..].chars().next().unwrap_or('\0');
            cur_line.push(ch);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' {
            in_quotes = true;
            cur_line.push('"');
            i += 1;
            continue;
        }
        if !in_quotes && b == b'{' {
            if let Some(close_rel) = find_matching_delim(&s[i + 1..], '{', '}')
                && is_inline_attr_dict(&cur_line, &s[i + 1..i + 1 + close_rel])
            {
                let end_idx = i + 1 + close_rel + 1;
                cur_line.push_str(&s[i..end_idx]);
                i = end_idx;
                continue;
            }
            cur_line.push('{');
            let rest = s[i + 1..].trim();
            if !rest.is_empty() {
                out.push_str(cur_line.trim());
                out.push('\n');
                cur_line.clear();
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                continue;
            }
            i += 1;
            continue;
        }
        if !in_quotes && b == b'}' {
            if !cur_line.trim().is_empty() {
                out.push_str(cur_line.trim());
                out.push('\n');
                cur_line.clear();
            }
            cur_line.push('}');
            let rest = s[i + 1..].trim();
            if !rest.is_empty() && !rest.starts_with("loc(") && !rest.starts_with('{') {
                out.push_str(cur_line.trim());
                out.push('\n');
                cur_line.clear();
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                continue;
            }
            i += 1;
            continue;
        }
        let ch = s[i..].chars().next().unwrap_or('\0');
        cur_line.push(ch);
        i += ch.len_utf8();
    }
    if !cur_line.trim().is_empty() {
        out.push_str(cur_line.trim());
        out.push('\n');
    }
}

pub(crate) fn find_top_level_eq(s: &str) -> Option<usize> {
    let mut in_quotes = false;
    for (i, c) in s.char_indices() {
        match c {
            '"' => in_quotes = !in_quotes,
            '{' | '(' | '<' if !in_quotes => return None,
            '=' if !in_quotes => return Some(i),
            _ => {}
        }
    }
    None
}

pub(crate) fn find_top_level_colon(s: &str) -> Option<usize> {
    let mut depth_brace = 0usize;
    let mut depth_angle = 0usize;
    let mut depth_brack = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            continue;
        }
        match b {
            b'"' => in_quotes = true,
            b'{' => depth_brace += 1,
            b'}' => depth_brace = depth_brace.saturating_sub(1),
            b'<' => depth_angle += 1,
            b'>' => depth_angle = depth_angle.saturating_sub(1),
            b'[' => depth_brack += 1,
            b']' => depth_brack = depth_brack.saturating_sub(1),
            b':' if depth_brace == 0 && depth_angle == 0 && depth_brack == 0 => {
                return Some(i);
            }
            _ => {}
        }
    }
    None
}

pub(crate) fn find_matching_delim(s: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 1usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_quotes = false;
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

pub(crate) fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_quotes = false;
            }
        } else {
            match c {
                '"' => in_quotes = true,
                '(' | '<' | '[' | '{' => depth += 1,
                ')' | '>' | ']' | '}' => depth = depth.saturating_sub(1),
                c if c == sep && depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + c.len_utf8();
                }
                _ => {}
            }
        }
    }
    out.push(&s[start..]);
    out
}

pub(crate) fn parse_int_list(s: &str) -> Vec<i64> {
    let inner = s
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .filter_map(|tok| tok.trim().parse::<i64>().ok())
        .collect()
}

const MAX_TYPE_ATTR_DEPTH: usize = 64;

pub(crate) fn parse_attr_dict(s: &str, attrs: &mut IndexMap<String, Attribute>) {
    parse_attr_dict_inner(s, attrs, 0);
}

fn parse_attr_dict_inner(s: &str, attrs: &mut IndexMap<String, Attribute>, depth: usize) {
    if depth > MAX_TYPE_ATTR_DEPTH {
        return;
    }
    let inner = s
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .trim();
    for entry in split_top_level(inner, ',') {
        let entry = entry.trim();
        if let Some((k, v)) = entry.split_once('=') {
            let key = k.trim().to_string();
            let val_str = v.trim();
            let attr = parse_attribute_value_inner(val_str, depth + 1);
            attrs.insert(key, attr);
        }
    }
}

#[cfg(test)]
pub(crate) fn parse_attribute_value(val_str: &str) -> Attribute {
    parse_attribute_value_inner(val_str, 0)
}

fn parse_attribute_value_inner(val_str: &str, depth: usize) -> Attribute {
    if depth > MAX_TYPE_ATTR_DEPTH {
        return Attribute::Opaque(val_str.to_string());
    }
    if val_str == "true" {
        Attribute::Bool(true)
    } else if val_str == "false" {
        Attribute::Bool(false)
    } else if let Some(stripped) = val_str.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Attribute::String(unescape_mlir_string(stripped))
    } else if let Some(sym) = val_str.strip_prefix('@') {
        Attribute::SymbolRef(sym.to_string())
    } else if let Some(arr_inner) = val_str
        .strip_prefix("array<i64:")
        .and_then(|s| s.strip_suffix('>'))
    {
        let nums = arr_inner
            .split(',')
            .filter_map(|x| x.trim().parse::<i64>().ok())
            .collect();
        Attribute::DenseIntArray(nums)
    } else if let Some(arr_inner) = val_str
        .strip_prefix("array<f64:")
        .and_then(|s| s.strip_suffix('>'))
    {
        let nums = arr_inner
            .split(',')
            .filter_map(|x| x.trim().parse::<f64>().ok())
            .collect();
        Attribute::DenseF64Array(nums)
    } else if val_str.starts_with('{') && val_str.ends_with('}') {
        let mut dict = IndexMap::new();
        parse_attr_dict_inner(val_str, &mut dict, depth + 1);
        Attribute::Dictionary(dict)
    } else if val_str.starts_with('[') && val_str.ends_with(']') {
        let inner = val_str[1..val_str.len() - 1].trim();
        if inner.is_empty() {
            return Attribute::DenseIntArray(Vec::new());
        }
        let items = split_top_level(inner, ',');
        let mut int_vals = Vec::with_capacity(items.len());
        let mut all_ints = true;
        for tok in &items {
            if let Ok(n) = tok.trim().parse::<i64>() {
                int_vals.push(n);
            } else {
                all_ints = false;
                break;
            }
        }
        if all_ints {
            Attribute::DenseIntArray(int_vals)
        } else {
            let parsed_items = items
                .into_iter()
                .map(|t| parse_attribute_value_inner(t.trim(), depth + 1))
                .collect();
            Attribute::Array(parsed_items)
        }
    } else if let Some(rest) = val_str.strip_prefix("dense_resource<") {
        if let Some((key_part, ty_part)) = rest.split_once('>') {
            let ty_str = ty_part.trim().trim_start_matches(':').trim();
            let ty = parse_type(ty_str, 0)
                .ok()
                .and_then(|t| t.as_tensor().cloned())
                .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32));
            return Attribute::TensorRef {
                key: key_part.trim().to_string(),
                ty,
            };
        }
        Attribute::Opaque(val_str.to_string())
    } else if let Some(rest) = val_str.strip_prefix("dense<") {
        if let Some(colon_idx) = find_top_level_colon(val_str) {
            let lit_part = val_str[..colon_idx].trim();
            let ty_part = val_str[colon_idx + 1..].trim();
            if let Some(inner) = lit_part
                .strip_prefix("dense<")
                .and_then(|s| s.strip_suffix('>'))
            {
                let ty = parse_type(ty_part, 0)
                    .ok()
                    .and_then(|t| t.as_tensor().cloned())
                    .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32));
                return Attribute::DenseElements {
                    ty,
                    raw_literal: inner.to_string(),
                };
            }
        }
        let _ = rest;
        Attribute::Opaque(val_str.to_string())
    } else if let Ok(i) = val_str.parse::<i64>() {
        Attribute::Int(i)
    } else if let Ok(f) = val_str.parse::<f64>() {
        Attribute::Float(f)
    } else if let Some((num_part, ty_part)) = val_str.rsplit_once(':') {
        let num_part = num_part.trim();
        let ty_part = ty_part.trim();
        if matches!(
            ty_part,
            "i1" | "i4" | "i8" | "i16" | "i32" | "i64" | "ui8" | "ui16" | "ui32" | "ui64" | "index"
        ) && let Ok(i) = num_part.parse::<i64>()
        {
            return Attribute::Int(i);
        }
        if matches!(
            ty_part,
            "f8E4M3FN" | "f8E5M2" | "f16" | "bf16" | "f32" | "f64"
        ) && let Ok(f) = num_part.parse::<f64>()
        {
            return Attribute::Float(f);
        }
        Attribute::Opaque(val_str.to_string())
    } else {
        Attribute::Opaque(val_str.to_string())
    }
}

pub fn parse_type(s: &str, line_no: usize) -> Result<Type, ParseError> {
    parse_type_inner(s, line_no, 0)
}

fn unescape_mlir_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_type_dims(
    dims: impl Iterator<Item = impl AsRef<str>>,
    line_no: usize,
    full_type: &str,
) -> Result<Vec<Dim>, ParseError> {
    let mut shape = Vec::new();
    let mut prod = 1i64;
    for dim_tok_raw in dims {
        let dim_tok = dim_tok_raw.as_ref();
        if dim_tok.is_empty() {
            continue;
        }
        if dim_tok == "?" {
            shape.push(Dim::Dynamic);
        } else if let Ok(n) = dim_tok.parse::<i64>() {
            if n < 0 {
                return Err(ParseError::Syntax {
                    line: line_no,
                    message: format!("Negative static dimension `{n}` in `{full_type}`"),
                });
            }
            prod = prod
                .checked_mul(n.max(1))
                .ok_or_else(|| ParseError::Syntax {
                    line: line_no,
                    message: format!("Tensor dimension product overflow in `{full_type}`"),
                })?;
            let max_elems = TensorType::max_tensor_elements();
            if prod > max_elems {
                return Err(ParseError::Syntax {
                    line: line_no,
                    message: format!(
                        "Tensor element count {prod} exceeds limit ({max_elems}) in `{full_type}`",
                    ),
                });
            }
            shape.push(Dim::Static(n));
        } else {
            shape.push(Dim::Symbolic(dim_tok.to_string()));
        }
    }
    Ok(shape)
}

fn parse_type_inner(s: &str, line_no: usize, depth: usize) -> Result<Type, ParseError> {
    if depth > MAX_TYPE_ATTR_DEPTH {
        return Err(ParseError::Syntax {
            line: line_no,
            message: format!("Type nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"),
        });
    }
    let s = s.trim();
    if let Some(after_open) = s.strip_prefix('(') {
        let close =
            find_matching_delim(after_open, '(', ')').ok_or_else(|| ParseError::Syntax {
                line: line_no,
                message: format!("Unclosed `(` in function type `{s}`"),
            })? + 1;
        let args_inner = &s[1..close];
        let mut inputs = Vec::new();
        for item in split_top_level(args_inner, ',') {
            if !item.trim().is_empty() {
                inputs.push(parse_type_inner(item.trim(), line_no, depth + 1)?);
            }
        }
        let rest = s[close + 1..].trim();
        let after_arrow = rest.strip_prefix("->").ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: format!("Expected `->` in function type `{s}`"),
        })?;
        let after_arrow = after_arrow.trim();
        let mut results = Vec::new();
        if after_arrow.starts_with('(') && after_arrow.ends_with(')') {
            let inner = &after_arrow[1..after_arrow.len() - 1];
            for item in split_top_level(inner, ',') {
                if !item.trim().is_empty() {
                    results.push(parse_type_inner(item.trim(), line_no, depth + 1)?);
                }
            }
        } else if !after_arrow.is_empty() {
            results.push(parse_type_inner(after_arrow, line_no, depth + 1)?);
        }
        return Ok(Type::Function { inputs, results });
    }

    if let Some(inner) = s.strip_prefix("tuple<").and_then(|x| x.strip_suffix('>')) {
        let mut elems = Vec::new();
        for item in split_top_level(inner, ',') {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                elems.push(parse_type_inner(trimmed, line_no, depth + 1)?);
            }
        }
        return Ok(Type::Tuple(elems));
    }

    if s.starts_with("tensor<") && !s.ends_with('>') {
        return Err(ParseError::Syntax {
            line: line_no,
            message: format!("Unclosed `tensor<` in type `{s}`"),
        });
    }

    if let Some(inner) = s.strip_prefix("tensor<").and_then(|x| x.strip_suffix('>')) {
        // Check if element type is `!quant.uniform<...>`
        if let Some(q_idx) = inner.find("!quant.uniform<") {
            let dims_prefix = &inner[..q_idx];
            let quant_part = &inner[q_idx..];
            let shape = parse_type_dims(dims_prefix.trim_end_matches('x').split('x'), line_no, s)?;
            let dtype = parse_dtype(quant_part);
            return Ok(Type::Tensor(TensorType {
                shape,
                dtype,
                encoding: None,
            }));
        }

        // Split optional encoding after comma
        let parts = split_top_level(inner, ',');
        let shape_dtype = parts[0].trim();
        let encoding = parts.get(1).map(|e| e.trim().to_string());

        let tokens: Vec<&str> = shape_dtype.split('x').collect();
        let dtype_str = tokens.last().copied().unwrap_or("");
        let dtype = try_parse_dtype(dtype_str).ok_or_else(|| ParseError::Syntax {
            line: line_no,
            message: format!("Unknown tensor element type `{dtype_str}` in `{s}`"),
        })?;
        let shape = parse_type_dims(
            tokens[..tokens.len().saturating_sub(1)].iter().copied(),
            line_no,
            s,
        )?;
        return Ok(Type::Tensor(TensorType {
            shape,
            dtype,
            encoding,
        }));
    }

    if let Some(dt) = try_parse_dtype(s) {
        Ok(Type::Scalar(dt))
    } else {
        Ok(Type::Opaque(s.to_string()))
    }
}

pub(crate) fn parse_dtype(s: &str) -> DType {
    try_parse_dtype(s).unwrap_or(DType::F32)
}

pub(crate) fn try_parse_dtype(s: &str) -> Option<DType> {
    let s = s.trim();
    if let Some(q_inner) = s
        .strip_prefix("!quant.uniform<")
        .and_then(|x| x.strip_suffix('>'))
        && let Some((types_part, scale_part)) = q_inner.split_once(',')
    {
        let (st_str, ex_str) = types_part.split_once(':').unwrap_or(("i8", "f32"));
        let (sc_str, zp_str) = scale_part.trim().split_once(':').unwrap_or(("1.0", "0"));
        return Some(DType::QuantUniform {
            storage_type: Box::new(parse_dtype(st_str.trim())),
            expressed_type: Box::new(parse_dtype(ex_str.trim())),
            scale: sc_str.trim().to_string(),
            zero_point: zp_str.trim().parse::<i64>().unwrap_or(0),
        });
    }
    match s {
        "i1" => Some(DType::I1),
        "i4" => Some(DType::I4),
        "i8" => Some(DType::I8),
        "i16" => Some(DType::I16),
        "i32" => Some(DType::I32),
        "i64" => Some(DType::I64),
        "ui8" => Some(DType::U8),
        "ui16" => Some(DType::U16),
        "ui32" => Some(DType::U32),
        "ui64" => Some(DType::U64),
        "f8E4M3FN" => Some(DType::F8E4M3FN),
        "f8E5M2" => Some(DType::F8E5M2),
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "f32" => Some(DType::F32),
        "f64" => Some(DType::F64),
        "index" => Some(DType::Index),
        _ => None,
    }
}

/// Parse an MLIR text string into a CastForge `Module`.
pub fn parse_mlir(input: &str) -> Result<Module, ParseError> {
    let mut parser = MlirParser::new();
    parser.parse_module(input)
}

/// A-to-B Translator (`Text(MLIR) -> Ir(Module)`).
#[derive(Default)]
pub struct MlirParseTranslator;

impl crate::ir::Translator for MlirParseTranslator {
    fn name(&self) -> &str {
        "parse-mlir"
    }

    fn input_kind(&self) -> &'static str {
        "text"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> anyhow::Result<crate::ir::Payload> {
        let src = input.into_text()?;
        let module = parse_mlir(&src)?;
        Ok(crate::ir::Payload::from_ir(module))
    }
}
