//! Recursive-descent MLIR and StableHLO parser implementation (`parser::mlir`).

use super::lexer::{Span, Token, TokenKind, tokenize};
use crate::{
    Attribute, BlockId, DEFAULT_MAX_TENSOR_STORE_BYTES, DType, Dim, Location,
    MAX_INLINE_DENSE_ELEMENTS, Module, OpName, ParsedDenseF32, RegionId, TensorEntry, TensorStore,
    TensorType, Type, ValueId, parse_splat_f32_literal,
};
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;
use thiserror::Error;

/// Maximum nested region depth allowed during parsing to prevent stack overflow on crafted inputs.
pub const MAX_REGION_NESTING_DEPTH: usize = 64;

const MAX_TYPE_ATTR_DEPTH: usize = 64;

#[derive(Debug, Error)]
pub enum ParseError {
    #[error("Line {line}:{col}: {message}")]
    Syntax {
        line: usize,
        col: usize,
        span: Span,
        message: String,
    },

    #[error("Line {line}:{col}: Undefined SSA value `%{name}`")]
    UndefinedValue {
        line: usize,
        col: usize,
        span: Span,
        name: String,
    },

    #[error("Line {line}:{col}: {message}")]
    MemoryBudgetExceeded {
        line: usize,
        col: usize,
        span: Span,
        message: String,
    },
}

impl ParseError {
    /// Returns the full byte-range and line/column [`Span`] of this parse error.
    pub fn span(&self) -> Span {
        match self {
            ParseError::Syntax { span, .. }
            | ParseError::UndefinedValue { span, .. }
            | ParseError::MemoryBudgetExceeded { span, .. } => *span,
        }
    }

    /// Returns the human-readable diagnostic message without a line/column prefix.
    pub fn message(&self) -> String {
        match self {
            ParseError::Syntax { message, .. }
            | ParseError::MemoryBudgetExceeded { message, .. } => message.clone(),
            ParseError::UndefinedValue { name, .. } => format!("Undefined SSA value `%{name}`"),
        }
    }
}

/// Undo-log-backed SSA scope table that avoids cloning `value_map` on nested region entry.
#[derive(Default)]
struct SsaScope {
    value_map: HashMap<String, ValueId>,
    undo_log: Vec<(String, Option<ValueId>)>,
    tracking_depth: usize,
}

impl SsaScope {
    fn clear(&mut self) {
        self.value_map.clear();
        self.undo_log.clear();
        self.tracking_depth = 0;
    }

    fn get(&self, name: &str) -> Option<ValueId> {
        self.value_map.get(name).copied()
    }

    fn define(&mut self, name: String, val_id: ValueId) {
        if self.tracking_depth > 0 {
            let prev = self.value_map.insert(name.clone(), val_id);
            self.undo_log.push((name, prev));
        } else {
            self.value_map.insert(name, val_id);
        }
    }

    fn enter_region(&mut self) -> usize {
        self.tracking_depth += 1;
        self.undo_log.len()
    }

    fn exit_region(&mut self, mark: usize) {
        self.tracking_depth = self.tracking_depth.saturating_sub(1);
        while self.undo_log.len() > mark {
            if let Some((key, prev)) = self.undo_log.pop() {
                match prev {
                    Some(val) => {
                        self.value_map.insert(key, val);
                    }
                    None => {
                        self.value_map.remove(&key);
                    }
                }
            }
        }
    }

    fn take_isolated(&mut self) -> Self {
        std::mem::take(self)
    }

    fn restore_isolated(&mut self, saved: Self) {
        *self = saved;
    }
}

enum RegionScopeGuard {
    Isolated(SsaScope),
    Tracked(usize),
}

/// Recursive-descent MLIR and StableHLO parser.
pub struct MlirParser {
    ssa_scope: SsaScope,
    loc_aliases: HashMap<String, Location>,
    attr_aliases: HashMap<String, Attribute>,
    max_tensor_store_bytes: usize,
}

impl Default for MlirParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MlirParser {
    pub fn new() -> Self {
        Self::with_max_tensor_store_bytes(DEFAULT_MAX_TENSOR_STORE_BYTES)
    }

    /// Creates a parser whose resulting [`Module::tensor_store`] enforces a custom aggregate
    /// materialized byte budget.
    pub fn with_max_tensor_store_bytes(max_tensor_store_bytes: usize) -> Self {
        Self {
            ssa_scope: SsaScope::default(),
            loc_aliases: HashMap::new(),
            attr_aliases: HashMap::new(),
            max_tensor_store_bytes,
        }
    }

    /// Parses a full MLIR textual module into a CastForge [`Module`].
    pub fn parse_module(&mut self, input: &str) -> Result<Module, ParseError> {
        self.ssa_scope.clear();
        self.loc_aliases.clear();
        self.attr_aliases.clear();

        let tokens = tokenize(input)?;
        let mut cursor = ParserCursor {
            src: input,
            tokens,
            pos: 0,
            line_offset: 0,
            ssa_scope: &mut self.ssa_scope,
            loc_aliases: &mut self.loc_aliases,
            attr_aliases: &mut self.attr_aliases,
        };

        let mut module = Module::new(None);
        module.tensor_store = TensorStore::with_max_bytes(self.max_tensor_store_bytes);
        let root_blk = module.body_block();
        cursor.parse_top_level(&mut module, root_blk)?;
        Ok(module)
    }
}

/// Parses an MLIR type string (e.g. `tensor<2x4xf32>`, `(tensor<4xf32>) -> tensor<4xf32>`).
pub fn parse_type(s: &str, line_no: usize) -> Result<Type, ParseError> {
    let tokens = tokenize(s).map_err(|e| match e {
        ParseError::Syntax {
            col,
            mut span,
            message,
            ..
        } => {
            let line = line_no.max(1);
            span.line = line;
            ParseError::Syntax {
                line,
                col,
                span,
                message,
            }
        }
        other => other,
    })?;
    let mut ssa_scope = SsaScope::default();
    let mut locs = HashMap::new();
    let mut attrs = HashMap::new();
    let mut cursor = ParserCursor {
        src: s,
        tokens,
        pos: 0,
        line_offset: line_no.saturating_sub(1),
        ssa_scope: &mut ssa_scope,
        loc_aliases: &mut locs,
        attr_aliases: &mut attrs,
    };
    let ty = cursor.parse_type_inner(0)?;
    if !cursor.at_eof() {
        let sp = cursor.span();
        return Err(cursor.syntax_err(
            sp,
            format!(
                "Unexpected trailing token `{}` in type `{s}`",
                cursor.cur().slice(cursor.src)
            ),
        ));
    }
    Ok(ty)
}

#[cfg(test)]
pub(crate) fn parse_attribute_value(val_str: &str) -> Attribute {
    let Ok(tokens) = tokenize(val_str) else {
        return Attribute::Opaque(val_str.to_string());
    };
    let mut ssa_scope = SsaScope::default();
    let mut locs = HashMap::new();
    let mut attrs = HashMap::new();
    let mut cursor = ParserCursor {
        src: val_str,
        tokens,
        pos: 0,
        line_offset: 0,
        ssa_scope: &mut ssa_scope,
        loc_aliases: &mut locs,
        attr_aliases: &mut attrs,
    };
    cursor
        .parse_attribute_value_inner(0)
        .unwrap_or_else(|_| Attribute::Opaque(val_str.to_string()))
}

struct ParserCursor<'a, 's> {
    src: &'a str,
    tokens: Vec<Token<'a>>,
    pos: usize,
    line_offset: usize,
    ssa_scope: &'s mut SsaScope,
    loc_aliases: &'s mut HashMap<String, Location>,
    attr_aliases: &'s mut HashMap<String, Attribute>,
}

impl<'a, 's> ParserCursor<'a, 's> {
    fn cur(&self) -> &Token<'a> {
        &self.tokens[self.pos.min(self.tokens.len().saturating_sub(1))]
    }

    fn peek(&self, offset: usize) -> Option<&Token<'a>> {
        self.tokens.get(self.pos + offset)
    }

    fn at_eof(&self) -> bool {
        matches!(self.cur().kind, TokenKind::Eof)
    }

    fn span(&self) -> Span {
        self.cur().span
    }

    fn syntax_err(&self, sp: Span, message: impl Into<String>) -> ParseError {
        let line = sp.line + self.line_offset;
        ParseError::Syntax {
            line,
            col: sp.col,
            span: Span { line, ..sp },
            message: message.into(),
        }
    }

    fn undefined_err(&self, sp: Span, name: impl Into<String>) -> ParseError {
        let line = sp.line + self.line_offset;
        ParseError::UndefinedValue {
            line,
            col: sp.col,
            span: Span { line, ..sp },
            name: name.into(),
        }
    }

    fn expect_dense_payload(&mut self) -> Result<&'a str, ParseError> {
        let sp = self.span();
        if let TokenKind::DensePayload(inner) = self.cur().kind {
            self.bump();
            Ok(inner)
        } else {
            Err(self.syntax_err(
                sp,
                format!("Expected `<`, found `{}`", self.cur().slice(self.src)),
            ))
        }
    }

    fn budget_err(&self, sp: Span, message: impl Into<String>) -> ParseError {
        let line = sp.line + self.line_offset;
        ParseError::MemoryBudgetExceeded {
            line,
            col: sp.col,
            span: Span { line, ..sp },
            message: message.into(),
        }
    }

    fn bump(&mut self) -> &Token<'a> {
        let idx = self.pos.min(self.tokens.len().saturating_sub(1));
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        &self.tokens[idx]
    }

    fn matches(&self, kind: &TokenKind<'_>) -> bool {
        &self.cur().kind == kind
    }

    fn eat(&mut self, kind: &TokenKind<'_>) -> bool {
        if self.matches(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind<'_>, what: &str) -> Result<Span, ParseError> {
        let sp = self.span();
        if self.matches(kind) {
            self.bump();
            Ok(sp)
        } else {
            Err(self.syntax_err(
                sp,
                format!("Expected {what}, found `{}`", self.cur().slice(self.src)),
            ))
        }
    }

    fn lookup_ssa(&self, name: &str, sp: Span) -> Result<ValueId, ParseError> {
        self.ssa_scope
            .get(name)
            .ok_or_else(|| self.undefined_err(sp, name))
    }

    fn slice_balanced(
        &mut self,
        open: &TokenKind<'_>,
        close: &TokenKind<'_>,
        what: &str,
    ) -> Result<&'a str, ParseError> {
        let open_sp = self.expect(open, what)?;
        let content_start = open_sp.end;
        let mut depth = 1usize;
        while !self.at_eof() {
            let sp = self.span();
            if self.matches(open) {
                depth += 1;
                self.bump();
            } else if self.matches(close) {
                depth -= 1;
                self.bump();
                if depth == 0 {
                    return Ok(self.src[content_start..sp.start].trim());
                }
            } else {
                self.bump();
            }
        }
        Err(self.syntax_err(open_sp, format!("Unclosed `{what}` delimiter")))
    }

    fn parse_top_level(
        &mut self,
        module: &mut Module,
        root_blk: BlockId,
    ) -> Result<(), ParseError> {
        let mut parsed_named_module = false;
        while !self.at_eof() {
            if matches!(self.cur().kind, TokenKind::HashId(_)) {
                self.parse_alias_definition()?;
                continue;
            }
            if matches!(self.cur().kind, TokenKind::BareId("module")) {
                if parsed_named_module {
                    let sp = self.span();
                    return Err(self.syntax_err(sp, "Unexpected duplicate top-level `module`"));
                }
                parsed_named_module = true;
                self.bump();
                if let TokenKind::AtId(name) = &self.cur().kind {
                    module.name = Some(name.clone());
                    self.bump();
                }
                if self.eat(&TokenKind::BareId("attributes")) {
                    let _attrs = self.parse_attr_dict_inner(0)?;
                }
                let _loc_pre = self.try_parse_trailing_loc()?;
                let open_sp = self.expect(&TokenKind::LBrace, "`{` opening module body")?;
                let mut root_region_done = false;
                while !self.at_eof() && !self.matches(&TokenKind::RBrace) {
                    if matches!(self.cur().kind, TokenKind::HashId(_)) {
                        self.parse_alias_definition()?;
                    } else if matches!(self.cur().kind, TokenKind::CaretId(_)) {
                        let first_blk = root_blk;
                        self.parse_block_header_into_region(
                            module,
                            module.root_region,
                            first_blk,
                            &mut root_region_done,
                        )?;
                    } else if matches!(self.cur().kind, TokenKind::BareId("func.func")) {
                        self.parse_func_op(module, root_blk, 0)?;
                    } else {
                        self.parse_operation(module, root_blk, 0)?;
                    }
                    let _ = &root_region_done;
                }
                if !self.eat(&TokenKind::RBrace) {
                    return Err(self.syntax_err(open_sp, "Unclosed module brace `{`"));
                }
                let _loc_post = self.try_parse_trailing_loc()?;
                continue;
            }
            if self.matches(&TokenKind::RBrace) {
                let sp = self.span();
                return Err(self.syntax_err(sp, "Unmatched closing brace `}`"));
            }
            if matches!(self.cur().kind, TokenKind::BareId("func.func")) {
                self.parse_func_op(module, root_blk, 0)?;
            } else {
                self.parse_operation(module, root_blk, 0)?;
            }
        }
        Ok(())
    }

    fn parse_alias_definition(&mut self) -> Result<(), ParseError> {
        let sp = self.span();
        let TokenKind::HashId(alias_raw) = self.cur().kind else {
            return Err(self.syntax_err(sp, "Expected `#alias`"));
        };
        let alias = alias_raw.to_string();
        self.bump();
        self.expect(&TokenKind::Equal, "`=` after alias")?;

        if matches!(self.cur().kind, TokenKind::BareId("loc"))
            && self.peek(1).is_some_and(|t| t.kind == TokenKind::LParen)
        {
            let loc = self.parse_loc_call()?;
            self.loc_aliases.insert(alias, loc);
            return Ok(());
        }

        let attr = self.parse_attribute_value_inner(0)?;
        self.attr_aliases.insert(alias, attr);
        Ok(())
    }

    fn try_parse_trailing_loc(&mut self) -> Result<Option<Location>, ParseError> {
        if matches!(self.cur().kind, TokenKind::BareId("loc"))
            && self.peek(1).is_some_and(|t| t.kind == TokenKind::LParen)
        {
            Ok(Some(self.parse_loc_call()?))
        } else {
            Ok(None)
        }
    }

    fn parse_loc_call(&mut self) -> Result<Location, ParseError> {
        self.expect(&TokenKind::BareId("loc"), "`loc`")?;
        let inner = self.slice_balanced(&TokenKind::LParen, &TokenKind::RParen, "(")?;
        Ok(resolve_loc_inner(inner, self.loc_aliases))
    }

    fn parse_block_header_into_region(
        &mut self,
        module: &mut Module,
        region_id: RegionId,
        current_blk: BlockId,
        switched: &mut bool,
    ) -> Result<BlockId, ParseError> {
        let sp = self.span();
        let TokenKind::CaretId(label_raw) = self.cur().kind else {
            return Err(self.syntax_err(sp, "Expected block label `^bb...`"));
        };
        let label = label_raw.to_string();
        self.bump();

        let mut parsed_args: Vec<(String, Span, Type)> = Vec::new();
        if self.eat(&TokenKind::LParen) {
            while !self.matches(&TokenKind::RParen) {
                if self.at_eof() {
                    return Err(
                        self.syntax_err(sp, format!("Unclosed `(` in block header `^{label}:`"))
                    );
                }
                let arg_sp = self.span();
                let ssa = match self.cur().kind {
                    TokenKind::PercentId(name) => {
                        self.bump();
                        name.to_string()
                    }
                    _ => {
                        return Err(self.syntax_err(
                            arg_sp,
                            format!("Expected `%arg` in block header `^{label}`"),
                        ));
                    }
                };
                self.expect(&TokenKind::Colon, "`:` after block argument name")?;
                let ty = self.parse_type_inner(0)?;
                if self.matches(&TokenKind::LBrace) {
                    let _ = self.parse_attr_dict_inner(0)?;
                }
                parsed_args.push((ssa, arg_sp, ty));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)` closing block arguments")?;
        }
        self.expect(&TokenKind::Colon, "`:` after block header")?;

        let cur_blk_ref = &module.blocks[current_blk];
        let need_new_block = *switched
            || cur_blk_ref.label.is_some()
            || !cur_blk_ref.ops.is_empty()
            || (!parsed_args.is_empty() && !cur_blk_ref.arguments.is_empty());
        let target_blk = if need_new_block {
            let new_blk = module.create_block(Some(label));
            module.regions[region_id].blocks.push(new_blk);
            new_blk
        } else {
            module.blocks[current_blk].label = Some(label);
            current_blk
        };
        *switched = true;

        for (ssa, _arg_sp, ty) in parsed_args {
            let val_id = module.add_block_argument(target_blk, Some(ssa.clone()), ty);
            self.ssa_scope.define(ssa, val_id);
        }
        Ok(target_blk)
    }

    fn parse_region(
        &mut self,
        module: &mut Module,
        initial_blk: Option<BlockId>,
        clear_scope: bool,
        depth: usize,
    ) -> Result<RegionId, ParseError> {
        if depth >= MAX_REGION_NESTING_DEPTH {
            let sp = self.span();
            return Err(self.syntax_err(
                sp,
                format!("Region nesting depth exceeds limit ({MAX_REGION_NESTING_DEPTH})"),
            ));
        }
        let open_sp = self.expect(&TokenKind::LBrace, "`{` opening region")?;
        let saved_scope = if clear_scope {
            RegionScopeGuard::Isolated(self.ssa_scope.take_isolated())
        } else {
            RegionScopeGuard::Tracked(self.ssa_scope.enter_region())
        };

        let (region_id, mut cur_blk) = if let Some(blk) = initial_blk {
            let reg = module.create_region(vec![blk]);
            (reg, blk)
        } else {
            let blk = module.create_block(None);
            let reg = module.create_region(vec![blk]);
            (reg, blk)
        };

        let res = (|| -> Result<(), ParseError> {
            let mut switched_block = false;
            while !self.at_eof() && !self.matches(&TokenKind::RBrace) {
                if matches!(self.cur().kind, TokenKind::HashId(_)) {
                    self.parse_alias_definition()?;
                } else if matches!(self.cur().kind, TokenKind::CaretId(_)) {
                    cur_blk = self.parse_block_header_into_region(
                        module,
                        region_id,
                        cur_blk,
                        &mut switched_block,
                    )?;
                } else if matches!(self.cur().kind, TokenKind::BareId("func.func")) {
                    self.parse_func_op(module, cur_blk, depth)?;
                } else {
                    self.parse_operation(module, cur_blk, depth)?;
                }
            }
            if !self.eat(&TokenKind::RBrace) {
                return Err(self.syntax_err(open_sp, "Unclosed region brace `{`"));
            }
            Ok(())
        })();

        match saved_scope {
            RegionScopeGuard::Isolated(saved) => self.ssa_scope.restore_isolated(saved),
            RegionScopeGuard::Tracked(mark) => self.ssa_scope.exit_region(mark),
        }
        res?;
        Ok(region_id)
    }

    fn parse_func_op(
        &mut self,
        module: &mut Module,
        parent_block: BlockId,
        depth: usize,
    ) -> Result<(), ParseError> {
        self.expect(&TokenKind::BareId("func.func"), "`func.func`")?;
        let visibility = match &self.cur().kind {
            TokenKind::BareId(vis @ ("private" | "public" | "nested")) => {
                let v = (*vis).to_string();
                self.bump();
                Some(v)
            }
            _ => None,
        };

        let name_sp = self.span();
        let sym_name = match &self.cur().kind {
            TokenKind::AtId(s) => {
                let name = s.clone();
                self.bump();
                name
            }
            _ => return Err(self.syntax_err(name_sp, "Expected `@func_name` in `func.func`")),
        };

        let paren_sp = self.expect(&TokenKind::LParen, "`(` after function name")?;
        let mut arg_specs: Vec<(Option<String>, Type)> = Vec::new();
        while !self.matches(&TokenKind::RParen) {
            if self.at_eof() {
                return Err(self.syntax_err(paren_sp, "Unclosed argument list in `func.func`"));
            }
            let (ssa_opt, ty) = if let TokenKind::PercentId(name) = self.cur().kind {
                let ssa = name.to_string();
                self.bump();
                self.expect(&TokenKind::Colon, "`:` after function argument name")?;
                (Some(ssa), self.parse_type_inner(0)?)
            } else {
                (None, self.parse_type_inner(0)?)
            };
            if self.matches(&TokenKind::LBrace) {
                let _ = self.parse_attr_dict_inner(0)?;
            }
            arg_specs.push((ssa_opt, ty));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)` closing function argument list")?;

        let mut extra_fn_attrs = IndexMap::new();
        if self.eat(&TokenKind::BareId("attributes")) {
            extra_fn_attrs = self.parse_attr_dict_inner(0)?;
        }

        let mut result_types = Vec::new();
        if self.eat(&TokenKind::Arrow) {
            if self.eat(&TokenKind::LParen) {
                while !self.matches(&TokenKind::RParen) {
                    if self.at_eof() {
                        let sp = self.span();
                        return Err(self.syntax_err(sp, "Unclosed `(` in function result types"));
                    }
                    let ty = self.parse_type_inner(0)?;
                    if self.matches(&TokenKind::LBrace) {
                        let _ = self.parse_attr_dict_inner(0)?;
                    }
                    result_types.push(ty);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)` closing function result types")?;
            } else {
                result_types.push(self.parse_type_inner(0)?);
            }
        }

        if self.eat(&TokenKind::BareId("attributes")) {
            for (k, v) in self.parse_attr_dict_inner(0)? {
                extra_fn_attrs.insert(k, v);
            }
        }

        let mut fn_loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);
        let input_types: Vec<Type> = arg_specs.iter().map(|(_, ty)| ty.clone()).collect();

        let regions = if self.matches(&TokenKind::LBrace) {
            let outer_scope = self.ssa_scope.take_isolated();
            let fn_block = module.create_block(None);
            for (ssa_opt, ty) in arg_specs {
                let val_id = module.add_block_argument(fn_block, ssa_opt.clone(), ty);
                if let Some(ssa) = ssa_opt {
                    self.ssa_scope.define(ssa, val_id);
                }
            }
            let reg_res = self.parse_region(module, Some(fn_block), false, depth + 1);
            self.ssa_scope.restore_isolated(outer_scope);
            let fn_reg = reg_res?;
            if let Some(post_loc) = self.try_parse_trailing_loc()? {
                fn_loc = post_loc;
            }
            vec![fn_reg]
        } else {
            Vec::new()
        };

        let mut attrs = IndexMap::new();
        attrs.insert("sym_name".to_string(), Attribute::String(sym_name));
        if let Some(vis) = visibility {
            attrs.insert("sym_visibility".to_string(), Attribute::String(vis));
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

        module.add_operation(
            parent_block,
            OpName::new("func", "func"),
            SmallVec::new(),
            Vec::new(),
            attrs,
            regions,
            true,
            fn_loc,
        );
        Ok(())
    }

    fn parse_operation(
        &mut self,
        module: &mut Module,
        block: BlockId,
        depth: usize,
    ) -> Result<(), ParseError> {
        let mut lhs_names = Vec::new();
        if matches!(self.cur().kind, TokenKind::PercentId(_)) {
            let mut look = 1usize;
            while self.peek(look).is_some_and(|t| t.kind == TokenKind::Comma)
                && self
                    .peek(look + 1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::PercentId(_)))
            {
                look += 2;
            }
            if self.peek(look).is_some_and(|t| t.kind == TokenKind::Equal) {
                loop {
                    let sp = self.span();
                    let TokenKind::PercentId(ssa) = self.cur().kind else {
                        return Err(self.syntax_err(sp, "Expected `%res` on LHS of `=`"));
                    };
                    lhs_names.push(ssa.to_string());
                    self.bump();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::Equal, "`=` after result SSA list")?;
            }
        }

        if matches!(self.cur().kind, TokenKind::StringLit(_)) {
            return self.parse_generic_op(module, block, lhs_names, depth);
        }

        let op_sp = self.span();
        let op_str = match self.cur().kind {
            TokenKind::BareId(s) => {
                self.bump();
                s
            }
            _ => {
                return Err(self.syntax_err(
                    op_sp,
                    format!(
                        "Expected operation name, found `{}`",
                        self.cur().slice(self.src)
                    ),
                ));
            }
        };

        if matches!(op_str, "return" | "func.return" | "stablehlo.return") {
            let op_name = if op_str == "stablehlo.return" {
                OpName::new("stablehlo", "return")
            } else {
                OpName::new("func", "return")
            };
            return self.parse_return_op(module, block, op_name);
        }

        let op_name = OpName::parse(op_str);
        if op_name.dialect == "func" && op_name.name == "call" {
            return self.parse_func_call_op(module, block, lhs_names);
        }
        if op_name.dialect == "stablehlo" && op_name.name == "constant" {
            return self.parse_constant_op(module, block, lhs_names);
        }
        if op_name.dialect == "stablehlo"
            && op_name.name == "reduce"
            && self.matches(&TokenKind::LParen)
        {
            return self.parse_reduce_short_op(module, block, lhs_names, depth);
        }

        self.parse_custom_op(module, block, lhs_names, op_name, depth)
    }

    fn parse_return_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        op_name: OpName,
    ) -> Result<(), ParseError> {
        let mut operands = SmallVec::new();
        while let TokenKind::PercentId(name) = self.cur().kind {
            let sp = self.span();
            self.bump();
            operands.push(self.lookup_ssa(name, sp)?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if self.eat(&TokenKind::Colon) {
            loop {
                let _ty = self.parse_type_inner(0)?;
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }
        let loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);
        module.add_operation(
            block,
            op_name,
            operands,
            Vec::new(),
            IndexMap::new(),
            Vec::new(),
            true,
            loc,
        );
        Ok(())
    }

    fn parse_operand_list(&mut self, what: &str) -> Result<SmallVec<[ValueId; 4]>, ParseError> {
        let paren_sp = self.expect(&TokenKind::LParen, &format!("`(` opening {what}"))?;
        let mut operands = SmallVec::new();
        while !self.matches(&TokenKind::RParen) {
            if self.at_eof() {
                return Err(self.syntax_err(paren_sp, format!("Unclosed `(` in {what}")));
            }
            let sp = self.span();
            match self.cur().kind {
                TokenKind::PercentId(name) => {
                    self.bump();
                    operands.push(self.lookup_ssa(name, sp)?);
                }
                _ => {
                    return Err(self.syntax_err(
                        sp,
                        format!(
                            "Expected `%ssa` operand in {what}, found `{}`",
                            self.cur().slice(self.src)
                        ),
                    ));
                }
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, &format!("`)` closing {what}"))?;
        Ok(operands)
    }

    fn bind_results(&mut self, module: &Module, op_id: crate::OpId, lhs_names: Vec<String>) {
        for (i, name) in lhs_names.into_iter().enumerate() {
            if let Some(&val_id) = module.ops[op_id].results.get(i) {
                self.ssa_scope.define(name, val_id);
            }
        }
    }

    fn parse_func_call_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
    ) -> Result<(), ParseError> {
        let sp = self.span();
        let callee = match &self.cur().kind {
            TokenKind::AtId(s) => {
                let c = s.clone();
                self.bump();
                c
            }
            _ => return Err(self.syntax_err(sp, "Expected `@callee` in `func.call`")),
        };
        let operands = self.parse_operand_list("`func.call`")?;
        let mut attrs = if self.matches(&TokenKind::LBrace) {
            self.parse_attr_dict_inner(0)?
        } else {
            IndexMap::new()
        };
        self.expect(&TokenKind::Colon, "`:` type signature in `func.call`")?;
        let parsed_ty = self.parse_type_inner(0)?;
        let loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);

        let result_types = match parsed_ty {
            Type::Function { results, .. } => results,
            other => vec![other],
        };
        let named_results: Vec<(Option<String>, Type)> = result_types
            .into_iter()
            .enumerate()
            .map(|(i, t)| (lhs_names.get(i).cloned(), t))
            .collect();
        attrs.insert("callee".to_string(), Attribute::SymbolRef(callee));
        let op_id = module.add_operation(
            block,
            OpName::new("func", "call"),
            operands,
            named_results,
            attrs,
            Vec::new(),
            true,
            loc,
        );
        self.bind_results(module, op_id, lhs_names);
        Ok(())
    }

    fn parse_constant_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
    ) -> Result<(), ParseError> {
        let lit_sp = self.span();
        enum ConstLit<'a> {
            Dense(&'a str),
            Resource(String),
            Attr(Attribute),
        }
        let parsed_lit = if self.eat(&TokenKind::BareId("dense")) {
            let inner = self.expect_dense_payload()?;
            ConstLit::Dense(inner)
        } else if self.eat(&TokenKind::BareId("dense_resource")) {
            let inner = self.expect_dense_payload()?;
            ConstLit::Resource(inner.trim().to_string())
        } else {
            ConstLit::Attr(self.parse_attribute_value_inner(0)?)
        };

        self.expect(&TokenKind::Colon, "`: <type>` in `stablehlo.constant`")?;
        let ty = self.parse_type_inner(0)?;
        let loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);
        let tensor_ty = ty
            .as_tensor()
            .cloned()
            .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32));

        let val_attr = match parsed_lit {
            ConstLit::Dense(inner) => {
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
                if num_elems <= MAX_INLINE_DENSE_ELEMENTS {
                    let remaining_bytes = module.tensor_store.remaining_bytes();
                    let max_budget_elems = remaining_bytes / std::mem::size_of::<f32>();
                    match parse_dense_f32_within_budget(inner, max_budget_elems) {
                        Ok(Some(ParsedDenseF32::Splat(val))) => {
                            module
                                .tensor_store
                                .try_insert(TensorEntry::from_splat_f32(
                                    res_key,
                                    tensor_ty.clone(),
                                    val,
                                ))
                                .map_err(|e| self.budget_err(lit_sp, e.to_string()))?;
                        }
                        Ok(Some(ParsedDenseF32::Dense(f32_vals))) => {
                            module
                                .tensor_store
                                .try_insert(TensorEntry::from_f32(
                                    res_key,
                                    tensor_ty.clone(),
                                    f32_vals,
                                ))
                                .map_err(|e| self.budget_err(lit_sp, e.to_string()))?;
                        }
                        Ok(None) => {}
                        Err(attempted_elems) => {
                            let requested_bytes =
                                attempted_elems.saturating_mul(std::mem::size_of::<f32>());
                            return Err(self.budget_err(
                                lit_sp,
                                format!(
                                    "TensorStore memory budget exceeded while parsing `{res_key}`: \
                                     requested at least {requested_bytes} bytes with {} bytes \
                                     used (limit: {} bytes)",
                                    module.tensor_store.materialized_bytes(),
                                    module.tensor_store.max_bytes()
                                ),
                            ));
                        }
                    }
                }
                Attribute::DenseElements {
                    ty: tensor_ty,
                    raw_literal: std::sync::Arc::from(inner),
                }
            }
            ConstLit::Resource(key) => Attribute::TensorRef { key, ty: tensor_ty },
            ConstLit::Attr(attr) => attr,
        };

        let mut attrs = IndexMap::new();
        attrs.insert("value".to_string(), val_attr);
        let res_name = lhs_names.into_iter().next();
        let op_id = module.add_operation(
            block,
            OpName::new("stablehlo", "constant"),
            SmallVec::new(),
            vec![(res_name.clone(), ty)],
            attrs,
            Vec::new(),
            true,
            loc,
        );
        if let Some(name) = res_name {
            self.ssa_scope.define(name, module.ops[op_id].results[0]);
        }
        Ok(())
    }

    fn parse_reduce_short_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        depth: usize,
    ) -> Result<(), ParseError> {
        let open_sp = self.expect(&TokenKind::LParen, "`(` in `stablehlo.reduce`")?;
        let in_sp = self.span();
        let in_name = match self.cur().kind {
            TokenKind::PercentId(s) => {
                self.bump();
                s
            }
            _ => return Err(self.syntax_err(in_sp, "Expected `%input` in `stablehlo.reduce`")),
        };
        let in_val = self.lookup_ssa(in_name, in_sp)?;
        self.expect(&TokenKind::BareId("init"), "`init` in `stablehlo.reduce`")?;
        self.expect(&TokenKind::Colon, "`:` after `init` in `stablehlo.reduce`")?;
        let init_sp = self.span();
        let init_name = match self.cur().kind {
            TokenKind::PercentId(s) => {
                self.bump();
                s
            }
            _ => return Err(self.syntax_err(init_sp, "Expected `%init` in `stablehlo.reduce`")),
        };
        let init_val = self.lookup_ssa(init_name, init_sp)?;
        if !self.eat(&TokenKind::RParen) {
            return Err(self.syntax_err(open_sp, "Unclosed `(` in `stablehlo.reduce`"));
        }

        let mut attrs = IndexMap::new();
        if self.eat(&TokenKind::BareId("applies")) {
            let red_sp = self.span();
            let reducer = match self.cur().kind {
                TokenKind::BareId(s) => {
                    self.bump();
                    s.to_string()
                }
                _ => {
                    return Err(self.syntax_err(red_sp, "Expected reducer op after `applies`"));
                }
            };
            attrs.insert("reducer".to_string(), Attribute::String(reducer));
            self.expect(
                &TokenKind::BareId("across"),
                "`across` in `stablehlo.reduce`",
            )?;
            self.expect(
                &TokenKind::BareId("dimensions"),
                "`dimensions` in `stablehlo.reduce`",
            )?;
            self.expect(&TokenKind::Equal, "`=` after `dimensions`")?;
            let dims = self.parse_int_list()?;
            attrs.insert("dimensions".to_string(), Attribute::DenseIntArray(dims));
        }

        if self.matches(&TokenKind::LBrace) {
            for (k, v) in self.parse_attr_dict_inner(0)? {
                attrs.insert(k, v);
            }
        }
        self.expect(
            &TokenKind::Colon,
            "`:` type signature in `stablehlo.reduce`",
        )?;
        let parsed_ty = self.parse_type_inner(0)?;
        let mut loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);

        let mut regions = Vec::new();
        while self.matches(&TokenKind::LBrace) {
            regions.push(self.parse_region(module, None, false, depth + 1)?);
        }
        if let Some(post_loc) = self.try_parse_trailing_loc()? {
            loc = post_loc;
        }

        let result_types = match parsed_ty {
            Type::Function { results, .. } => results,
            other => vec![other],
        };
        let named_results: Vec<(Option<String>, Type)> = result_types
            .into_iter()
            .enumerate()
            .map(|(i, t)| (lhs_names.get(i).cloned(), t))
            .collect();

        let mut operands = SmallVec::new();
        operands.push(in_val);
        operands.push(init_val);
        let op_id = module.add_operation(
            block,
            OpName::new("stablehlo", "reduce"),
            operands,
            named_results,
            attrs,
            regions,
            true,
            loc,
        );
        self.bind_results(module, op_id, lhs_names);
        Ok(())
    }

    fn parse_generic_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        depth: usize,
    ) -> Result<(), ParseError> {
        let name_sp = self.span();
        let raw_op_name = match &self.cur().kind {
            TokenKind::StringLit(s) => {
                let out = s.clone();
                self.bump();
                out
            }
            _ => return Err(self.syntax_err(name_sp, "Expected quoted generic operation name")),
        };
        let op_name = OpName::parse(&raw_op_name);
        let operands = self.parse_operand_list(&format!("generic `{op_name}`"))?;

        let mut regions = Vec::new();
        if self.matches(&TokenKind::LParen)
            && self.peek(1).is_some_and(|t| t.kind == TokenKind::LBrace)
        {
            self.bump();
            while !self.matches(&TokenKind::RParen) {
                if self.at_eof() {
                    let sp = self.span();
                    return Err(self.syntax_err(sp, "Unclosed region list `(...)` on generic op"));
                }
                regions.push(self.parse_region(module, None, false, depth + 1)?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)` closing inline generic op regions")?;
        }

        let attrs = if self.matches(&TokenKind::LBrace) {
            self.parse_attr_dict_inner(0)?
        } else {
            IndexMap::new()
        };

        self.expect(&TokenKind::Colon, "`:` type signature in generic op")?;
        let fn_ty = self.parse_type_inner(0)?;
        let mut loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);

        while self.matches(&TokenKind::LBrace) {
            regions.push(self.parse_region(module, None, false, depth + 1)?);
        }
        if let Some(post_loc) = self.try_parse_trailing_loc()? {
            loc = post_loc;
        }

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
            regions,
            false,
            loc,
        );
        self.bind_results(module, op_id, lhs_names);
        Ok(())
    }

    fn parse_custom_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_name: OpName,
        depth: usize,
    ) -> Result<(), ParseError> {
        let mut operands = SmallVec::new();
        let mut attrs = IndexMap::new();

        while !self.at_eof() && !self.matches(&TokenKind::Colon) {
            let sp = self.span();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                }
                TokenKind::LBrace => {
                    for (k, v) in self.parse_attr_dict_inner(0)? {
                        attrs.insert(k, v);
                    }
                }
                TokenKind::PercentId(ssa) => {
                    self.bump();
                    operands.push(self.lookup_ssa(ssa, sp)?);
                }
                TokenKind::BareId("dims") => {
                    self.bump();
                    self.expect(&TokenKind::Equal, "`=` after `dims`")?;
                    let nums = self.parse_int_list()?;
                    let key = if op_name.name == "transpose" {
                        "permutation"
                    } else {
                        "broadcast_dimensions"
                    };
                    attrs.insert(key.to_string(), Attribute::DenseIntArray(nums));
                }
                TokenKind::BareId(kw @ ("dimension" | "dim")) => {
                    let _ = kw;
                    self.bump();
                    self.expect(&TokenKind::Equal, "`=` after `dimension`/`dim`")?;
                    let val = self.parse_signed_i64()?;
                    // Only consume `: <scalar_dtype>` (e.g. `: i64`) when followed by `,`, `{`,
                    // or another `:` (preserving `: tensor<...>` as the operation's type!).
                    if self.matches(&TokenKind::Colon)
                        && let Some(next_tok) = self.peek(1)
                        && matches!(
                            next_tok.kind,
                            TokenKind::BareId(s) if try_parse_dtype(s).is_some()
                        )
                        && self.peek(2).is_some_and(|t2| {
                            matches!(
                                t2.kind,
                                TokenKind::Comma | TokenKind::LBrace | TokenKind::Colon
                            )
                        })
                    {
                        self.bump();
                        self.bump();
                    }
                    let key = if op_name.name == "concatenate" {
                        "dimension"
                    } else {
                        "iota_dimension"
                    };
                    attrs.insert(key.to_string(), Attribute::Int(val));
                }
                TokenKind::BareId("contracting_dims") => {
                    self.bump();
                    self.expect(&TokenKind::Equal, "`=` after `contracting_dims`")?;
                    let l_dims = self.parse_int_list()?;
                    self.expect(&TokenKind::BareId("x"), "`x` between contracting dims")?;
                    let r_dims = self.parse_int_list()?;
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
                TokenKind::BareId("batching_dims") => {
                    self.bump();
                    self.expect(&TokenKind::Equal, "`=` after `batching_dims`")?;
                    let l_dims = self.parse_int_list()?;
                    self.expect(&TokenKind::BareId("x"), "`x` between batching dims")?;
                    let r_dims = self.parse_int_list()?;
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
                TokenKind::BareId(dir @ ("EQ" | "NE" | "LT" | "LE" | "GT" | "GE"))
                    if op_name.name == "compare" =>
                {
                    attrs.insert(
                        "comparison_direction".to_string(),
                        Attribute::String(dir.to_string()),
                    );
                    self.bump();
                }
                _ => {
                    return Err(self.syntax_err(
                        sp,
                        format!(
                            "Unexpected token `{}` before `:` in `{op_name}`",
                            self.cur().slice(self.src)
                        ),
                    ));
                }
            }
        }

        self.expect(
            &TokenKind::Colon,
            &format!("`:` type signature in operation `{op_name}`"),
        )?;
        let parsed_ty = self.parse_type_inner(0)?;
        let mut loc = self.try_parse_trailing_loc()?.unwrap_or(Location::Unknown);

        let mut regions = Vec::new();
        while self.matches(&TokenKind::LBrace) {
            regions.push(self.parse_region(module, None, false, depth + 1)?);
        }
        if let Some(post_loc) = self.try_parse_trailing_loc()? {
            loc = post_loc;
        }

        let is_terminator_op = matches!(op_name.name.as_str(), "return" | "yield");
        let named_results: Vec<(Option<String>, Type)> = if lhs_names.is_empty() && is_terminator_op
        {
            Vec::new()
        } else {
            let result_types = match parsed_ty {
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
            regions,
            true,
            loc,
        );
        self.bind_results(module, op_id, lhs_names);
        Ok(())
    }

    fn parse_signed_i64(&mut self) -> Result<i64, ParseError> {
        let sp = self.span();
        let neg = self.eat(&TokenKind::Minus);
        if !neg {
            let _ = self.eat(&TokenKind::Plus);
        }
        let num_sp = self.span();
        match self.cur().kind {
            TokenKind::Number(n) => {
                self.bump();
                let s = if neg { format!("-{n}") } else { n.to_string() };
                s.parse::<i64>()
                    .map_err(|_| self.syntax_err(num_sp, format!("Expected integer, found `{s}`")))
            }
            _ => Err(self.syntax_err(
                sp,
                format!("Expected integer, found `{}`", self.cur().slice(self.src)),
            )),
        }
    }

    fn parse_int_list(&mut self) -> Result<Vec<i64>, ParseError> {
        let open_sp = self.expect(&TokenKind::LBracket, "`[` starting integer list")?;
        let mut out = Vec::new();
        while !self.matches(&TokenKind::RBracket) {
            if self.at_eof() {
                return Err(self.syntax_err(open_sp, "Unclosed `[` in integer list"));
            }
            out.push(self.parse_signed_i64()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]` closing integer list")?;
        Ok(out)
    }

    fn parse_attr_dict_inner(
        &mut self,
        depth: usize,
    ) -> Result<IndexMap<String, Attribute>, ParseError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            let sp = self.span();
            return Err(self.syntax_err(
                sp,
                format!("Attribute nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"),
            ));
        }
        let open_sp = self.expect(&TokenKind::LBrace, "`{` starting attribute dictionary")?;
        let mut attrs = IndexMap::new();
        while !self.matches(&TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.syntax_err(open_sp, "Unclosed `{` in attribute dictionary"));
            }
            let k_sp = self.span();
            let key = match &self.cur().kind {
                TokenKind::BareId(k) => {
                    let s = (*k).to_string();
                    self.bump();
                    s
                }
                TokenKind::StringLit(k) => {
                    let s = k.clone();
                    self.bump();
                    s
                }
                _ => {
                    return Err(self.syntax_err(
                        k_sp,
                        format!(
                            "Expected attribute key in `{{...}}`, found `{}`",
                            self.cur().slice(self.src)
                        ),
                    ));
                }
            };
            let val = if self.eat(&TokenKind::Equal) {
                self.parse_attribute_value_inner(depth + 1)?
            } else {
                Attribute::Bool(true)
            };
            attrs.insert(key, val);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}` closing attribute dictionary")?;
        Ok(attrs)
    }

    fn parse_attribute_value_inner(&mut self, depth: usize) -> Result<Attribute, ParseError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            let sp = self.span();
            return Err(self.syntax_err(
                sp,
                format!("Attribute nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"),
            ));
        }
        let sp = self.span();
        match &self.cur().kind {
            TokenKind::BareId("true") => {
                self.bump();
                Ok(Attribute::Bool(true))
            }
            TokenKind::BareId("false") => {
                self.bump();
                Ok(Attribute::Bool(false))
            }
            TokenKind::StringLit(s) => {
                let v = s.clone();
                self.bump();
                Ok(Attribute::String(v))
            }
            TokenKind::AtId(s) => {
                let v = s.clone();
                self.bump();
                Ok(Attribute::SymbolRef(v))
            }
            TokenKind::HashId(alias) => {
                let alias_name = (*alias).to_string();
                let start = sp.start;
                self.bump();
                if self.matches(&TokenKind::LAngle) {
                    let _ = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                    let end = self.tokens[self.pos.saturating_sub(1)].span.end;
                    return Ok(Attribute::Opaque(self.src[start..end].to_string()));
                }
                Ok(self
                    .attr_aliases
                    .get(&alias_name)
                    .cloned()
                    .unwrap_or_else(|| Attribute::Opaque(format!("#{alias_name}"))))
            }
            TokenKind::BareId("array")
                if self.peek(1).is_some_and(|t| t.kind == TokenKind::LAngle) =>
            {
                self.bump();
                let inner = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                if let Some(rest) = inner.strip_prefix("i64:") {
                    let nums = rest
                        .split(',')
                        .filter_map(|x| x.trim().parse::<i64>().ok())
                        .collect();
                    Ok(Attribute::DenseIntArray(nums))
                } else if let Some(rest) = inner.strip_prefix("f64:") {
                    let nums = rest
                        .split(',')
                        .filter_map(|x| x.trim().parse::<f64>().ok())
                        .collect();
                    Ok(Attribute::DenseF64Array(nums))
                } else {
                    Ok(Attribute::Opaque(format!("array<{inner}>")))
                }
            }
            TokenKind::BareId("dense_resource")
                if self
                    .peek(1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::DensePayload(_))) =>
            {
                self.bump();
                let key = self.expect_dense_payload()?;
                let ty = if self.eat(&TokenKind::Colon) {
                    self.parse_type_inner(depth + 1)?
                        .as_tensor()
                        .cloned()
                        .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32))
                } else {
                    TensorType::new(Vec::new(), DType::F32)
                };
                Ok(Attribute::TensorRef {
                    key: key.to_string(),
                    ty,
                })
            }
            TokenKind::BareId("dense")
                if self
                    .peek(1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::DensePayload(_))) =>
            {
                self.bump();
                let inner = self.expect_dense_payload()?;
                let ty = if self.eat(&TokenKind::Colon) {
                    self.parse_type_inner(depth + 1)?
                        .as_tensor()
                        .cloned()
                        .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32))
                } else {
                    TensorType::new(Vec::new(), DType::F32)
                };
                Ok(Attribute::DenseElements {
                    ty,
                    raw_literal: std::sync::Arc::from(inner),
                })
            }
            TokenKind::LBrace => Ok(Attribute::Dictionary(
                self.parse_attr_dict_inner(depth + 1)?,
            )),
            TokenKind::LBracket => {
                let open_sp = self.span();
                self.bump();
                let mut items = Vec::new();
                while !self.matches(&TokenKind::RBracket) {
                    if self.at_eof() {
                        return Err(self.syntax_err(open_sp, "Unclosed `[` in array attribute"));
                    }
                    items.push(self.parse_attribute_value_inner(depth + 1)?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket, "`]` closing array attribute")?;
                if items.is_empty() {
                    Ok(Attribute::DenseIntArray(Vec::new()))
                } else if items.iter().all(|a| matches!(a, Attribute::Int(_))) {
                    let ints = items
                        .into_iter()
                        .filter_map(|a| match a {
                            Attribute::Int(v) => Some(v),
                            _ => None,
                        })
                        .collect();
                    Ok(Attribute::DenseIntArray(ints))
                } else {
                    Ok(Attribute::Array(items))
                }
            }
            TokenKind::Number(_) | TokenKind::Minus | TokenKind::Plus => {
                let raw_start = sp.start;
                let neg = self.eat(&TokenKind::Minus);
                if !neg {
                    let _ = self.eat(&TokenKind::Plus);
                }
                let TokenKind::Number(num_raw) = self.cur().kind else {
                    return Err(self.syntax_err(sp, "Expected numeric literal"));
                };
                self.bump();
                let num_text = if neg {
                    format!("-{num_raw}")
                } else {
                    num_raw.to_string()
                };
                let is_int_lit =
                    !num_raw.contains('.') && !num_raw.contains('e') && !num_raw.contains('E');
                if self.eat(&TokenKind::Colon) {
                    let ty_sp = self.span();
                    let ty_tok = self.cur().slice(self.src).to_string();
                    self.bump();
                    if is_int_lit
                        && matches!(
                            ty_tok.as_str(),
                            "i1" | "i4"
                                | "i8"
                                | "i16"
                                | "i32"
                                | "i64"
                                | "ui8"
                                | "ui16"
                                | "ui32"
                                | "ui64"
                                | "index"
                        )
                        && let Ok(i) = num_text.parse::<i64>()
                    {
                        return Ok(Attribute::Int(i));
                    }
                    if matches!(
                        ty_tok.as_str(),
                        "f8E4M3FN" | "f8E5M2" | "f16" | "bf16" | "f32" | "f64"
                    ) && let Ok(f) = num_text.parse::<f64>()
                    {
                        return Ok(Attribute::Float(f));
                    }
                    let _ = ty_sp;
                    return Ok(Attribute::Opaque(format!("{num_text} : {ty_tok}")));
                }
                let _ = raw_start;
                if is_int_lit && let Ok(i) = num_text.parse::<i64>() {
                    Ok(Attribute::Int(i))
                } else if let Ok(f) = num_text.parse::<f64>() {
                    Ok(Attribute::Float(f))
                } else {
                    Ok(Attribute::Opaque(num_text))
                }
            }
            TokenKind::BareId(_) => {
                let start = sp.start;
                self.bump();
                if self.matches(&TokenKind::LAngle) {
                    let _ = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                }
                let end = self.tokens[self.pos.saturating_sub(1)].span.end;
                Ok(Attribute::Opaque(self.src[start..end].to_string()))
            }
            _ => Err(self.syntax_err(
                sp,
                format!(
                    "Unexpected token `{}` in attribute value",
                    self.cur().slice(self.src)
                ),
            )),
        }
    }

    fn parse_type_inner(&mut self, depth: usize) -> Result<Type, ParseError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            let sp = self.span();
            return Err(self.syntax_err(
                sp,
                format!("Type nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"),
            ));
        }
        let sp = self.span();
        match &self.cur().kind {
            TokenKind::LParen => {
                let open_sp = sp;
                self.bump();
                let mut inputs = Vec::new();
                while !self.matches(&TokenKind::RParen) {
                    if self.at_eof() {
                        return Err(self.syntax_err(open_sp, "Unclosed `(` in function type"));
                    }
                    inputs.push(self.parse_type_inner(depth + 1)?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)` in function type")?;
                self.expect(&TokenKind::Arrow, "`->` in function type")?;
                let mut results = Vec::new();
                if self.eat(&TokenKind::LParen) {
                    while !self.matches(&TokenKind::RParen) {
                        if self.at_eof() {
                            return Err(
                                self.syntax_err(open_sp, "Unclosed `(` in function results")
                            );
                        }
                        results.push(self.parse_type_inner(depth + 1)?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "`)` in function results")?;
                } else {
                    results.push(self.parse_type_inner(depth + 1)?);
                }
                Ok(Type::Function { inputs, results })
            }
            TokenKind::BareId("tuple")
                if self.peek(1).is_some_and(|t| t.kind == TokenKind::LAngle) =>
            {
                self.bump();
                let open_sp = self.expect(&TokenKind::LAngle, "`<` opening `tuple<...>`")?;
                let mut elems = Vec::new();
                while !self.matches(&TokenKind::RAngle) {
                    if self.at_eof() {
                        return Err(self.syntax_err(open_sp, "Unclosed `tuple<...>` type"));
                    }
                    elems.push(self.parse_type_inner(depth + 1)?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RAngle, "`>` closing `tuple<...>`")?;
                Ok(Type::Tuple(elems))
            }
            TokenKind::BareId("tensor")
                if self.peek(1).is_some_and(|t| t.kind == TokenKind::LAngle) =>
            {
                self.bump();
                let inner = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                parse_tensor_inner_str(inner, sp, self.line_offset)
            }
            TokenKind::BangId(_) => {
                let start = sp.start;
                self.bump();
                if self.matches(&TokenKind::LAngle) {
                    let _ = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                }
                let end = self.tokens[self.pos.saturating_sub(1)].span.end;
                let full = self.src[start..end].trim();
                if let Some(dt) = try_parse_dtype(full) {
                    Ok(Type::Scalar(dt))
                } else {
                    Ok(Type::Opaque(full.to_string()))
                }
            }
            TokenKind::BareId(id) => {
                let id_str = (*id).to_string();
                self.bump();
                if let Some(dt) = try_parse_dtype(&id_str) {
                    Ok(Type::Scalar(dt))
                } else {
                    Ok(Type::Opaque(id_str))
                }
            }
            _ => Err(self.syntax_err(
                sp,
                format!("Expected type, found `{}`", self.cur().slice(self.src)),
            )),
        }
    }
}

fn parse_tensor_inner_str(inner: &str, sp: Span, line_offset: usize) -> Result<Type, ParseError> {
    let line = sp.line + line_offset;
    let adj_span = Span { line, ..sp };
    if let Some(q_idx) = inner.find("!quant.uniform<") {
        let dims_prefix = &inner[..q_idx];
        let quant_part = &inner[q_idx..];
        let shape = parse_type_dims(
            dims_prefix.trim_end_matches('x').split('x'),
            adj_span,
            inner,
        )?;
        let dtype = parse_dtype(quant_part);
        return Ok(Type::Tensor(TensorType {
            shape,
            dtype,
            encoding: None,
        }));
    }

    let (shape_dtype, encoding) = match split_first_top_level_comma(inner) {
        Some((head, tail)) => (head.trim(), Some(tail.trim().to_string())),
        None => (inner.trim(), None),
    };
    let tokens: Vec<&str> = shape_dtype.split('x').collect();
    let dtype_str = tokens.last().copied().unwrap_or("");
    let dtype = try_parse_dtype(dtype_str).ok_or_else(|| ParseError::Syntax {
        line: adj_span.line,
        col: adj_span.col,
        span: adj_span,
        message: format!("Unknown tensor element type `{dtype_str}` in `tensor<{inner}>`"),
    })?;
    let shape = parse_type_dims(
        tokens[..tokens.len().saturating_sub(1)].iter().copied(),
        adj_span,
        inner,
    )?;
    Ok(Type::Tensor(TensorType {
        shape,
        dtype,
        encoding,
    }))
}

fn split_first_top_level_comma(s: &str) -> Option<(&str, &str)> {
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
                '<' | '(' | '[' | '{' => depth += 1,
                '>' | ')' | ']' | '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => return Some((&s[..i], &s[i + 1..])),
                _ => {}
            }
        }
    }
    None
}

fn parse_type_dims(
    dims: impl Iterator<Item = impl AsRef<str>>,
    span: Span,
    full_type: &str,
) -> Result<Vec<Dim>, ParseError> {
    let mut shape = Vec::new();
    let mut prod = 1i64;
    for dim_tok_raw in dims {
        let dim_tok = dim_tok_raw.as_ref().trim();
        if dim_tok.is_empty() {
            continue;
        }
        if dim_tok == "?" {
            shape.push(Dim::Dynamic);
        } else if let Ok(n) = dim_tok.parse::<i64>() {
            if n < 0 {
                return Err(ParseError::Syntax {
                    line: span.line,
                    col: span.col,
                    span,
                    message: format!("Negative static dimension `{n}` in `tensor<{full_type}>`"),
                });
            }
            prod = prod
                .checked_mul(n.max(1))
                .ok_or_else(|| ParseError::Syntax {
                    line: span.line,
                    col: span.col,
                    span,
                    message: format!("Tensor dimension product overflow in `tensor<{full_type}>`"),
                })?;
            let max_elems = TensorType::max_tensor_elements();
            if prod > max_elems {
                return Err(ParseError::Syntax {
                    line: span.line,
                    col: span.col,
                    span,
                    message: format!(
                        "Tensor element count {prod} exceeds limit ({max_elems}) in \
                         `tensor<{full_type}>`"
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

fn resolve_loc_inner(loc_part: &str, aliases: &HashMap<String, Location>) -> Location {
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
            file: super::lexer::unescape_mlir_string(file),
            line: l,
            col: c,
        }
    } else {
        Location::Named(super::lexer::unescape_mlir_string(
            loc_part.trim_matches('"'),
        ))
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

fn parse_dense_f32_within_budget(
    raw_literal: &str,
    max_budget_elems: usize,
) -> Result<Option<ParsedDenseF32>, usize> {
    if let Some(val) = parse_splat_f32_literal(raw_literal) {
        return Ok(Some(ParsedDenseF32::Splat(val)));
    }
    let trimmed = raw_literal.trim();
    if !trimmed.starts_with('[') {
        return Ok(None);
    }
    let cap = max_budget_elems
        .min(MAX_INLINE_DENSE_ELEMENTS)
        .min(trimmed.len() / 2 + 1);
    let mut vals = Vec::with_capacity(cap);
    for tok in trimmed.split(',') {
        let tok = crate::tensor_store::trim_dense_element(tok);
        if tok.is_empty() {
            continue;
        }
        let Ok(v) = tok.parse::<f32>() else {
            return Ok(None);
        };
        if vals.len() >= MAX_INLINE_DENSE_ELEMENTS {
            return Ok(None);
        }
        if vals.len() >= max_budget_elems {
            return Err(vals.len().saturating_add(1));
        }
        vals.push(v);
    }
    if vals.len() == 1 {
        return Ok(Some(ParsedDenseF32::Splat(vals[0])));
    }
    Ok(Some(ParsedDenseF32::Dense(vals)))
}

/// Parse an MLIR text string into a CastForge `Module`.
pub fn parse_mlir(input: &str) -> Result<Module, ParseError> {
    let mut parser = MlirParser::new();
    parser.parse_module(input)
}

/// A-to-B Translator (`Text(MLIR) -> Ir(Module)`).
#[derive(Default)]
pub struct MlirParseTranslator;

impl crate::Translator for MlirParseTranslator {
    fn name(&self) -> &str {
        "parse-mlir"
    }

    fn input_kind(&self) -> &'static str {
        "text"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::Payload) -> anyhow::Result<crate::Payload> {
        let src = input.into_text()?;
        let module = parse_mlir(&src)?;
        Ok(crate::Payload::from_ir(module))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PrintOptions, print_mlir, print_mlir_with_options};

    #[test]
    fn test_recursive_descent_multiline_inline_regions_and_aliases() {
        let src = concat!(
            "#loc1 = loc(\"src/layer.py\":42:7)\n",
            "#map0 = #stablehlo<comparison_direction EQ>\n",
            "module @rd_test {\n",
            "  func.func @forward(\n",
            "    %x: tensor<2x4xf32> {jax.arg_info = \"x\"},\n",
            "    %y: tensor<2x4xf32>\n",
            "  ) -> (tensor<2x4xf32> {jax.result_info = \"out\"}) {\n",
            "    %sum = stablehlo.add\n",
            "      %x,\n",
            "      %y\n",
            "      : tensor<2x4xf32> loc(#loc1)\n",
            "    %w = \"stablehlo.while\"(%sum) ({\n",
            "    ^bb0(%arg0: tensor<2x4xf32>):\n",
            "      %cond = stablehlo.compare %arg0, %arg0, EQ\n",
            "        : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>\n",
            "      stablehlo.return %cond : tensor<2x4xi1>\n",
            "    }, {\n",
            "    ^bb0(%arg1: tensor<2x4xf32>):\n",
            "      %next = \"stablehlo.add\"(%arg1, %arg1) {\n",
            "        tag = \"line1\\nquote\\\"ok\\\"\",\n",
            "        unit_flag,\n",
            "        alias_ref = #map0,\n",
            "      } : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "      stablehlo.return %next : tensor<2x4xf32>\n",
            "    }) : (tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "    return %w : tensor<2x4xf32>\n",
            "  } loc(#loc1)\n",
            "}\n",
        );
        let m = parse_mlir(src).expect("parse complex multiline MLIR");
        assert!(m.verify_strict().is_ok());
        let fn_id = m.functions()[0];
        assert_eq!(
            m.ops[fn_id].location,
            Location::FileLineCol {
                file: "src/layer.py".to_string(),
                line: 42,
                col: 7,
            }
        );
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let while_op = &m.ops[m.blocks[blk].ops[1]];
        assert_eq!(while_op.regions.len(), 2);

        // String-escape round-trip idempotency (no backslash multiplication)
        let printed1 = print_mlir_with_options(
            &m,
            PrintOptions {
                generic_form: true,
                print_locations: false,
            },
        );
        let m2 = parse_mlir(&printed1).expect("reparse printed generic form");
        let printed2 = print_mlir_with_options(
            &m2,
            PrintOptions {
                generic_form: true,
                print_locations: false,
            },
        );
        assert_eq!(printed1, printed2);

        // Compact single-line module without any newlines
        let compact = concat!(
            "module @c { func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> ",
            "{ %y = stablehlo.tanh %x : tensor<4xf32> return %y : tensor<4xf32> } }"
        );
        let mc = parse_mlir(compact).expect("parse compact single-line MLIR");
        assert!(print_mlir(&mc).contains("stablehlo.tanh"));

        // Multi-block region parsing (^bb0, ^bb1)
        let multi_blk = concat!(
            "module @mb {\n",
            "  func.func @cfg(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "  ^bb0:\n",
            "    %t = stablehlo.tanh %x : tensor<4xf32>\n",
            "  ^bb1(%b: tensor<4xf32>):\n",
            "    %n = stablehlo.negate %b : tensor<4xf32>\n",
            "    return %n : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mb = parse_mlir(multi_blk).expect("parse multi-block region");
        let mb_fn = mb.functions()[0];
        let mb_reg = mb.ops[mb_fn].regions[0];
        assert_eq!(mb.regions[mb_reg].blocks.len(), 2);
        assert_eq!(
            mb.blocks[mb.regions[mb_reg].blocks[0]].label.as_deref(),
            Some("bb0")
        );
        assert_eq!(
            mb.blocks[mb.regions[mb_reg].blocks[1]].label.as_deref(),
            Some("bb1")
        );
    }

    #[test]
    fn test_recursive_descent_rejects_stray_tokens_and_bad_nesting() {
        let stray = concat!(
            "module @bad {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.add %x, %x, bogus_kw : tensor<4xf32>\n",
            "    return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let err = parse_mlir(stray).expect_err("stray token before `:` must error");
        assert!(matches!(err, ParseError::Syntax { line: 3, .. }));

        let undef = concat!(
            "module @u { func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> ",
            "{ return %missing : tensor<4xf32> } }"
        );
        let err_u = parse_mlir(undef).expect_err("undefined SSA must error");
        assert!(matches!(
            err_u,
            ParseError::UndefinedValue { name, .. } if name == "missing"
        ));

        let unclosed = "module @unclosed { func.func @f() {";
        assert!(matches!(
            parse_mlir(unclosed),
            Err(ParseError::Syntax { .. })
        ));

        let neg_dim = concat!(
            "module @n { func.func @f(%x: tensor<-2xf32>) -> tensor<2xf32> ",
            "{ return %x : tensor<2xf32> } }"
        );
        assert!(matches!(
            parse_mlir(neg_dim),
            Err(ParseError::Syntax { .. })
        ));

        // Nested region depth limit
        let mut deep =
            "module @deep { func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n".to_string();
        for _ in 0..(MAX_REGION_NESTING_DEPTH + 2) {
            deep.push_str("\"test.wrap\"() ({\n");
        }
        deep.push_str("return %x : tensor<4xf32>\n");
        for _ in 0..(MAX_REGION_NESTING_DEPTH + 2) {
            deep.push_str("}) : () -> ()\n");
        }
        deep.push_str("return %x : tensor<4xf32> } }");
        assert!(matches!(parse_mlir(&deep), Err(ParseError::Syntax { .. })));
    }

    #[test]
    fn test_parser_lazy_splats_and_tensor_store_budget() {
        // 12 repeated 64 MiB splats (scalar and bracketed) must store lazily with 0 heap bytes.
        let mut splat_mlir =
            String::from("module @splat_many {\n  func.func @main() -> tensor<16777216xf32> {\n");
        for i in 0..12 {
            let lit = if i % 2 == 0 { "0.0" } else { "[1.5]" };
            splat_mlir.push_str(&format!(
                "    %c{i} = stablehlo.constant dense<{lit}> : tensor<16777216xf32>\n"
            ));
        }
        splat_mlir.push_str("    func.return %c0 : tensor<16777216xf32>\n  }\n}\n");

        let module = parse_mlir(&splat_mlir).expect("parse 12 large splats lazily");
        assert_eq!(module.tensor_store.len(), 12);
        assert_eq!(module.tensor_store.materialized_bytes(), 0);
        for i in 0..12 {
            let entry = module
                .tensor_store
                .get(&format!("c{i}"))
                .expect("splat entry present");
            let expected = if i % 2 == 0 { 0.0 } else { 1.5 };
            assert_eq!(entry.as_f32_splat(), Some(expected));
            assert!(entry.as_f32_slice().is_none());
        }

        // Aggregate non-splat dense constants exceeding the configured budget return ParseError.
        let dense_ok = concat!(
            "module @dense_cap {\n",
            "  func.func @main() -> tensor<4xf32> {\n",
            "    %a = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n",
            "    %b = stablehlo.constant dense<[5.0, 6.0, 7.0, 8.0]> : tensor<4xf32>\n",
            "    func.return %b : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut parser_ok = MlirParser::with_max_tensor_store_bytes(32);
        let parsed_ok = parser_ok
            .parse_module(dense_ok)
            .expect("32 bytes fits in 32-byte budget");
        assert_eq!(parsed_ok.tensor_store.materialized_bytes(), 32);

        let dense_over = concat!(
            "module @dense_cap {\n",
            "  func.func @main() -> tensor<4xf32> {\n",
            "    %a = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n",
            "    %b = stablehlo.constant dense<[5.0, 6.0, 7.0, 8.0]> : tensor<4xf32>\n",
            "    %c = stablehlo.constant dense<[9.0, 10.0, 11.0, 12.0]> : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut parser_over = MlirParser::with_max_tensor_store_bytes(32);
        let err = parser_over
            .parse_module(dense_over)
            .expect_err("48 bytes must exceed 32-byte budget");
        assert!(matches!(err, ParseError::MemoryBudgetExceeded { .. }));
    }

    #[test]
    fn test_ssa_scope_single_level_shadowing() {
        let src = concat!(
            "module @shadow_single {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %r = \"test.region\"(%x) ({\n",
            "    ^bb0(%x: tensor<4xf32>):\n",
            "      %inner = stablehlo.tanh %x : tensor<4xf32>\n",
            "      stablehlo.return %inner : tensor<4xf32>\n",
            "    }) : (tensor<4xf32>) -> tensor<4xf32>\n",
            "    %after = stablehlo.negate %x : tensor<4xf32>\n",
            "    %sum = stablehlo.add %r, %after : tensor<4xf32>\n",
            "    return %sum : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let m = parse_mlir(src).expect("parse single-level shadowing");
        let fn_id = m.functions()[0];
        let fn_blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let outer_x = m.blocks[fn_blk].arguments[0];

        let region_op = &m.ops[m.blocks[fn_blk].ops[0]];
        let inner_blk = m.regions[region_op.regions[0]].blocks[0];
        let inner_x = m.blocks[inner_blk].arguments[0];
        assert_ne!(outer_x, inner_x);

        let inner_tanh = &m.ops[m.blocks[inner_blk].ops[0]];
        assert_eq!(inner_tanh.operands[0], inner_x);

        let outer_neg = &m.ops[m.blocks[fn_blk].ops[1]];
        assert_eq!(outer_neg.operands[0], outer_x);
    }

    #[test]
    fn test_ssa_scope_repeated_shadowing_within_region() {
        let src = concat!(
            "module @shadow_repeat {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %r = \"test.region\"(%x) ({\n",
            "      %x = stablehlo.tanh %x : tensor<4xf32>\n",
            "      %u1 = stablehlo.abs %x : tensor<4xf32>\n",
            "      %x = stablehlo.negate %u1 : tensor<4xf32>\n",
            "      %local = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
            "      %local = stablehlo.add %local, %x : tensor<4xf32>\n",
            "      stablehlo.return %local : tensor<4xf32>\n",
            "    }) : (tensor<4xf32>) -> tensor<4xf32>\n",
            "    %after = stablehlo.add %r, %x : tensor<4xf32>\n",
            "    return %after : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let m = parse_mlir(src).expect("parse repeated shadowing");
        let fn_id = m.functions()[0];
        let fn_blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let outer_x = m.blocks[fn_blk].arguments[0];

        let region_op = &m.ops[m.blocks[fn_blk].ops[0]];
        let inner_blk = m.regions[region_op.regions[0]].blocks[0];
        let inner_ops = &m.blocks[inner_blk].ops;

        // First %x = tanh(%x) reads outer_x, produces x1
        assert_eq!(m.ops[inner_ops[0]].operands[0], outer_x);
        let x1 = m.ops[inner_ops[0]].results[0];
        // %u1 = abs(%x) reads x1
        assert_eq!(m.ops[inner_ops[1]].operands[0], x1);
        // Second %x = negate(%u1) produces x2
        let x2 = m.ops[inner_ops[2]].results[0];
        assert_ne!(x1, x2);
        // Second %local = add(%local, %x) reads first %local and x2
        let local1 = m.ops[inner_ops[3]].results[0];
        assert_eq!(m.ops[inner_ops[4]].operands[0], local1);
        assert_eq!(m.ops[inner_ops[4]].operands[1], x2);
        let local2 = m.ops[inner_ops[4]].results[0];
        assert_eq!(m.ops[inner_ops[5]].operands[0], local2);

        // After region exits, %x resolves back to outer_x
        let outer_add = &m.ops[m.blocks[fn_blk].ops[1]];
        assert_eq!(outer_add.operands[1], outer_x);

        // Region-local name defined twice must not leak outside the region
        let leak_src = concat!(
            "module @leak_check {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    \"test.region\"(%x) ({\n",
            "      %local = stablehlo.tanh %x : tensor<4xf32>\n",
            "      %local = stablehlo.negate %local : tensor<4xf32>\n",
            "      stablehlo.return %local : tensor<4xf32>\n",
            "    }) : (tensor<4xf32>) -> ()\n",
            "    return %local : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let err = parse_mlir(leak_src).expect_err("inner-only SSA must not leak");
        assert!(matches!(
            err,
            ParseError::UndefinedValue { name, .. } if name == "local"
        ));
    }

    #[test]
    fn test_ssa_scope_multilevel_nesting() {
        let src = concat!(
            "module @nested_scopes {\n",
            "  func.func @f(%v: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %r1 = \"test.l1\"(%v) ({\n",
            "    ^bb0(%v: tensor<4xf32>):\n",
            "      %r2 = \"test.l2\"(%v) ({\n",
            "      ^bb0(%v: tensor<4xf32>):\n",
            "        %r3 = \"test.l3\"(%v) ({\n",
            "        ^bb0(%v: tensor<4xf32>):\n",
            "          %l3_out = stablehlo.tanh %v : tensor<4xf32>\n",
            "          stablehlo.return %l3_out : tensor<4xf32>\n",
            "        }) : (tensor<4xf32>) -> tensor<4xf32>\n",
            "        %l2_out = stablehlo.add %r3, %v : tensor<4xf32>\n",
            "        stablehlo.return %l2_out : tensor<4xf32>\n",
            "      }) : (tensor<4xf32>) -> tensor<4xf32>\n",
            "      %l1_out = stablehlo.add %r2, %v : tensor<4xf32>\n",
            "      stablehlo.return %l1_out : tensor<4xf32>\n",
            "    }) : (tensor<4xf32>) -> tensor<4xf32>\n",
            "    %l0_out = stablehlo.add %r1, %v : tensor<4xf32>\n",
            "    return %l0_out : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let m = parse_mlir(src).expect("parse 3-level nested shadowing");
        let fn_id = m.functions()[0];
        let b0 = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let v0 = m.blocks[b0].arguments[0];

        let op_l1 = &m.ops[m.blocks[b0].ops[0]];
        let b1 = m.regions[op_l1.regions[0]].blocks[0];
        let v1 = m.blocks[b1].arguments[0];

        let op_l2 = &m.ops[m.blocks[b1].ops[0]];
        let b2 = m.regions[op_l2.regions[0]].blocks[0];
        let v2 = m.blocks[b2].arguments[0];

        let op_l3 = &m.ops[m.blocks[b2].ops[0]];
        let b3 = m.regions[op_l3.regions[0]].blocks[0];
        let v3 = m.blocks[b3].arguments[0];

        // All four bindings must be distinct
        assert_ne!(v0, v1);
        assert_ne!(v1, v2);
        assert_ne!(v2, v3);

        // Level 3 uses v3; after exiting each level, %v resolves to v2, v1, v0 respectively
        assert_eq!(m.ops[m.blocks[b3].ops[0]].operands[0], v3);
        assert_eq!(m.ops[m.blocks[b2].ops[1]].operands[1], v2);
        assert_eq!(m.ops[m.blocks[b1].ops[1]].operands[1], v1);
        assert_eq!(m.ops[m.blocks[b0].ops[1]].operands[1], v0);
    }

    #[test]
    fn test_ssa_scope_func_isolation_from_outer_values() {
        // A func.func body must not resolve SSA values defined in an outer scope.
        let cross_ref = concat!(
            "module @iso_err {\n",
            "  %outer = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
            "  func.func @f() -> tensor<4xf32> {\n",
            "    return %outer : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let err = parse_mlir(cross_ref).expect_err("func.func must not see outer SSA values");
        assert!(matches!(
            err,
            ParseError::UndefinedValue { name, .. } if name == "outer"
        ));

        // Defining the same name inside func.func must not clobber the outer scope binding.
        let preserve_outer = concat!(
            "module @iso_ok {\n",
            "  %outer = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
            "  func.func @f(%outer: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %inner = stablehlo.tanh %outer : tensor<4xf32>\n",
            "    return %inner : tensor<4xf32>\n",
            "  }\n",
            "  %use_outer = stablehlo.negate %outer : tensor<4xf32>\n",
            "}\n",
        );
        let m = parse_mlir(preserve_outer).expect("func.func preserves outer SSA scope");
        let root_blk = m.body_block();
        let outer_val = m.ops[m.blocks[root_blk].ops[0]].results[0];
        let fn_op = &m.ops[m.blocks[root_blk].ops[1]];
        let fn_blk = m.regions[fn_op.regions[0]].blocks[0];
        let fn_arg = m.blocks[fn_blk].arguments[0];
        assert_ne!(outer_val, fn_arg);

        let use_outer = &m.ops[m.blocks[root_blk].ops[2]];
        assert_eq!(use_outer.operands[0], outer_val);
    }

    #[test]
    fn test_ssa_scope_restores_on_parse_error_and_parser_reuse() {
        let mut parser = MlirParser::new();

        // Top-level %outer is defined, then a nested region shadows %outer, defines %leaked,
        // and fails with a ParseError.
        let failing = concat!(
            "module @err_unwind {\n",
            "  %outer = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
            "  \"test.wrap\"(%outer) ({\n",
            "    %outer = stablehlo.tanh %outer : tensor<4xf32>\n",
            "    %leaked = stablehlo.negate %outer : tensor<4xf32>\n",
            "    %bad = stablehlo.add %leaked, %missing : tensor<4xf32>\n",
            "    stablehlo.return %bad : tensor<4xf32>\n",
            "  }) : (tensor<4xf32>) -> ()\n",
            "}\n",
        );
        let err = parser
            .parse_module(failing)
            .expect_err("undefined value inside nested region must fail");
        assert!(matches!(
            err,
            ParseError::UndefinedValue { name, .. } if name == "missing"
        ));

        // Undo log must be completely unwound and no inner bindings may remain.
        assert!(parser.ssa_scope.undo_log.is_empty());
        assert_eq!(parser.ssa_scope.tracking_depth, 0);
        assert!(parser.ssa_scope.get("leaked").is_none());
        assert!(parser.ssa_scope.get("outer").is_some());

        // Reusing the same MlirParser instance must cleanly parse a valid module.
        let valid = concat!(
            "module @reuse_ok {\n",
            "  func.func @f(%a: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %b = stablehlo.tanh %a : tensor<4xf32>\n",
            "    return %b : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let m = parser
            .parse_module(valid)
            .expect("reused parser should parse valid module");
        assert!(m.verify_strict().is_ok());
        assert!(parser.ssa_scope.undo_log.is_empty());
        assert_eq!(parser.ssa_scope.tracking_depth, 0);
    }
}
