//! Recursive-descent MLIR and StableHLO parser implementation (`parser::mlir`).

use super::lexer::{Span, Token, TokenKind, tokenize};
use crate::{
    Attribute, BlockId, DEFAULT_MAX_TENSOR_STORE_BYTES, DType, Dim, Location,
    MAX_INLINE_DENSE_ELEMENTS, Module, OpDesc, OpName, ParsedDenseF32, RegionId, TensorBacking,
    TensorEntry, TensorStore, TensorType, Type, ValueId, parse_splat_f32_literal,
};
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;
use thiserror::Error;

/// Maximum nested region depth allowed during parsing to prevent stack overflow on crafted inputs.
pub const MAX_REGION_NESTING_DEPTH: usize = 64;

/// Maximum cumulative attribute nodes parsed or expanded across an MLIR module.
pub const MAX_PARSED_ATTR_NODES: usize = 262_144;

/// Maximum cumulative attribute bytes parsed or cloned across an MLIR module.
pub const MAX_PARSED_ATTR_BYTES: usize = 64 * 1024 * 1024;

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

struct AttrAliasEntry {
    attr: Attribute,
    effective_depth: usize,
    node_count: usize,
    byte_cost: usize,
}

fn attr_metrics(attr: &Attribute) -> (usize, usize, usize) {
    match attr {
        Attribute::Array(items) => {
            let mut max_child_depth = 0usize;
            let mut total_nodes = 1usize;
            let mut total_bytes = 0usize;
            for item in items {
                let (d, n, b) = attr_metrics(item);
                max_child_depth = max_child_depth.max(d);
                total_nodes = total_nodes.saturating_add(n);
                total_bytes = total_bytes.saturating_add(b);
            }
            (max_child_depth.saturating_add(1), total_nodes, total_bytes)
        }
        Attribute::Dictionary(map) => {
            let mut max_child_depth = 0usize;
            let mut total_nodes = 1usize;
            let mut total_bytes = 0usize;
            for (k, val) in map {
                let (d, n, b) = attr_metrics(val);
                max_child_depth = max_child_depth.max(d);
                total_nodes = total_nodes.saturating_add(n);
                total_bytes = total_bytes.saturating_add(k.len()).saturating_add(b);
            }
            (max_child_depth.saturating_add(1), total_nodes, total_bytes)
        }
        Attribute::DenseIntArray(vals) => (
            0,
            1usize.saturating_add(vals.len()),
            vals.len().saturating_mul(size_of::<i64>()),
        ),
        Attribute::DenseF64Array(vals) => (
            0,
            1usize.saturating_add(vals.len()),
            vals.len().saturating_mul(size_of::<f64>()),
        ),
        Attribute::String(s) | Attribute::SymbolRef(s) | Attribute::Opaque(s) => (0, 1, s.len()),
        Attribute::TensorRef { key, .. } => (0, 1, key.len()),
        // DenseElements stores raw_literal in Arc<str>, so cloning an alias is O(1).
        Attribute::DenseElements { .. } => (0, 1, 0),
        Attribute::Bool(_) | Attribute::Int(_) | Attribute::Float(_) | Attribute::Type(_) => {
            (0, 1, 0)
        }
    }
}

/// Recursive-descent MLIR and StableHLO parser.
pub struct MlirParser {
    ssa_scope: SsaScope,
    loc_aliases: HashMap<String, Location>,
    attr_aliases: HashMap<String, AttrAliasEntry>,
    max_tensor_store_bytes: usize,
    eager_inline_dense: bool,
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
            eager_inline_dense: false,
        }
    }

    /// Configures whether inline `dense<...>` constants are eagerly materialized into
    /// [`Module::tensor_store`] during parsing (defaults to `false`).
    pub fn with_eager_inline_dense(mut self, eager_inline_dense: bool) -> Self {
        self.eager_inline_dense = eager_inline_dense;
        self
    }

    /// Returns whether eager materialization of inline `dense<...>` constants is enabled.
    pub fn eager_inline_dense(&self) -> bool {
        self.eager_inline_dense
    }

    /// Parses a full MLIR textual module into a CastForge [`Module`], defaulting unannotated
    /// operations to [`Location::Unknown`].
    pub fn parse_module(&mut self, input: &str) -> Result<Module, ParseError> {
        self.parse_module_inner(input, None, 0)
    }

    /// Parses a full MLIR textual module into a CastForge [`Module`], attaching
    /// [`Location::FileLineCol`] from operation token spans (adjusted by 0-based `line_offset`)
    /// whenever an operation does not specify an explicit trailing `loc(...)`.
    pub fn parse_module_with_source_locations(
        &mut self,
        input: &str,
        file: &str,
        line_offset: usize,
    ) -> Result<Module, ParseError> {
        self.parse_module_inner(input, Some(file), line_offset)
    }

    fn parse_module_inner(
        &mut self,
        input: &str,
        default_loc_file: Option<&str>,
        line_offset: usize,
    ) -> Result<Module, ParseError> {
        self.ssa_scope.clear();
        self.loc_aliases.clear();
        self.attr_aliases.clear();

        let tokens = tokenize(input).map_err(|err| offset_parse_error(err, line_offset))?;
        let mut cursor = ParserCursor {
            src: input,
            tokens,
            pos: 0,
            line_offset,
            default_loc_file,
            ssa_scope: &mut self.ssa_scope,
            loc_aliases: &mut self.loc_aliases,
            attr_aliases: &mut self.attr_aliases,
            resource_ref_types: HashMap::new(),
            parsed_attr_nodes: 0,
            parsed_attr_bytes: 0,
            eager_inline_dense: self.eager_inline_dense,
            deferred_dense_bytes: 0,
        };

        let mut module = Module::new(None);
        module.tensor_store = TensorStore::with_max_bytes(self.max_tensor_store_bytes);
        let root_blk = module.body_block();
        cursor.parse_top_level(&mut module, root_blk)?;
        Ok(module)
    }
}

fn offset_parse_error(err: ParseError, line_offset: usize) -> ParseError {
    if line_offset == 0 {
        return err;
    }
    match err {
        ParseError::Syntax {
            line,
            col,
            mut span,
            message,
        } => {
            let line = line.saturating_add(line_offset);
            span.line = span.line.saturating_add(line_offset);
            ParseError::Syntax {
                line,
                col,
                span,
                message,
            }
        }
        ParseError::UndefinedValue {
            line,
            col,
            mut span,
            name,
        } => {
            let line = line.saturating_add(line_offset);
            span.line = span.line.saturating_add(line_offset);
            ParseError::UndefinedValue {
                line,
                col,
                span,
                name,
            }
        }
        ParseError::MemoryBudgetExceeded {
            line,
            col,
            mut span,
            message,
        } => {
            let line = line.saturating_add(line_offset);
            span.line = span.line.saturating_add(line_offset);
            ParseError::MemoryBudgetExceeded {
                line,
                col,
                span,
                message,
            }
        }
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
        default_loc_file: None,
        ssa_scope: &mut ssa_scope,
        loc_aliases: &mut locs,
        attr_aliases: &mut attrs,
        resource_ref_types: HashMap::new(),
        parsed_attr_nodes: 0,
        parsed_attr_bytes: 0,
        eager_inline_dense: false,
        deferred_dense_bytes: 0,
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
        default_loc_file: None,
        ssa_scope: &mut ssa_scope,
        loc_aliases: &mut locs,
        attr_aliases: &mut attrs,
        resource_ref_types: HashMap::new(),
        parsed_attr_nodes: 0,
        parsed_attr_bytes: 0,
        eager_inline_dense: false,
        deferred_dense_bytes: 0,
    };
    cursor
        .parse_attribute_value_inner(0)
        .unwrap_or_else(|_| Attribute::Opaque(val_str.to_string()))
}

struct OpTailOptions<'a> {
    colon_context: &'a str,
    region_depth: Option<usize>,
    is_custom: bool,
    omit_empty_terminator_results: bool,
}

struct ParserCursor<'a, 's> {
    src: &'a str,
    tokens: Vec<Token<'a>>,
    pos: usize,
    line_offset: usize,
    default_loc_file: Option<&'a str>,
    ssa_scope: &'s mut SsaScope,
    loc_aliases: &'s mut HashMap<String, Location>,
    attr_aliases: &'s mut HashMap<String, AttrAliasEntry>,
    resource_ref_types: HashMap<String, TensorType>,
    parsed_attr_nodes: usize,
    parsed_attr_bytes: usize,
    eager_inline_dense: bool,
    deferred_dense_bytes: usize,
}

impl<'a, 's> ParserCursor<'a, 's> {
    fn default_loc(&self, sp: Span) -> Location {
        match self.default_loc_file {
            Some(file) => Location::FileLineCol {
                file: file.to_string(),
                line: u32::try_from(sp.line.saturating_add(self.line_offset)).unwrap_or(u32::MAX),
                col: u32::try_from(sp.col).unwrap_or(u32::MAX),
            },
            None => Location::Unknown,
        }
    }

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

    fn charge_attr_nodes(&mut self, sp: Span, count: usize) -> Result<(), ParseError> {
        let next = self
            .parsed_attr_nodes
            .checked_add(count)
            .filter(|&total| total <= MAX_PARSED_ATTR_NODES)
            .ok_or_else(|| {
                self.budget_err(
                    sp,
                    format!(
                        "Attribute node budget exceeded (limit: {MAX_PARSED_ATTR_NODES} nodes)"
                    ),
                )
            })?;
        self.parsed_attr_nodes = next;
        Ok(())
    }

    fn charge_attr_bytes(&mut self, sp: Span, bytes: usize) -> Result<(), ParseError> {
        let next = self
            .parsed_attr_bytes
            .checked_add(bytes)
            .filter(|&total| total <= MAX_PARSED_ATTR_BYTES)
            .ok_or_else(|| {
                self.budget_err(
                    sp,
                    format!(
                        "Attribute byte budget exceeded (limit: {MAX_PARSED_ATTR_BYTES} bytes)"
                    ),
                )
            })?;
        self.parsed_attr_bytes = next;
        Ok(())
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
            if matches!(self.cur().kind, TokenKind::FileMetadataOpen) {
                self.parse_file_metadata(module)?;
                continue;
            }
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

    fn parse_file_metadata(&mut self, module: &mut Module) -> Result<(), ParseError> {
        let open_sp = self.expect(&TokenKind::FileMetadataOpen, "`{-#` opening file metadata")?;
        while !self.matches(&TokenKind::FileMetadataClose) {
            if self.at_eof() {
                return Err(self.syntax_err(open_sp, "Unclosed file metadata `{-#`"));
            }
            let key = self.parse_metadata_key("file metadata section name")?;
            self.expect(&TokenKind::Colon, "`:` after file metadata section name")?;
            if key == "dialect_resources" {
                self.parse_dialect_resources_section(module, 0)?;
            } else {
                self.skip_metadata_value(0)?;
            }
            if !self.eat(&TokenKind::Comma) && !self.matches(&TokenKind::FileMetadataClose) {
                let sp = self.span();
                return Err(self.syntax_err(
                    sp,
                    format!(
                        "Expected `,` or `#-}}` in file metadata, found `{}`",
                        self.cur().slice(self.src)
                    ),
                ));
            }
        }
        self.expect(&TokenKind::FileMetadataClose, "`#-}` closing file metadata")?;
        Ok(())
    }

    fn parse_metadata_key(&mut self, what: &str) -> Result<String, ParseError> {
        let sp = self.span();
        match &self.cur().kind {
            TokenKind::BareId(k) => {
                let s = (*k).to_string();
                self.bump();
                Ok(s)
            }
            TokenKind::StringLit(k) => {
                let s = k.clone();
                self.bump();
                Ok(s)
            }
            _ => Err(self.syntax_err(
                sp,
                format!("Expected {what}, found `{}`", self.cur().slice(self.src)),
            )),
        }
    }

    fn parse_dialect_resources_section(
        &mut self,
        module: &mut Module,
        depth: usize,
    ) -> Result<(), ParseError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            let sp = self.span();
            return Err(self.syntax_err(
                sp,
                format!("Metadata nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"),
            ));
        }
        let open_sp = self.expect(&TokenKind::LBrace, "`{` opening `dialect_resources`")?;
        while !self.matches(&TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.syntax_err(open_sp, "Unclosed `{` in `dialect_resources`"));
            }
            let _dialect = self.parse_metadata_key("dialect name in `dialect_resources`")?;
            self.expect(
                &TokenKind::Colon,
                "`:` after dialect name in `dialect_resources`",
            )?;
            let d_open = self.expect(&TokenKind::LBrace, "`{` opening dialect resource entries")?;
            while !self.matches(&TokenKind::RBrace) {
                if self.at_eof() {
                    return Err(
                        self.syntax_err(d_open, "Unclosed `{` in dialect resource dictionary")
                    );
                }
                let res_key = self.parse_metadata_key("resource key in `dialect_resources`")?;
                self.expect(
                    &TokenKind::Colon,
                    "`:` after resource key in `dialect_resources`",
                )?;
                let val_sp = self.span();
                if let Some(TokenKind::StringLit(raw)) =
                    self.tokens.get_mut(self.pos).map(|t| &mut t.kind)
                {
                    let raw_val = std::mem::take(raw);
                    self.bump();
                    self.insert_dialect_resource_entry(module, res_key, &raw_val, val_sp)?;
                } else {
                    self.skip_metadata_value(depth + 1)?;
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace, "`}` closing dialect resource entries")?;
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}` closing `dialect_resources`")?;
        Ok(())
    }

    fn insert_dialect_resource_entry(
        &self,
        module: &mut Module,
        res_key: String,
        raw_val: &str,
        val_sp: Span,
    ) -> Result<(), ParseError> {
        let ref_ty = self.resource_ref_types.get(&res_key).cloned();
        let bytes = if let Some(hex) = raw_val
            .strip_prefix("0x")
            .or_else(|| raw_val.strip_prefix("0X"))
        {
            let hex_bytes = hex.as_bytes();
            if !hex_bytes.len().is_multiple_of(2) {
                return Err(self.syntax_err(
                    val_sp,
                    format!("Odd-length hex blob in `dialect_resources` for `{res_key}`"),
                ));
            }
            let raw_len = hex_bytes.len() / 2;
            let expected_ty_bytes = ref_ty.as_ref().and_then(|t| t.checked_byte_len());
            let strip_align_header = raw_len >= 4
                && expected_ty_bytes.is_some_and(|exp| raw_len == exp.saturating_add(4));
            let payload_len = if strip_align_header {
                raw_len - 4
            } else {
                raw_len
            };
            let remaining = module.tensor_store.remaining_bytes();
            if payload_len > remaining {
                return Err(self.budget_err(
                    val_sp,
                    format!(
                        "TensorStore memory budget exceeded while parsing resource `{res_key}`: \
                         requested {payload_len} bytes with {} bytes used (limit: {} bytes)",
                        module.tensor_store.materialized_bytes(),
                        module.tensor_store.max_bytes()
                    ),
                ));
            }
            let payload_hex = if strip_align_header {
                let (header_hex, rest_hex) = hex_bytes.split_at(8);
                if header_hex
                    .iter()
                    .any(|&b| HEX_NIBBLE_LUT[b as usize] == HEX_INVALID)
                {
                    return Err(self.syntax_err(
                        val_sp,
                        format!("Invalid hex literal in `dialect_resources` for `{res_key}`"),
                    ));
                }
                rest_hex
            } else {
                hex_bytes
            };
            decode_hex_bytes(payload_hex).ok_or_else(|| {
                self.syntax_err(
                    val_sp,
                    format!("Invalid hex literal in `dialect_resources` for `{res_key}`"),
                )
            })?
        } else {
            let remaining = module.tensor_store.remaining_bytes();
            if raw_val.len() > remaining {
                return Err(self.budget_err(
                    val_sp,
                    format!(
                        "TensorStore memory budget exceeded while parsing resource `{res_key}`: \
                         requested {} bytes with {} bytes used (limit: {} bytes)",
                        raw_val.len(),
                        module.tensor_store.materialized_bytes(),
                        module.tensor_store.max_bytes()
                    ),
                ));
            }
            raw_val.as_bytes().to_vec()
        };

        let ty =
            ref_ty.unwrap_or_else(|| TensorType::static_shape(&[bytes.len() as i64], DType::U8));
        module
            .tensor_store
            .try_insert(TensorEntry {
                name: res_key,
                ty,
                backing: TensorBacking::InMemory(bytes),
            })
            .map_err(|e| self.budget_err(val_sp, e.to_string()))?;
        Ok(())
    }

    fn skip_metadata_value(&mut self, depth: usize) -> Result<(), ParseError> {
        if depth > MAX_TYPE_ATTR_DEPTH {
            let sp = self.span();
            return Err(self.syntax_err(
                sp,
                format!("Metadata nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"),
            ));
        }
        let sp = self.span();
        match &self.cur().kind {
            TokenKind::LBrace => {
                self.bump();
                while !self.matches(&TokenKind::RBrace) {
                    if self.at_eof() {
                        return Err(self.syntax_err(sp, "Unclosed `{` in file metadata"));
                    }
                    let _ = self.parse_metadata_key("key in file metadata dictionary")?;
                    self.expect(&TokenKind::Colon, "`:` in file metadata dictionary")?;
                    self.skip_metadata_value(depth + 1)?;
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace, "`}` closing file metadata dictionary")?;
                Ok(())
            }
            TokenKind::LBracket => {
                self.bump();
                while !self.matches(&TokenKind::RBracket) {
                    if self.at_eof() {
                        return Err(self.syntax_err(sp, "Unclosed `[` in file metadata list"));
                    }
                    self.skip_metadata_value(depth + 1)?;
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket, "`]` closing file metadata list")?;
                Ok(())
            }
            TokenKind::StringLit(_) | TokenKind::Number(_) | TokenKind::BareId(_) => {
                self.bump();
                Ok(())
            }
            TokenKind::Minus | TokenKind::Plus => {
                self.bump();
                if matches!(self.cur().kind, TokenKind::Number(_)) {
                    self.bump();
                    Ok(())
                } else {
                    Err(self.syntax_err(sp, "Expected number after sign in file metadata"))
                }
            }
            _ => Err(self.syntax_err(
                sp,
                format!(
                    "Unexpected token `{}` in file metadata value",
                    self.cur().slice(self.src)
                ),
            )),
        }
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
        let (effective_depth, node_count, byte_cost) = attr_metrics(&attr);
        self.attr_aliases.insert(
            alias,
            AttrAliasEntry {
                attr,
                effective_depth,
                node_count,
                byte_cost,
            },
        );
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
        let fn_sp = self.expect(&TokenKind::BareId("func.func"), "`func.func`")?;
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

        let mut fn_loc = self
            .try_parse_trailing_loc()?
            .unwrap_or_else(|| self.default_loc(fn_sp));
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
            OpDesc {
                attributes: attrs,
                regions,
                location: fn_loc,
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );
        Ok(())
    }

    fn parse_operation(
        &mut self,
        module: &mut Module,
        block: BlockId,
        depth: usize,
    ) -> Result<(), ParseError> {
        let op_start_sp = self.span();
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
            return self.parse_generic_op(module, block, lhs_names, op_start_sp, depth);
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
            return self.parse_return_op(module, block, op_name, op_start_sp);
        }

        let op_name = OpName::parse(op_str);
        if op_name.dialect == "func" && op_name.name == "call" {
            return self.parse_func_call_op(module, block, lhs_names, op_start_sp);
        }
        if op_name.dialect == "stablehlo" && op_name.name == "constant" {
            return self.parse_constant_op(module, block, lhs_names, op_start_sp);
        }
        if op_name.dialect == "stablehlo"
            && op_name.name == "reduce"
            && self.matches(&TokenKind::LParen)
        {
            return self.parse_reduce_like_short_op(
                module,
                block,
                lhs_names,
                "reduce",
                true,
                op_start_sp,
                depth,
            );
        }
        if op_name.dialect == "stablehlo"
            && op_name.name == "reduce_window"
            && self.matches(&TokenKind::LParen)
        {
            return self.parse_reduce_like_short_op(
                module,
                block,
                lhs_names,
                "reduce_window",
                false,
                op_start_sp,
                depth,
            );
        }
        if op_name.dialect == "stablehlo"
            && op_name.name == "convolution"
            && self.matches(&TokenKind::LParen)
        {
            return self.parse_convolution_op(module, block, lhs_names, op_start_sp);
        }
        if op_name.dialect == "stablehlo" && op_name.name == "slice" {
            return self.parse_slice_op(module, block, lhs_names, op_start_sp);
        }
        if op_name.dialect == "stablehlo" && op_name.name == "pad" {
            return self.parse_pad_op(module, block, lhs_names, op_start_sp);
        }
        if op_name.dialect == "stablehlo" && op_name.name == "gather" {
            return self.parse_gather_op(module, block, lhs_names, op_start_sp);
        }

        self.parse_custom_op(module, block, lhs_names, op_name, op_start_sp, depth)
    }

    fn parse_return_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        op_name: OpName,
        op_start_sp: Span,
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
        let loc = self
            .try_parse_trailing_loc()?
            .unwrap_or_else(|| self.default_loc(op_start_sp));
        module.add_operation(
            block,
            OpDesc {
                operands,
                location: loc,
                ..OpDesc::new(op_name)
            },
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
        op_start_sp: Span,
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
        attrs.insert("callee".to_string(), Attribute::SymbolRef(callee));
        self.finalize_op_tail(
            module,
            block,
            lhs_names,
            OpName::new("func", "call"),
            operands,
            attrs,
            Vec::new(),
            op_start_sp,
            OpTailOptions {
                colon_context: "`:` type signature in `func.call`",
                region_depth: None,
                is_custom: true,
                omit_empty_terminator_results: false,
            },
        )
    }

    fn parse_constant_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_start_sp: Span,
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
        let loc = self
            .try_parse_trailing_loc()?
            .unwrap_or_else(|| self.default_loc(op_start_sp));
        let tensor_ty = ty
            .as_tensor()
            .cloned()
            .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32));

        let val_attr = match parsed_lit {
            ConstLit::Dense(inner) => {
                let num_elems_opt = tensor_ty
                    .num_elements()
                    .and_then(|n| usize::try_from(n).ok());
                let num_elems = num_elems_opt.unwrap_or(1);
                if num_elems <= MAX_INLINE_DENSE_ELEMENTS {
                    if let Some(val) = parse_splat_f32_literal(inner) {
                        if self.eager_inline_dense {
                            let res_key = alloc_const_store_key(&lhs_names, &module.tensor_store);
                            module
                                .tensor_store
                                .try_insert(TensorEntry::from_splat_f32(
                                    res_key,
                                    tensor_ty.clone(),
                                    val,
                                ))
                                .map_err(|e| self.budget_err(lit_sp, e.to_string()))?;
                        }
                    } else {
                        let is_static = tensor_ty.shape.iter().all(|d| matches!(d, Dim::Static(_)));
                        let used_bytes = module
                            .tensor_store
                            .materialized_bytes()
                            .saturating_add(self.deferred_dense_bytes);
                        let max_bytes = module.tensor_store.max_bytes();
                        let requested_bytes = if is_static {
                            match tensor_ty.checked_byte_len() {
                                Some(bytes) => {
                                    let fits = used_bytes
                                        .checked_add(bytes)
                                        .is_some_and(|total| total <= max_bytes);
                                    if !fits {
                                        let res_key =
                                            alloc_const_store_key(&lhs_names, &module.tensor_store);
                                        return Err(self.budget_err(
                                            lit_sp,
                                            format!(
                                                "TensorStore memory budget exceeded while parsing \
                                                 `{res_key}`: requested {bytes} bytes with \
                                                 {used_bytes} bytes used (limit: {max_bytes} bytes)"
                                            ),
                                        ));
                                    }
                                    Some(bytes)
                                }
                                None => {
                                    let res_key =
                                        alloc_const_store_key(&lhs_names, &module.tensor_store);
                                    return Err(self.budget_err(
                                        lit_sp,
                                        format!(
                                            "TensorStore memory budget exceeded while parsing \
                                             `{res_key}`: tensor byte size overflows usize \
                                             (limit: {max_bytes} bytes)"
                                        ),
                                    ));
                                }
                            }
                        } else {
                            None
                        };

                        if self.eager_inline_dense {
                            let res_key = alloc_const_store_key(&lhs_names, &module.tensor_store);
                            let remaining_bytes = max_bytes.saturating_sub(used_bytes);
                            let max_budget_elems = remaining_bytes / size_of::<f32>();
                            match parse_dense_f32_within_budget(
                                inner,
                                &tensor_ty.dtype,
                                num_elems,
                                max_budget_elems,
                            ) {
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
                                Ok(None) => {
                                    if let Some(bytes) = requested_bytes {
                                        self.deferred_dense_bytes =
                                            self.deferred_dense_bytes.saturating_add(bytes);
                                    }
                                }
                                Err(attempted_elems) => {
                                    let actual_bytes =
                                        attempted_elems.saturating_mul(size_of::<f32>());
                                    return Err(self.budget_err(
                                        lit_sp,
                                        format!(
                                            "TensorStore memory budget exceeded while parsing \
                                             `{res_key}`: requested at least {actual_bytes} bytes \
                                             with {used_bytes} bytes used \
                                             (limit: {max_bytes} bytes)"
                                        ),
                                    ));
                                }
                            }
                        } else if let Some(bytes) = requested_bytes {
                            self.deferred_dense_bytes =
                                self.deferred_dense_bytes.saturating_add(bytes);
                        }
                    }
                }
                Attribute::DenseElements {
                    ty: tensor_ty,
                    raw_literal: std::sync::Arc::from(inner),
                }
            }
            ConstLit::Resource(key) => {
                self.resource_ref_types
                    .insert(key.clone(), tensor_ty.clone());
                Attribute::TensorRef { key, ty: tensor_ty }
            }
            ConstLit::Attr(attr) => attr,
        };

        let mut attrs = IndexMap::new();
        attrs.insert("value".to_string(), val_attr);
        let res_name = lhs_names.into_iter().next();
        let op_id = module.add_operation(
            block,
            OpDesc {
                result_types: vec![(res_name.clone(), ty)],
                attributes: attrs,
                location: loc,
                ..OpDesc::new(OpName::new("stablehlo", "constant"))
            },
        );
        if let Some(name) = res_name {
            self.ssa_scope.define(name, module.ops[op_id].results[0]);
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn parse_reduce_like_short_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_name: &str,
        parse_across_dimensions: bool,
        op_start_sp: Span,
        depth: usize,
    ) -> Result<(), ParseError> {
        let open_sp = self.expect(&TokenKind::LParen, &format!("`(` in `stablehlo.{op_name}`"))?;
        let in_sp = self.span();
        let in_name = match self.cur().kind {
            TokenKind::PercentId(s) => {
                self.bump();
                s
            }
            _ => {
                return Err(
                    self.syntax_err(in_sp, format!("Expected `%input` in `stablehlo.{op_name}`"))
                );
            }
        };
        let in_val = self.lookup_ssa(in_name, in_sp)?;
        self.expect(
            &TokenKind::BareId("init"),
            &format!("`init` in `stablehlo.{op_name}`"),
        )?;
        self.expect(
            &TokenKind::Colon,
            &format!("`:` after `init` in `stablehlo.{op_name}`"),
        )?;
        let init_sp = self.span();
        let init_name = match self.cur().kind {
            TokenKind::PercentId(s) => {
                self.bump();
                s
            }
            _ => {
                return Err(self.syntax_err(
                    init_sp,
                    format!("Expected `%init` in `stablehlo.{op_name}`"),
                ));
            }
        };
        let init_val = self.lookup_ssa(init_name, init_sp)?;
        if !self.eat(&TokenKind::RParen) {
            return Err(self.syntax_err(open_sp, format!("Unclosed `(` in `stablehlo.{op_name}`")));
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
            if parse_across_dimensions {
                self.expect(
                    &TokenKind::BareId("across"),
                    &format!("`across` in `stablehlo.{op_name}`"),
                )?;
                self.expect(
                    &TokenKind::BareId("dimensions"),
                    &format!("`dimensions` in `stablehlo.{op_name}`"),
                )?;
                self.expect(&TokenKind::Equal, "`=` after `dimensions`")?;
                let dims = self.parse_int_list()?;
                attrs.insert("dimensions".to_string(), Attribute::DenseIntArray(dims));
            }
        }

        if self.matches(&TokenKind::LBrace) {
            for (k, v) in self.parse_attr_dict_inner(0)? {
                attrs.insert(k, v);
            }
        }

        let mut operands = SmallVec::new();
        operands.push(in_val);
        operands.push(init_val);
        let colon_context = format!("`:` type signature in `stablehlo.{op_name}`");
        self.finalize_op_tail(
            module,
            block,
            lhs_names,
            OpName::new("stablehlo", op_name),
            operands,
            attrs,
            Vec::new(),
            op_start_sp,
            OpTailOptions {
                colon_context: &colon_context,
                region_depth: Some(depth),
                is_custom: true,
                omit_empty_terminator_results: false,
            },
        )
    }

    fn parse_generic_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_start_sp: Span,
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

        let mut successors = Vec::new();
        if self.matches(&TokenKind::LBracket) {
            let open_sp = self.bump().span;
            while !self.matches(&TokenKind::RBracket) {
                if self.at_eof() {
                    return Err(
                        self.syntax_err(open_sp, "Unclosed `[` in generic op successor list")
                    );
                }
                let s_sp = self.span();
                match self.cur().kind {
                    TokenKind::CaretId(label) => {
                        successors.push(label.to_string());
                        self.bump();
                    }
                    _ => {
                        return Err(self.syntax_err(
                            s_sp,
                            format!(
                                "Expected successor block label `^bb...`, found `{}`",
                                self.cur().slice(self.src)
                            ),
                        ));
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(
                &TokenKind::RBracket,
                "`]` closing generic op successor list",
            )?;
        }

        let mut attrs = IndexMap::new();
        let mut parsed_properties = false;
        if self.matches(&TokenKind::LAngle)
            && self.peek(1).is_some_and(|t| t.kind == TokenKind::LBrace)
        {
            let open_sp = self.bump().span;
            let props = self.parse_attr_dict_inner(0)?;
            if !self.eat(&TokenKind::RAngle) {
                return Err(self.syntax_err(open_sp, "Unclosed `<{...}>` properties dictionary"));
            }
            for (k, v) in props {
                attrs.insert(k, v);
            }
            parsed_properties = true;
        }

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

        if !parsed_properties
            && self.matches(&TokenKind::LAngle)
            && self.peek(1).is_some_and(|t| t.kind == TokenKind::LBrace)
        {
            let open_sp = self.bump().span;
            let props = self.parse_attr_dict_inner(0)?;
            if !self.eat(&TokenKind::RAngle) {
                return Err(self.syntax_err(open_sp, "Unclosed `<{...}>` properties dictionary"));
            }
            for (k, v) in props {
                attrs.insert(k, v);
            }
        }

        if self.matches(&TokenKind::LBrace) {
            for (k, v) in self.parse_attr_dict_inner(0)? {
                attrs.insert(k, v);
            }
        }

        if !successors.is_empty() {
            attrs.insert(
                "successors".to_string(),
                Attribute::Array(successors.into_iter().map(Attribute::String).collect()),
            );
        }
        normalize_generic_stablehlo_attrs(&op_name, &mut attrs);

        self.finalize_op_tail(
            module,
            block,
            lhs_names,
            op_name,
            operands,
            attrs,
            regions,
            op_start_sp,
            OpTailOptions {
                colon_context: "`:` type signature in generic op",
                region_depth: Some(depth),
                is_custom: false,
                omit_empty_terminator_results: false,
            },
        )
    }

    fn parse_custom_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_name: OpName,
        op_start_sp: Span,
        depth: usize,
    ) -> Result<(), ParseError> {
        let mut operands = SmallVec::new();
        let mut attrs = IndexMap::new();

        self.parse_attr_clauses_until_colon(&mut attrs, |parser, attrs, sp| {
            match parser.cur().kind {
                TokenKind::PercentId(ssa) => {
                    parser.bump();
                    operands.push(parser.lookup_ssa(ssa, sp)?);
                }
                TokenKind::BareId("dims") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `dims`")?;
                    let nums = parser.parse_int_list()?;
                    let key = if op_name.name == "transpose" {
                        "permutation"
                    } else {
                        "broadcast_dimensions"
                    };
                    attrs.insert(key.to_string(), Attribute::DenseIntArray(nums));
                }
                TokenKind::BareId(kw @ ("dimension" | "dim")) => {
                    let _ = kw;
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `dimension`/`dim`")?;
                    let val = parser.parse_signed_i64()?;
                    // Only consume `: <scalar_dtype>` (e.g. `: i64`) when followed by `,`, `{`,
                    // or another `:` (preserving `: tensor<...>` as the operation's type!).
                    if parser.matches(&TokenKind::Colon)
                        && let Some(next_tok) = parser.peek(1)
                        && matches!(
                            next_tok.kind,
                            TokenKind::BareId(s) if try_parse_dtype(s).is_some()
                        )
                        && parser.peek(2).is_some_and(|t2| {
                            matches!(
                                t2.kind,
                                TokenKind::Comma | TokenKind::LBrace | TokenKind::Colon
                            )
                        })
                    {
                        parser.bump();
                        parser.bump();
                    }
                    let key = if op_name.name == "concatenate" {
                        "dimension"
                    } else {
                        "iota_dimension"
                    };
                    attrs.insert(key.to_string(), Attribute::Int(val));
                }
                TokenKind::BareId("contracting_dims") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `contracting_dims`")?;
                    let l_dims = parser.parse_int_list()?;
                    parser.expect(&TokenKind::BareId("x"), "`x` between contracting dims")?;
                    let r_dims = parser.parse_int_list()?;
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
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `batching_dims`")?;
                    let l_dims = parser.parse_int_list()?;
                    parser.expect(&TokenKind::BareId("x"), "`x` between batching dims")?;
                    let r_dims = parser.parse_int_list()?;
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
                TokenKind::BareId("precision")
                    if matches!(op_name.name.as_str(), "dot_general" | "convolution") =>
                {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `precision`")?;
                    let precisions = parser.parse_bare_id_list("precision")?;
                    attrs.insert(
                        "precision_config".to_string(),
                        Attribute::Array(precisions.into_iter().map(Attribute::String).collect()),
                    );
                }
                TokenKind::BareId(dir @ ("EQ" | "NE" | "LT" | "LE" | "GT" | "GE"))
                    if op_name.name == "compare" =>
                {
                    attrs.insert(
                        "comparison_direction".to_string(),
                        Attribute::String(dir.to_string()),
                    );
                    parser.bump();
                }
                TokenKind::BareId(
                    cmp_ty @ ("FLOAT" | "SIGNED" | "UNSIGNED" | "TOTALORDER" | "NOTYPE"),
                ) if op_name.name == "compare" => {
                    attrs.insert(
                        "comparison_type".to_string(),
                        Attribute::String(cmp_ty.to_string()),
                    );
                    parser.bump();
                }
                _ => {
                    return Err(parser.syntax_err(
                        sp,
                        format!(
                            "Unexpected token `{}` before `:` in `{op_name}`",
                            parser.cur().slice(parser.src)
                        ),
                    ));
                }
            }
            Ok(())
        })?;

        let colon_context = format!("`:` type signature in operation `{op_name}`");
        self.finalize_op_tail(
            module,
            block,
            lhs_names,
            op_name,
            operands,
            attrs,
            Vec::new(),
            op_start_sp,
            OpTailOptions {
                colon_context: &colon_context,
                region_depth: Some(depth),
                is_custom: true,
                omit_empty_terminator_results: true,
            },
        )
    }

    fn parse_attr_clauses_until_colon<F>(
        &mut self,
        attrs: &mut IndexMap<String, Attribute>,
        mut parse_clause: F,
    ) -> Result<(), ParseError>
    where
        F: FnMut(&mut Self, &mut IndexMap<String, Attribute>, Span) -> Result<(), ParseError>,
    {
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
                _ => parse_clause(self, attrs, sp)?,
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn finalize_op_tail(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_name: OpName,
        operands: SmallVec<[ValueId; 4]>,
        attrs: IndexMap<String, Attribute>,
        mut regions: Vec<RegionId>,
        op_start_sp: Span,
        options: OpTailOptions<'_>,
    ) -> Result<(), ParseError> {
        self.expect(&TokenKind::Colon, options.colon_context)?;
        let parsed_ty = self.parse_type_inner(0)?;
        let mut loc = self
            .try_parse_trailing_loc()?
            .unwrap_or_else(|| self.default_loc(op_start_sp));

        if let Some(depth) = options.region_depth {
            while self.matches(&TokenKind::LBrace) {
                regions.push(self.parse_region(module, None, false, depth + 1)?);
            }
            if let Some(post_loc) = self.try_parse_trailing_loc()? {
                loc = post_loc;
            }
        }

        let is_terminator_op = matches!(op_name.name.as_str(), "return" | "yield");
        let named_results: Vec<(Option<String>, Type)> =
            if options.omit_empty_terminator_results && lhs_names.is_empty() && is_terminator_op {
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
            OpDesc {
                name: op_name,
                operands,
                result_types: named_results,
                attributes: attrs,
                regions,
                custom_syntax: options.is_custom,
                location: loc,
            },
        );
        self.bind_results(module, op_id, lhs_names);
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn finalize_simple_custom_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_name: OpName,
        operands: SmallVec<[ValueId; 4]>,
        attrs: IndexMap<String, Attribute>,
        op_start_sp: Span,
    ) -> Result<(), ParseError> {
        let colon_context = format!("`:` type signature in operation `{op_name}`");
        self.finalize_op_tail(
            module,
            block,
            lhs_names,
            op_name,
            operands,
            attrs,
            Vec::new(),
            op_start_sp,
            OpTailOptions {
                colon_context: &colon_context,
                region_depth: None,
                is_custom: true,
                omit_empty_terminator_results: false,
            },
        )
    }

    fn parse_ssa_operand(&mut self, what: &str) -> Result<ValueId, ParseError> {
        let sp = self.span();
        match self.cur().kind {
            TokenKind::PercentId(name) => {
                self.bump();
                self.lookup_ssa(name, sp)
            }
            _ => Err(self.syntax_err(
                sp,
                format!(
                    "Expected `%ssa` operand in {what}, found `{}`",
                    self.cur().slice(self.src)
                ),
            )),
        }
    }

    fn eat_optional_scalar_type_suffix(&mut self) {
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
    }

    fn parse_int_list_or_array_attr(&mut self) -> Result<Vec<i64>, ParseError> {
        if matches!(self.cur().kind, TokenKind::BareId("array"))
            && self.peek(1).is_some_and(|t| t.kind == TokenKind::LAngle)
        {
            let sp = self.span();
            match self.parse_attribute_value_inner(0)? {
                Attribute::DenseIntArray(vals) => Ok(vals),
                other => {
                    Err(self.syntax_err(sp, format!("Expected `array<i64: ...>`, found `{other}`")))
                }
            }
        } else {
            self.parse_int_list()
        }
    }

    fn parse_bare_id_list(&mut self, what: &str) -> Result<Vec<String>, ParseError> {
        let open_sp = self.expect(&TokenKind::LBracket, &format!("`[` starting {what} list"))?;
        let mut out = Vec::new();
        while !self.matches(&TokenKind::RBracket) {
            if self.at_eof() {
                return Err(self.syntax_err(open_sp, format!("Unclosed `[` in {what} list")));
            }
            let sp = self.span();
            match self.cur().kind {
                TokenKind::BareId(id) => {
                    out.push(id.to_string());
                    self.bump();
                }
                _ => {
                    return Err(self.syntax_err(
                        sp,
                        format!(
                            "Expected identifier in {what} list, found `{}`",
                            self.cur().slice(self.src)
                        ),
                    ));
                }
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, &format!("`]` closing {what} list"))?;
        Ok(out)
    }

    fn parse_conv_dim_spec(&mut self) -> Result<String, ParseError> {
        let open_sp = self.expect(&TokenKind::LBracket, "`[` in `dim_numbers`")?;
        let mut parts = Vec::new();
        while !self.matches(&TokenKind::RBracket) {
            if self.at_eof() {
                return Err(self.syntax_err(open_sp, "Unclosed `[` in `dim_numbers`"));
            }
            let sp = self.span();
            match self.cur().kind {
                TokenKind::BareId(id @ ("b" | "f" | "i" | "o")) => {
                    parts.push(id.to_string());
                    self.bump();
                }
                TokenKind::Number(n) => {
                    parts.push(n.to_string());
                    self.bump();
                }
                TokenKind::Question => {
                    parts.push("?".to_string());
                    self.bump();
                }
                _ => {
                    return Err(self.syntax_err(
                        sp,
                        format!(
                            "Expected dimension specifier in `dim_numbers`, found `{}`",
                            self.cur().slice(self.src)
                        ),
                    ));
                }
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]` closing `dim_numbers` list")?;
        Ok(format!("[{}]", parts.join(", ")))
    }

    fn parse_convolution_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_start_sp: Span,
    ) -> Result<(), ParseError> {
        let operands = self.parse_operand_list("`stablehlo.convolution`")?;
        let mut attrs = IndexMap::new();

        self.parse_attr_clauses_until_colon(&mut attrs, |parser, attrs, sp| {
            match parser.cur().kind {
                TokenKind::BareId("dim_numbers") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `dim_numbers`")?;
                    let lhs = parser.parse_conv_dim_spec()?;
                    parser.expect(&TokenKind::BareId("x"), "`x` in `dim_numbers`")?;
                    let rhs = parser.parse_conv_dim_spec()?;
                    parser.expect(&TokenKind::Arrow, "`->` in `dim_numbers`")?;
                    let out = parser.parse_conv_dim_spec()?;
                    attrs.insert(
                        "dimension_numbers".to_string(),
                        Attribute::String(format!("{lhs}x{rhs}->{out}")),
                    );
                }
                TokenKind::BareId("window") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `window`")?;
                    let win_map = parser.parse_attr_dict_inner(0)?;
                    for (k, v) in win_map {
                        match k.as_str() {
                            "stride" => {
                                attrs.insert("window_strides".to_string(), v);
                            }
                            "pad" => {
                                let flat = flatten_2d_int_attr(v);
                                attrs.insert("padding".to_string(), flat);
                            }
                            "lhs_dilate" => {
                                attrs.insert("lhs_dilation".to_string(), v);
                            }
                            "rhs_dilate" => {
                                attrs.insert("rhs_dilation".to_string(), v);
                            }
                            "reverse" => {
                                attrs.insert("window_reversal".to_string(), v);
                            }
                            _ => {
                                attrs.insert(k, v);
                            }
                        }
                    }
                }
                TokenKind::BareId(kw @ ("batch_group_count" | "feature_group_count")) => {
                    let key = kw.to_string();
                    parser.bump();
                    parser.expect(&TokenKind::Equal, &format!("`=` after `{key}`"))?;
                    let val = parser.parse_signed_i64()?;
                    parser.eat_optional_scalar_type_suffix();
                    attrs.insert(key, Attribute::Int(val));
                }
                TokenKind::BareId("precision") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `precision`")?;
                    let precisions = parser.parse_bare_id_list("precision")?;
                    attrs.insert(
                        "precision_config".to_string(),
                        Attribute::Array(precisions.into_iter().map(Attribute::String).collect()),
                    );
                }
                _ => {
                    return Err(parser.syntax_err(
                        sp,
                        format!(
                            "Unexpected token `{}` in `stablehlo.convolution`",
                            parser.cur().slice(parser.src)
                        ),
                    ));
                }
            }
            Ok(())
        })?;

        self.finalize_simple_custom_op(
            module,
            block,
            lhs_names,
            OpName::new("stablehlo", "convolution"),
            operands,
            attrs,
            op_start_sp,
        )
    }

    fn parse_slice_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_start_sp: Span,
    ) -> Result<(), ParseError> {
        let mut operands = SmallVec::new();
        operands.push(self.parse_ssa_operand("`stablehlo.slice`")?);
        let mut attrs = IndexMap::new();

        if self.matches(&TokenKind::LBracket) {
            let open_sp = self.bump().span;
            let mut starts = Vec::new();
            let mut limits = Vec::new();
            let mut strides = Vec::new();
            while !self.matches(&TokenKind::RBracket) {
                if self.at_eof() {
                    return Err(
                        self.syntax_err(open_sp, "Unclosed `[` in `stablehlo.slice` ranges")
                    );
                }
                let start = self.parse_signed_i64()?;
                self.expect(&TokenKind::Colon, "`:` between slice start and limit")?;
                let limit = self.parse_signed_i64()?;
                let stride = if self.eat(&TokenKind::Colon) {
                    self.parse_signed_i64()?
                } else {
                    1
                };
                starts.push(start);
                limits.push(limit);
                strides.push(stride);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]` closing `stablehlo.slice` ranges")?;
            attrs.insert(
                "start_indices".to_string(),
                Attribute::DenseIntArray(starts),
            );
            attrs.insert(
                "limit_indices".to_string(),
                Attribute::DenseIntArray(limits),
            );
            attrs.insert("strides".to_string(), Attribute::DenseIntArray(strides));
        }

        if self.matches(&TokenKind::LBrace) {
            for (k, v) in self.parse_attr_dict_inner(0)? {
                attrs.insert(k, v);
            }
        }

        self.finalize_simple_custom_op(
            module,
            block,
            lhs_names,
            OpName::new("stablehlo", "slice"),
            operands,
            attrs,
            op_start_sp,
        )
    }

    fn parse_pad_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_start_sp: Span,
    ) -> Result<(), ParseError> {
        let mut operands = SmallVec::new();
        operands.push(self.parse_ssa_operand("`stablehlo.pad`")?);
        self.expect(&TokenKind::Comma, "`,` between operands in `stablehlo.pad`")?;
        operands.push(self.parse_ssa_operand("`stablehlo.pad`")?);
        let mut attrs = IndexMap::new();

        self.parse_attr_clauses_until_colon(&mut attrs, |parser, attrs, sp| {
            match parser.cur().kind {
                TokenKind::BareId("low") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `low` in `stablehlo.pad`")?;
                    let vals = parser.parse_int_list()?;
                    attrs.insert(
                        "edge_padding_low".to_string(),
                        Attribute::DenseIntArray(vals),
                    );
                }
                TokenKind::BareId("high") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `high` in `stablehlo.pad`")?;
                    let vals = parser.parse_int_list()?;
                    attrs.insert(
                        "edge_padding_high".to_string(),
                        Attribute::DenseIntArray(vals),
                    );
                }
                TokenKind::BareId("interior") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `interior` in `stablehlo.pad`")?;
                    let vals = parser.parse_int_list()?;
                    attrs.insert(
                        "interior_padding".to_string(),
                        Attribute::DenseIntArray(vals),
                    );
                }
                _ => {
                    return Err(parser.syntax_err(
                        sp,
                        format!(
                            "Unexpected token `{}` in `stablehlo.pad`",
                            parser.cur().slice(parser.src)
                        ),
                    ));
                }
            }
            Ok(())
        })?;

        self.finalize_simple_custom_op(
            module,
            block,
            lhs_names,
            OpName::new("stablehlo", "pad"),
            operands,
            attrs,
            op_start_sp,
        )
    }

    fn parse_gather_op(
        &mut self,
        module: &mut Module,
        block: BlockId,
        lhs_names: Vec<String>,
        op_start_sp: Span,
    ) -> Result<(), ParseError> {
        let operands = if self.matches(&TokenKind::LParen) {
            self.parse_operand_list("`stablehlo.gather`")?
        } else {
            let mut ops = SmallVec::new();
            ops.push(self.parse_ssa_operand("`stablehlo.gather`")?);
            self.expect(
                &TokenKind::Comma,
                "`,` between operands in `stablehlo.gather`",
            )?;
            ops.push(self.parse_ssa_operand("`stablehlo.gather`")?);
            ops
        };
        let mut attrs = IndexMap::new();

        self.parse_attr_clauses_until_colon(&mut attrs, |parser, attrs, sp| {
            match parser.cur().kind {
                TokenKind::BareId(
                    kw @ ("offset_dims"
                    | "collapsed_slice_dims"
                    | "operand_batching_dims"
                    | "start_indices_batching_dims"
                    | "start_index_map"
                    | "slice_sizes"),
                ) => {
                    let key = kw.to_string();
                    parser.bump();
                    parser.expect(&TokenKind::Equal, &format!("`=` after `{key}`"))?;
                    let vals = parser.parse_int_list_or_array_attr()?;
                    attrs.insert(key, Attribute::DenseIntArray(vals));
                }
                TokenKind::BareId("index_vector_dim") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `index_vector_dim`")?;
                    let val = parser.parse_signed_i64()?;
                    parser.eat_optional_scalar_type_suffix();
                    attrs.insert("index_vector_dim".to_string(), Attribute::Int(val));
                }
                TokenKind::BareId("indices_are_sorted") => {
                    parser.bump();
                    parser.expect(&TokenKind::Equal, "`=` after `indices_are_sorted`")?;
                    let b_sp = parser.span();
                    let val = match parser.cur().kind {
                        TokenKind::BareId("true") => {
                            parser.bump();
                            true
                        }
                        TokenKind::BareId("false") => {
                            parser.bump();
                            false
                        }
                        _ => {
                            return Err(parser.syntax_err(
                                b_sp,
                                format!(
                                    "Expected boolean after `indices_are_sorted =`, found `{}`",
                                    parser.cur().slice(parser.src)
                                ),
                            ));
                        }
                    };
                    attrs.insert("indices_are_sorted".to_string(), Attribute::Bool(val));
                }
                _ => {
                    return Err(parser.syntax_err(
                        sp,
                        format!(
                            "Unexpected token `{}` in `stablehlo.gather`",
                            parser.cur().slice(parser.src)
                        ),
                    ));
                }
            }
            Ok(())
        })?;

        self.finalize_simple_custom_op(
            module,
            block,
            lhs_names,
            OpName::new("stablehlo", "gather"),
            operands,
            attrs,
            op_start_sp,
        )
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
                self.charge_attr_bytes(k_sp, key.len())?;
                self.parse_attribute_value_inner(depth + 1)?
            } else {
                self.charge_attr_nodes(k_sp, 1)?;
                self.charge_attr_bytes(k_sp, key.len())?;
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
                self.charge_attr_nodes(sp, 1)?;
                Ok(Attribute::Bool(true))
            }
            TokenKind::BareId("false") => {
                self.bump();
                self.charge_attr_nodes(sp, 1)?;
                Ok(Attribute::Bool(false))
            }
            TokenKind::StringLit(s) => {
                let v = s.clone();
                self.bump();
                self.charge_attr_nodes(sp, 1)?;
                self.charge_attr_bytes(sp, v.len())?;
                Ok(Attribute::String(v))
            }
            TokenKind::AtId(s) => {
                let v = s.clone();
                self.bump();
                self.charge_attr_nodes(sp, 1)?;
                self.charge_attr_bytes(sp, v.len())?;
                Ok(Attribute::SymbolRef(v))
            }
            TokenKind::HashId(alias) => {
                let alias_name = (*alias).to_string();
                let start = sp.start;
                self.bump();
                if self.matches(&TokenKind::LAngle) {
                    let _ = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                    let end = self.tokens[self.pos.saturating_sub(1)].span.end;
                    let opaque = self.src[start..end].to_string();
                    self.charge_attr_nodes(sp, 1)?;
                    self.charge_attr_bytes(sp, opaque.len())?;
                    return Ok(Attribute::Opaque(opaque));
                }
                if let Some((effective_depth, node_count, byte_cost)) = self
                    .attr_aliases
                    .get(&alias_name)
                    .map(|entry| (entry.effective_depth, entry.node_count, entry.byte_cost))
                {
                    if depth.saturating_add(effective_depth) > MAX_TYPE_ATTR_DEPTH {
                        return Err(self.syntax_err(
                            sp,
                            format!(
                                "Attribute nesting depth exceeds limit ({MAX_TYPE_ATTR_DEPTH})"
                            ),
                        ));
                    }
                    self.charge_attr_nodes(sp, node_count)?;
                    self.charge_attr_bytes(sp, byte_cost)?;
                    if let Some(entry) = self.attr_aliases.get(&alias_name) {
                        return Ok(entry.attr.clone());
                    }
                }
                let opaque = format!("#{alias_name}");
                self.charge_attr_nodes(sp, 1)?;
                self.charge_attr_bytes(sp, opaque.len())?;
                Ok(Attribute::Opaque(opaque))
            }
            TokenKind::BareId("array")
                if self.peek(1).is_some_and(|t| t.kind == TokenKind::LAngle) =>
            {
                self.bump();
                let inner = self.slice_balanced(&TokenKind::LAngle, &TokenKind::RAngle, "<")?;
                if let Some(rest) = inner.strip_prefix("i64:") {
                    let nums: Vec<i64> = rest
                        .split(',')
                        .filter_map(|x| x.trim().parse::<i64>().ok())
                        .collect();
                    self.charge_attr_nodes(sp, 1usize.saturating_add(nums.len()))?;
                    self.charge_attr_bytes(sp, nums.len().saturating_mul(size_of::<i64>()))?;
                    Ok(Attribute::DenseIntArray(nums))
                } else if let Some(rest) = inner.strip_prefix("f64:") {
                    let nums: Vec<f64> = rest
                        .split(',')
                        .filter_map(|x| x.trim().parse::<f64>().ok())
                        .collect();
                    self.charge_attr_nodes(sp, 1usize.saturating_add(nums.len()))?;
                    self.charge_attr_bytes(sp, nums.len().saturating_mul(size_of::<f64>()))?;
                    Ok(Attribute::DenseF64Array(nums))
                } else {
                    let opaque = format!("array<{inner}>");
                    self.charge_attr_nodes(sp, 1)?;
                    self.charge_attr_bytes(sp, opaque.len())?;
                    Ok(Attribute::Opaque(opaque))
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
                self.charge_attr_nodes(sp, 1)?;
                self.charge_attr_bytes(sp, key.len())?;
                self.resource_ref_types.insert(key.to_string(), ty.clone());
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
                self.charge_attr_nodes(sp, 1)?;
                self.charge_attr_bytes(sp, inner.len())?;
                Ok(Attribute::DenseElements {
                    ty,
                    raw_literal: std::sync::Arc::from(inner),
                })
            }
            TokenKind::LBrace => {
                self.charge_attr_nodes(sp, 1)?;
                Ok(Attribute::Dictionary(
                    self.parse_attr_dict_inner(depth + 1)?,
                ))
            }
            TokenKind::LBracket => {
                let open_sp = self.span();
                self.bump();
                self.charge_attr_nodes(open_sp, 1)?;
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
                self.charge_attr_nodes(sp, 1)?;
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
                    let opaque = format!("{num_text} : {ty_tok}");
                    self.charge_attr_bytes(sp, opaque.len())?;
                    return Ok(Attribute::Opaque(opaque));
                }
                let _ = raw_start;
                if is_int_lit && let Ok(i) = num_text.parse::<i64>() {
                    Ok(Attribute::Int(i))
                } else if let Ok(f) = num_text.parse::<f64>() {
                    Ok(Attribute::Float(f))
                } else {
                    self.charge_attr_bytes(sp, num_text.len())?;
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
                let opaque = self.src[start..end].to_string();
                self.charge_attr_nodes(sp, 1)?;
                self.charge_attr_bytes(sp, opaque.len())?;
                Ok(Attribute::Opaque(opaque))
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

const HEX_INVALID: u8 = 0xff;

const HEX_NIBBLE_LUT: [u8; 256] = {
    let mut table = [HEX_INVALID; 256];
    let mut b = b'0';
    while b <= b'9' {
        table[b as usize] = b - b'0';
        b += 1;
    }
    let mut b = b'a';
    while b <= b'f' {
        table[b as usize] = b - b'a' + 10;
        b += 1;
    }
    let mut b = b'A';
    while b <= b'F' {
        table[b as usize] = b - b'A' + 10;
        b += 1;
    }
    table
};

fn decode_hex_bytes(hex: &[u8]) -> Option<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return None;
    }
    const DECODE_CHUNK_BYTES: usize = 4096;
    let mut out = Vec::with_capacity(hex.len() / 2);
    let mut buf = [0u8; DECODE_CHUNK_BYTES];
    for chunk in hex.chunks(DECODE_CHUNK_BYTES * 2) {
        let out_len = chunk.len() / 2;
        let mut invalid = 0u8;
        for (&[h, l], dst) in chunk
            .as_chunks::<2>()
            .0
            .iter()
            .zip(buf[..out_len].iter_mut())
        {
            let hi = HEX_NIBBLE_LUT[h as usize];
            let lo = HEX_NIBBLE_LUT[l as usize];
            invalid |= hi | lo;
            *dst = (hi << 4) | lo;
        }
        if (invalid & 0xf0) != 0 {
            return None;
        }
        out.extend_from_slice(&buf[..out_len]);
    }
    Some(out)
}

fn flatten_2d_int_attr(attr: Attribute) -> Attribute {
    match attr {
        Attribute::Array(rows) if rows.iter().all(|r| r.as_int_slice().is_some()) => {
            let mut flat = Vec::new();
            for row in rows {
                if let Some(vals) = row.as_int_slice() {
                    flat.extend_from_slice(vals);
                }
            }
            Attribute::DenseIntArray(flat)
        }
        other => other,
    }
}

fn extract_stablehlo_angle_enum(raw: &str, kind: &str) -> Option<String> {
    let inner = raw.strip_prefix("#stablehlo<")?.strip_suffix('>')?.trim();
    let val = inner.strip_prefix(kind)?.trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

fn extract_bracket_int_field(body: &str, field: &str) -> Option<Vec<i64>> {
    let idx = body.find(field)?;
    let rest = body[idx + field.len()..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let rest = rest.strip_prefix('[')?;
    let end = rest.find(']')?;
    let inner = rest[..end].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut vals = Vec::new();
    for part in inner.split(',') {
        vals.push(part.trim().parse::<i64>().ok()?);
    }
    Some(vals)
}

fn normalize_generic_stablehlo_attrs(op_name: &OpName, attrs: &mut IndexMap<String, Attribute>) {
    if op_name.dialect != "stablehlo" {
        return;
    }
    if op_name.name == "compare" {
        if let Some(Attribute::Opaque(raw)) = attrs.get("comparison_direction")
            && let Some(dir) = extract_stablehlo_angle_enum(raw, "comparison_direction")
        {
            attrs.insert("comparison_direction".to_string(), Attribute::String(dir));
        }
        let cmp_ty = attrs
            .get("compare_type")
            .or_else(|| attrs.get("comparison_type"))
            .and_then(|a| match a {
                Attribute::Opaque(raw) => extract_stablehlo_angle_enum(raw, "comparison_type"),
                _ => None,
            });
        if let Some(ty) = cmp_ty {
            attrs.insert("comparison_type".to_string(), Attribute::String(ty));
        }
    } else if op_name.name == "dot_general"
        && let Some(Attribute::Opaque(raw)) = attrs.get("dot_dimension_numbers").cloned()
        && let Some(inner) = raw
            .strip_prefix("#stablehlo.dot<")
            .and_then(|s| s.strip_suffix('>'))
    {
        for field in [
            "lhs_batching_dimensions",
            "rhs_batching_dimensions",
            "lhs_contracting_dimensions",
            "rhs_contracting_dimensions",
        ] {
            if !attrs.contains_key(field)
                && let Some(vals) = extract_bracket_int_field(inner, field)
            {
                attrs.insert(field.to_string(), Attribute::DenseIntArray(vals));
            }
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
        if shape.len() >= TensorType::MAX_TENSOR_RANK {
            return Err(ParseError::Syntax {
                line: span.line,
                col: span.col,
                span,
                message: format!(
                    "Tensor rank exceeds MAX_TENSOR_RANK ({}) in `tensor<{full_type}>`",
                    TensorType::MAX_TENSOR_RANK
                ),
            });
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
        "ui4" => Some(DType::U4),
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

fn alloc_const_store_key(lhs_names: &[String], tensor_store: &TensorStore) -> String {
    let base_key = lhs_names
        .first()
        .cloned()
        .unwrap_or_else(|| format!("const_{}", tensor_store.len()));
    if tensor_store.get(&base_key).is_some() {
        format!("{}_{}", base_key, tensor_store.len())
    } else {
        base_key
    }
}

fn parse_dense_f32_within_budget(
    raw_literal: &str,
    dtype: &DType,
    num_elems: usize,
    max_budget_elems: usize,
) -> Result<Option<ParsedDenseF32>, usize> {
    if !matches!(dtype, DType::F32) {
        return Ok(None);
    }
    if let Some(val) = parse_splat_f32_literal(raw_literal) {
        return Ok(Some(ParsedDenseF32::Splat(val)));
    }
    let trimmed = raw_literal.trim();
    if !trimmed.starts_with('[') {
        return Ok(None);
    }
    let cap = max_budget_elems
        .min(MAX_INLINE_DENSE_ELEMENTS)
        .min(num_elems);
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

/// Parse an MLIR text string into a CastForge `Module`, attaching [`Location::FileLineCol`]
/// locations (adjusted by 0-based `line_offset`) from operation token spans whenever an operation
/// has no explicit `loc(...)`.
pub fn parse_mlir_with_source_locations(
    input: &str,
    file: &str,
    line_offset: usize,
) -> Result<Module, ParseError> {
    let mut parser = MlirParser::new();
    parser.parse_module_with_source_locations(input, file, line_offset)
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
                ..PrintOptions::default()
            },
        );
        let m2 = parse_mlir(&printed1).expect("reparse printed generic form");
        let printed2 = print_mlir_with_options(
            &m2,
            PrintOptions {
                generic_form: true,
                print_locations: false,
                ..PrintOptions::default()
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
        use std::fmt::Write as _;

        // 12 repeated 64 MiB splats (scalar and bracketed) must store lazily with 0 heap bytes.
        let mut splat_mlir =
            String::from("module @splat_many {\n  func.func @main() -> tensor<16777216xf32> {\n");
        for i in 0..12 {
            let lit = if i % 2 == 0 { "0.0" } else { "[1.5]" };
            let _ = writeln!(
                splat_mlir,
                "    %c{i} = stablehlo.constant dense<{lit}> : tensor<16777216xf32>"
            );
        }
        splat_mlir.push_str("    func.return %c0 : tensor<16777216xf32>\n  }\n}\n");

        // Default deferred parser keeps inline splats out of tensor_store (0 heap bytes).
        let deferred_splats = parse_mlir(&splat_mlir).expect("parse 12 large splats deferred");
        assert!(deferred_splats.tensor_store.is_empty());
        assert_eq!(deferred_splats.tensor_store.materialized_bytes(), 0);

        // Eager mode stores all 12 repeated 64 MiB splats lazily with 0 heap bytes.
        let module = MlirParser::new()
            .with_eager_inline_dense(true)
            .parse_module(&splat_mlir)
            .expect("parse 12 large splats lazily");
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
        assert_eq!(parsed_ok.tensor_store.materialized_bytes(), 0);
        assert!(parsed_ok.tensor_store.is_empty());

        let mut parser_eager_ok =
            MlirParser::with_max_tensor_store_bytes(32).with_eager_inline_dense(true);
        assert!(parser_eager_ok.eager_inline_dense());
        let parsed_eager_ok = parser_eager_ok
            .parse_module(dense_ok)
            .expect("32 bytes fits in 32-byte budget under eager mode");
        assert_eq!(parsed_eager_ok.tensor_store.materialized_bytes(), 32);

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

        let mut parser_eager_over =
            MlirParser::with_max_tensor_store_bytes(32).with_eager_inline_dense(true);
        let eager_err = parser_eager_over
            .parse_module(dense_over)
            .expect_err("48 bytes must exceed 32-byte budget under eager mode");
        assert!(matches!(eager_err, ParseError::MemoryBudgetExceeded { .. }));
    }

    #[test]
    fn test_default_parser_defers_inline_dense_and_preserves_roundtrip() {
        let src = concat!(
            "module @deferred_dense {\n",
            "  func.func @main() -> tensor<2x2xf32> {\n",
            "    %w = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>\n",
            "    %idx = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi32>\n",
            "    func.return %w : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(src).expect("parse deferred inline dense constants");
        assert!(
            module.tensor_store.is_empty(),
            "default parser must not insert unreferenced dense vectors into tensor_store"
        );
        assert_eq!(module.tensor_store.materialized_bytes(), 0);

        let fn_id = module.functions()[0];
        let blk = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let w_op = &module.ops[module.blocks[blk].ops[0]];
        assert!(matches!(
            w_op.attributes.get("value"),
            Some(Attribute::DenseElements { raw_literal, .. })
                if raw_literal.as_ref() == "[[1.0, 2.0], [3.0, 4.0]]"
        ));

        let printed = print_mlir(&module);
        let reparsed = parse_mlir(&printed).expect("reparse printed module");
        assert_eq!(printed, print_mlir(&reparsed));

        // Eager mode materializes only F32 dense constants and skips non-F32 dtypes.
        let mut eager_parser = MlirParser::new().with_eager_inline_dense(true);
        let eager_mod = eager_parser
            .parse_module(src)
            .expect("parse inline dense constants eagerly");
        assert_eq!(
            eager_mod
                .tensor_store
                .get("w")
                .and_then(|e| e.as_f32_slice()),
            Some(&[1.0, 2.0, 3.0, 4.0][..])
        );
        assert!(eager_mod.tensor_store.get("idx").is_none());

        // Non-F32 dense constants still enforce max_tensor_store_bytes in both modes.
        let i32_over = concat!(
            "module @i32_cap {\n",
            "  func.func @main() -> tensor<4xi32> {\n",
            "    %a = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi32>\n",
            "    func.return %a : tensor<4xi32>\n",
            "  }\n",
            "}\n",
        );
        let mut tight = MlirParser::with_max_tensor_store_bytes(8);
        assert!(matches!(
            tight.parse_module(i32_over),
            Err(ParseError::MemoryBudgetExceeded { .. })
        ));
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
    fn test_stablehlo_pretty_syntax_parity_and_classification() {
        use crate::{DotDimensionNumbers, StableHloOp, verify_module_stablehlo_shapes};

        let src = concat!(
            "module @parity {\n",
            "  func.func @main(\n",
            "    %a: tensor<1x4x8xf32>,\n",
            "    %b: tensor<1x8x16xf32>,\n",
            "    %img: tensor<1x8x8x3xf32>,\n",
            "    %flt: tensor<3x3x3x16xf32>,\n",
            "    %pad_val: tensor<f32>,\n",
            "    %tbl: tensor<8x4xf32>,\n",
            "    %idx: tensor<2x1xi32>\n",
            "  ) -> tensor<2x4xf32> {\n",
            "    %dot = stablehlo.dot_general %a, %b,\n",
            "      batching_dims = [0] x [0],\n",
            "      contracting_dims = [2] x [1],\n",
            "      precision = [DEFAULT, HIGH]\n",
            "      : (tensor<1x4x8xf32>, tensor<1x8x16xf32>) -> tensor<1x4x16xf32>\n",
            "    %cmp = stablehlo.compare GT, %a, %a, FLOAT\n",
            "      : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<1x4x8xi1>\n",
            "    %conv = stablehlo.convolution(%img, %flt)\n",
            "      dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],\n",
            "      window = {stride = [1, 1], pad = [[1, 1], [1, 1]],\n",
            "                lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]}\n",
            "      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}\n",
            "      : (tensor<1x8x8x3xf32>, tensor<3x3x3x16xf32>) -> tensor<1x8x8x16xf32>\n",
            "    %sl = stablehlo.slice %tbl [0:4:2, 1:4]\n",
            "      : (tensor<8x4xf32>) -> tensor<2x3xf32>\n",
            "    %pd = stablehlo.pad %tbl, %pad_val,\n",
            "      low = [1, 2], high = [1, 2], interior = [0, 0]\n",
            "      : (tensor<8x4xf32>, tensor<f32>) -> tensor<10x8xf32>\n",
            "    %g = stablehlo.gather %tbl, %idx,\n",
            "      offset_dims = [1],\n",
            "      collapsed_slice_dims = [0],\n",
            "      start_index_map = [0],\n",
            "      index_vector_dim = 1,\n",
            "      slice_sizes = array<i64: 1, 4>\n",
            "      : (tensor<8x4xf32>, tensor<2x1xi32>) -> tensor<2x4xf32>\n",
            "    func.return %g : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );

        let module = parse_mlir(src).expect("parse all StableHLO pretty-printed ops");
        module
            .verify_strict()
            .expect("parsed StableHLO module verifies cleanly");
        assert!(verify_module_stablehlo_shapes(&module).is_empty());

        let fn_id = module.functions()[0];
        let blk = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let ops = &module.blocks[blk].ops;

        // 1. dot_general with precision
        let dot_op = &module.ops[ops[0]];
        assert_eq!(
            dot_op.attributes.get("precision_config"),
            Some(&Attribute::Array(vec![
                Attribute::String("DEFAULT".to_string()),
                Attribute::String("HIGH".to_string()),
            ]))
        );
        assert!(matches!(
            StableHloOp::from_op(dot_op),
            Some(StableHloOp::DotGeneral {
                dimension_numbers: DotDimensionNumbers {
                    lhs_batching_dimensions,
                    rhs_batching_dimensions,
                    lhs_contracting_dimensions,
                    rhs_contracting_dimensions,
                },
                ..
            }) if lhs_batching_dimensions == [0]
                && rhs_batching_dimensions == [0]
                && lhs_contracting_dimensions == [2]
                && rhs_contracting_dimensions == [1]
        ));

        // 2. compare with FLOAT comparison_type
        let cmp_op = &module.ops[ops[1]];
        assert_eq!(
            cmp_op.attributes.get("comparison_type"),
            Some(&Attribute::String("FLOAT".to_string()))
        );
        assert!(matches!(
            StableHloOp::from_op(cmp_op),
            Some(StableHloOp::Compare { direction, .. }) if direction == "GT"
        ));

        // 3. convolution with dim_numbers, window, and group counts
        let conv_op = &module.ops[ops[2]];
        assert_eq!(
            conv_op.attributes.get("window_strides"),
            Some(&Attribute::DenseIntArray(vec![1, 1]))
        );
        assert_eq!(
            conv_op.attributes.get("padding"),
            Some(&Attribute::DenseIntArray(vec![1, 1, 1, 1]))
        );
        assert_eq!(
            conv_op.attributes.get("feature_group_count"),
            Some(&Attribute::Int(1))
        );
        assert_eq!(
            conv_op.attributes.get("batch_group_count"),
            Some(&Attribute::Int(1))
        );
        assert!(matches!(
            StableHloOp::from_op(conv_op),
            Some(StableHloOp::Convolution { .. })
        ));

        // 4. slice with [start:limit[:stride]]
        let sl_op = &module.ops[ops[3]];
        assert!(matches!(
            StableHloOp::from_op(sl_op),
            Some(StableHloOp::Slice {
                start_indices,
                limit_indices,
                strides,
                ..
            }) if start_indices == [0, 1] && limit_indices == [4, 4] && strides == [2, 1]
        ));

        // 5. pad with low/high/interior
        let pd_op = &module.ops[ops[4]];
        assert!(matches!(
            StableHloOp::from_op(pd_op),
            Some(StableHloOp::Pad {
                edge_padding_low,
                edge_padding_high,
                interior_padding,
                ..
            }) if edge_padding_low == [1, 2]
                && edge_padding_high == [1, 2]
                && interior_padding == [0, 0]
        ));

        // 6. gather with offset_dims, collapsed_slice_dims, start_index_map, index_vector_dim,
        //    and slice_sizes
        let g_op = &module.ops[ops[5]];
        assert_eq!(
            g_op.attributes.get("offset_dims"),
            Some(&Attribute::DenseIntArray(vec![1]))
        );
        assert_eq!(
            g_op.attributes.get("collapsed_slice_dims"),
            Some(&Attribute::DenseIntArray(vec![0]))
        );
        assert_eq!(
            g_op.attributes.get("start_index_map"),
            Some(&Attribute::DenseIntArray(vec![0]))
        );
        assert_eq!(
            g_op.attributes.get("index_vector_dim"),
            Some(&Attribute::Int(1))
        );
        assert!(matches!(
            StableHloOp::from_op(g_op),
            Some(StableHloOp::Gather { slice_sizes, .. }) if slice_sizes == [1, 4]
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

    #[test]
    fn test_mlir17_generic_properties_successors_and_dialect_resources() {
        use crate::{DotDimensionNumbers, StableHloOp};

        let src = concat!(
            "module @mlir17 {\n",
            "  func.func @main(\n",
            "    %cond: i1,\n",
            "    %x: tensor<2xf32>,\n",
            "    %a: tensor<1x2x4xf32>,\n",
            "    %b: tensor<1x4x3xf32>\n",
            "  ) -> tensor<2xf32> {\n",
            "  ^bb0:\n",
            "    %w = stablehlo.constant dense_resource<weight_0> : tensor<2xf32>\n",
            "    %cmp = \"stablehlo.compare\"(%x, %w) <{\n",
            "      comparison_direction = #stablehlo<comparison_direction LT>,\n",
            "      compare_type = #stablehlo<comparison_type TOTALORDER>\n",
            "    }> {discardable = true} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>\n",
            "    %dot = \"stablehlo.dot_general\"(%a, %b) <{\n",
            "      dot_dimension_numbers = #stablehlo.dot<\n",
            "        lhs_batching_dimensions = [0],\n",
            "        rhs_batching_dimensions = [0],\n",
            "        lhs_contracting_dimensions = [2],\n",
            "        rhs_contracting_dimensions = [1]\n",
            "      >\n",
            "    }> : (tensor<1x2x4xf32>, tensor<1x4x3xf32>) -> tensor<1x2x3xf32>\n",
            "    \"cf.cond_br\"(%cond) [^bb1, ^bb2] <{\n",
            "      operandSegmentSizes = array<i32: 1, 0, 0>\n",
            "    }> : (i1) -> ()\n",
            "  ^bb1:\n",
            "    func.return %x : tensor<2xf32>\n",
            "  ^bb2:\n",
            "    func.return %w : tensor<2xf32>\n",
            "  }\n",
            "}\n",
            "{-#\n",
            "  dialect_resources: {\n",
            "    builtin: {\n",
            "      weight_0: \"0x080000000000803F00000040\"\n",
            "    }\n",
            "  }\n",
            "#-}\n",
        );

        let module = parse_mlir(src).expect("parse MLIR 17+ generic properties and resources");
        let fn_id = module.functions()[0];
        let bb0 = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let ops = &module.blocks[bb0].ops;

        // Constant dense_resource resolved in TensorStore with 4-byte alignment header stripped
        let entry = module
            .tensor_store
            .get("weight_0")
            .expect("dialect_resources entry stored in TensorStore");
        let vals = entry.to_f32_vec().expect("decode weight_0 f32 values");
        assert_eq!(vals, vec![1.0, 2.0]);

        // Generic compare with <{...}> properties merged with {discardable = true}
        let cmp_op = &module.ops[ops[1]];
        assert_eq!(
            cmp_op.attributes.get("discardable"),
            Some(&Attribute::Bool(true))
        );
        assert_eq!(
            cmp_op.attributes.get("comparison_type"),
            Some(&Attribute::String("TOTALORDER".to_string()))
        );
        assert!(matches!(
            StableHloOp::from_op(cmp_op),
            Some(StableHloOp::Compare { direction, .. }) if direction == "LT"
        ));

        // Generic dot_general with <{dot_dimension_numbers = #stablehlo.dot<...>}>
        let dot_op = &module.ops[ops[2]];
        assert!(matches!(
            StableHloOp::from_op(dot_op),
            Some(StableHloOp::DotGeneral {
                dimension_numbers: DotDimensionNumbers {
                    lhs_batching_dimensions,
                    rhs_batching_dimensions,
                    lhs_contracting_dimensions,
                    rhs_contracting_dimensions,
                },
                ..
            }) if lhs_batching_dimensions == [0]
                && rhs_batching_dimensions == [0]
                && lhs_contracting_dimensions == [2]
                && rhs_contracting_dimensions == [1]
        ));

        // Generic cf.cond_br with [^bb1, ^bb2] successors and <{...}> properties
        let br_op = &module.ops[ops[3]];
        assert_eq!(
            br_op.attributes.get("successors"),
            Some(&Attribute::Array(vec![
                Attribute::String("bb1".to_string()),
                Attribute::String("bb2".to_string()),
            ]))
        );
        assert!(br_op.attributes.contains_key("operandSegmentSizes"));

        // Resource budget enforcement
        let mut tiny_parser = MlirParser::with_max_tensor_store_bytes(4);
        let budget_err = tiny_parser
            .parse_module(src)
            .expect_err("8-byte dialect_resources payload must exceed 4-byte budget");
        assert!(matches!(
            budget_err,
            ParseError::MemoryBudgetExceeded { .. }
        ));
    }

    #[test]
    fn test_malformed_stablehlo_and_mlir17_constructs_report_accurate_spans() {
        let cases: &[(&str, usize)] = &[
            // Unclosed file metadata `{-#`
            ("module @m {}\n{-# dialect_resources: { builtin: {} }", 2),
            // Odd-length hex in dialect_resources
            (
                "module @m {}\n{-# dialect_resources: { builtin: { w: \"0x123\" } } #-}",
                2,
            ),
            // Unclosed generic properties `<{...}`
            (
                "module @m {\n  func.func @f(%x: tensor<4xf32>) {\n    \
                 \"stablehlo.tanh\"(%x) <{k = 1} : (tensor<4xf32>) -> tensor<4xf32>\n  }\n}",
                3,
            ),
            // Invalid successor label in generic op
            (
                "module @m {\n  func.func @f(%x: i1) {\n    \
                 \"cf.br\"(%x) [bb1] : (i1) -> ()\n  }\n}",
                3,
            ),
            // Malformed dot_general precision list
            (
                "module @m {\n  func.func @f(%x: tensor<2x2xf32>) {\n    \
                 %y = stablehlo.dot_general %x, %x, precision = [123] \
                 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>\n  }\n}",
                3,
            ),
            // Invalid compare type
            (
                "module @m {\n  func.func @f(%x: tensor<2xf32>) {\n    \
                 %y = stablehlo.compare GT, %x, %x, BOGUS \
                 : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>\n  }\n}",
                3,
            ),
            // Malformed convolution dim_numbers missing `->`
            (
                "module @m {\n  func.func @f(%x: tensor<1x4x4x1xf32>) {\n    \
                 %y = stablehlo.convolution(%x, %x) dim_numbers = [b, 0, 1, f]x[0, 1, i, o] \
                 : (tensor<1x4x4x1xf32>, tensor<1x4x4x1xf32>) -> tensor<1x4x4x1xf32>\n  }\n}",
                3,
            ),
            // Malformed slice range missing `:`
            (
                "module @m {\n  func.func @f(%x: tensor<4xf32>) {\n    \
                 %y = stablehlo.slice %x [0] : (tensor<4xf32>) -> tensor<2xf32>\n  }\n}",
                3,
            ),
            // Malformed pad missing `=` after `low`
            (
                "module @m {\n  func.func @f(%x: tensor<4xf32>, %p: tensor<f32>) {\n    \
                 %y = stablehlo.pad %x, %p, low [1] \
                 : (tensor<4xf32>, tensor<f32>) -> tensor<5xf32>\n  }\n}",
                3,
            ),
            // Malformed gather unknown keyword
            (
                "module @m {\n  func.func @f(%x: tensor<4xf32>, %i: tensor<1xi32>) {\n    \
                 %y = stablehlo.gather %x, %i, bad_kw = [1] \
                 : (tensor<4xf32>, tensor<1xi32>) -> tensor<1xf32>\n  }\n}",
                3,
            ),
        ];

        for &(src, expected_line) in cases {
            let err = parse_mlir(src).expect_err("malformed input must return ParseError::Syntax");
            let ok = matches!(
                err,
                ParseError::Syntax { line, col, .. } if line == expected_line && col >= 1
            );
            assert!(
                ok,
                "Expected Syntax error at line {expected_line}, got {err:?} for:\n{src}"
            );
        }
    }

    #[test]
    fn test_dialect_resources_rejects_non_ascii_bad_header_and_odd_hex() {
        let mk_src = |blob: &str| {
            format!(
                concat!(
                    "module @bad_res {{\n",
                    "  func.func @main() -> tensor<1xf32> {{\n",
                    "    %c = stablehlo.constant dense_resource<w> : tensor<1xf32>\n",
                    "    return %c : tensor<1xf32>\n",
                    "  }}\n",
                    "}}\n",
                    "{{-#\n",
                    "  dialect_resources: {{ builtin: {{ w: \"{blob}\" }} }}\n",
                    "#-}}\n",
                ),
                blob = blob
            )
        };
        // Non-ASCII UTF-8 straddling byte index 8 with total byte len == (4 + 4) * 2 = 16
        let non_ascii = "0xaaaaaaaé000803f";
        assert_eq!(non_ascii.len() - 2, 16);
        assert!(!non_ascii[2..].is_char_boundary(8));
        assert!(matches!(
            parse_mlir(&mk_src(non_ascii)),
            Err(ParseError::Syntax { .. })
        ));
        // Invalid non-hex chars in the 4-byte alignment header
        assert!(matches!(
            parse_mlir(&mk_src("0xZZZZZZZZ0000803f")),
            Err(ParseError::Syntax { .. })
        ));
        // Odd-length valid hex
        assert!(matches!(
            parse_mlir(&mk_src("0x0000803")),
            Err(ParseError::Syntax { .. })
        ));
        // Invalid hex character in payload (after valid 4-byte alignment header and without header)
        assert!(matches!(
            parse_mlir(&mk_src("0x040000000000803G")),
            Err(ParseError::Syntax { message, .. })
                if message.contains("Invalid hex literal")
        ));
        assert!(matches!(
            parse_mlir(&mk_src("0X0000803g")),
            Err(ParseError::Syntax { message, .. })
                if message.contains("Invalid hex literal")
        ));

        // Valid 4-byte alignment header is stripped to exact 4-byte payload and fits 4-byte budget.
        let valid_with_header = mk_src("0x040000000000803F");
        let mut exact_budget_parser = MlirParser::with_max_tensor_store_bytes(4);
        let parsed = exact_budget_parser
            .parse_module(&valid_with_header)
            .expect("4-byte payload after stripped alignment header fits 4-byte budget");
        let w = parsed.tensor_store.get("w").expect("w present");
        assert_eq!(
            w.backing,
            TensorBacking::InMemory(vec![0x00, 0x00, 0x80, 0x3f])
        );

        // Budget exhaustion fires before decoding oversized payload.
        let mut tiny_budget_parser = MlirParser::with_max_tensor_store_bytes(3);
        let budget_err = tiny_budget_parser
            .parse_module(&valid_with_header)
            .expect_err("4-byte payload must exceed 3-byte budget");
        assert!(matches!(
            budget_err,
            ParseError::MemoryBudgetExceeded { .. }
        ));

        // Odd-length hex still reports Syntax error before MemoryBudgetExceeded.
        let odd_err = tiny_budget_parser
            .parse_module(&mk_src("0x0000803"))
            .expect_err("odd-length hex must fail with Syntax");
        assert!(matches!(
            odd_err,
            ParseError::Syntax { message, .. }
                if message.contains("Odd-length hex blob")
        ));
    }

    #[test]
    fn test_parse_mlir_enforces_max_tensor_rank() {
        let at_limit_dims = vec!["1"; TensorType::MAX_TENSOR_RANK].join("x");
        let ok_src = format!(
            "module @ok {{\n  func.func @main(%x: tensor<{at_limit_dims}xf32>) -> \
             tensor<{at_limit_dims}xf32> {{\n    func.return %x : tensor<{at_limit_dims}xf32>\n  \
             }}\n}}\n"
        );
        parse_mlir(&ok_src).expect("tensor at MAX_TENSOR_RANK must parse");

        let over_limit_dims = vec!["1"; TensorType::MAX_TENSOR_RANK + 1].join("x");
        let bad_src = format!(
            "module @bad {{\n  func.func @main(%x: tensor<{over_limit_dims}xf32>) -> \
             tensor<{over_limit_dims}xf32> {{\n    func.return %x : \
             tensor<{over_limit_dims}xf32>\n  }}\n}}\n"
        );
        let err = parse_mlir(&bad_src).expect_err("rank exceeding MAX_TENSOR_RANK must fail");
        assert!(
            matches!(err, ParseError::Syntax { ref message, .. }
                if message.contains("MAX_TENSOR_RANK")),
            "unexpected error: {err:?}"
        );

        let over_limit_dyn = vec!["?"; TensorType::MAX_TENSOR_RANK + 1].join("x");
        let bad_dyn_src = format!(
            "module @bad_dyn {{\n  func.func @main(%x: tensor<{over_limit_dyn}xf32>) -> \
             tensor<{over_limit_dyn}xf32> {{\n    func.return %x : \
             tensor<{over_limit_dyn}xf32>\n  }}\n}}\n"
        );
        let dyn_err =
            parse_mlir(&bad_dyn_src).expect_err("dynamic rank exceeding MAX_TENSOR_RANK must fail");
        assert!(
            matches!(dyn_err, ParseError::Syntax { ref message, .. }
                if message.contains("MAX_TENSOR_RANK")),
            "unexpected error: {dyn_err:?}"
        );
    }

    #[test]
    fn test_attr_alias_array_dag_exceeds_node_budget() {
        let mut lines = vec!["#a0 = [0, 0]".to_string()];
        for i in 1..20 {
            lines.push(format!("#a{i} = [#a{}, #a{}]", i - 1, i - 1));
        }
        lines.push("module {}".to_string());
        let src = lines.join("\n");

        let err = parse_mlir(&src).expect_err("20-level array alias DAG must exceed node budget");
        assert!(
            matches!(err, ParseError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got {err:?}"
        );
    }

    #[test]
    fn test_attr_alias_dict_dag_exceeds_node_budget() {
        let mut lines = vec!["#d0 = {a = 0, b = 0}".to_string()];
        for i in 1..20 {
            lines.push(format!("#d{i} = {{a = #d{}, b = #d{}}}", i - 1, i - 1));
        }
        lines.push("module {}".to_string());
        let src = lines.join("\n");

        let err = parse_mlir(&src).expect_err("20-level dict alias DAG must exceed node budget");
        assert!(
            matches!(err, ParseError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got {err:?}"
        );
    }

    #[test]
    fn test_attr_alias_linear_chain_exceeds_depth_limit() {
        let mut lines = vec!["#a0 = [0]".to_string()];
        for i in 1..=65 {
            lines.push(format!("#a{i} = [#a{}]", i - 1));
        }
        lines.push("module {}".to_string());
        let src = lines.join("\n");

        let err = parse_mlir(&src).expect_err("65-level alias chain must exceed depth limit");
        assert!(
            matches!(
                err,
                ParseError::Syntax { ref message, .. }
                    if message.contains("Attribute nesting depth exceeds limit")
            ),
            "expected depth Syntax error, got {err:?}"
        );
    }

    #[test]
    fn test_attr_alias_repeated_op_refs_charge_shared_budget() {
        // Build a valid ~4095-node alias (#a10), then reference it repeatedly in an op dict.
        let mut lines = vec!["#a0 = [0, 0]".to_string()];
        for i in 1..=10 {
            lines.push(format!("#a{i} = [#a{}, #a{}]", i - 1, i - 1));
        }
        let mut entries = Vec::new();
        for i in 0..70 {
            entries.push(format!("k{i} = #a10"));
        }
        lines.push(format!(
            "module @m {{\n  func.func @f() attributes {{{}}} {{\n    return\n  }}\n}}",
            entries.join(", ")
        ));
        let src = lines.join("\n");

        let err =
            parse_mlir(&src).expect_err("repeated large alias references must exceed node budget");
        assert!(
            matches!(err, ParseError::MemoryBudgetExceeded { .. }),
            "expected MemoryBudgetExceeded, got {err:?}"
        );
    }

    #[test]
    fn test_attr_alias_string_byte_amplification_exceeds_byte_budget() {
        // 16 KiB string duplicated through a shallow binary DAG stays well under
        // MAX_PARSED_ATTR_NODES (262_144) but exceeds MAX_PARSED_ATTR_BYTES (64 MiB).
        let payload = "a".repeat(16 * 1024);
        let mut lines = vec![format!("#s0 = \"{payload}\"")];
        for i in 1..=12 {
            lines.push(format!("#s{i} = [#s{}, #s{}]", i - 1, i - 1));
        }
        lines.push("module {}".to_string());
        let src = lines.join("\n");

        let err = parse_mlir(&src).expect_err("string alias amplification must exceed byte budget");
        assert!(
            matches!(
                err,
                ParseError::MemoryBudgetExceeded { ref message, .. }
                    if message.contains("Attribute byte budget exceeded")
            ),
            "expected byte MemoryBudgetExceeded, got {err:?}"
        );
    }

    #[test]
    fn test_attr_alias_shallow_valid_aliases_parse_normally() {
        let src = concat!(
            "#a0 = [1, 2]\n",
            "#a1 = [#a0, #a0]\n",
            "#d0 = {x = 3, y = #a0}\n",
            "#d1 = {inner = #d0, arr = #a1}\n",
            "module @ok {\n",
            "  func.func @main() attributes {meta = #d1} {\n",
            "    return\n",
            "  }\n",
            "}\n",
        );

        let module = parse_mlir(src).expect("shallow valid aliases must parse");
        let fn_id = module.functions()[0];
        let meta = module.ops[fn_id]
            .attributes
            .get("meta")
            .expect("meta attribute present");
        let Attribute::Dictionary(top) = meta else {
            panic!("expected Dictionary for meta, got {meta:?}");
        };
        assert_eq!(
            top.get("arr"),
            Some(&Attribute::Array(vec![
                Attribute::DenseIntArray(vec![1, 2]),
                Attribute::DenseIntArray(vec![1, 2]),
            ]))
        );
        let Some(Attribute::Dictionary(inner)) = top.get("inner") else {
            panic!("expected inner Dictionary");
        };
        assert_eq!(inner.get("x"), Some(&Attribute::Int(3)));
        assert_eq!(inner.get("y"), Some(&Attribute::DenseIntArray(vec![1, 2])));
    }

    #[test]
    fn test_parse_mlir_with_source_locations_preserves_default_and_explicit_locs() {
        let src = concat!(
            "module @m {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.add %x, %x : tensor<4xf32>\n",
            "    %z = stablehlo.negate %y : tensor<4xf32> loc(\"explicit.mlir\":99:1)\n",
            "    return %z : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );

        let default_mod = parse_mlir(src).expect("default parse_mlir");
        let default_add = default_mod
            .live_ops()
            .into_iter()
            .map(|id| &default_mod.ops[id])
            .find(|op| op.name.name == "add")
            .expect("find add op");
        assert_eq!(default_add.location, Location::Unknown);

        let loc_mod = parse_mlir_with_source_locations(src, "test.mlir", 10)
            .expect("parse_mlir_with_source_locations");
        let loc_add = loc_mod
            .live_ops()
            .into_iter()
            .map(|id| &loc_mod.ops[id])
            .find(|op| op.name.name == "add")
            .expect("find add op");
        assert_eq!(
            loc_add.location,
            Location::FileLineCol {
                file: "test.mlir".to_string(),
                line: 13,
                col: 5,
            }
        );

        let loc_neg = loc_mod
            .live_ops()
            .into_iter()
            .map(|id| &loc_mod.ops[id])
            .find(|op| op.name.name == "negate")
            .expect("find negate op");
        assert_eq!(
            loc_neg.location,
            Location::FileLineCol {
                file: "explicit.mlir".to_string(),
                line: 99,
                col: 1,
            }
        );
    }

    #[test]
    fn test_reduce_and_reduce_window_short_syntax_regions_post_loc_and_errors() {
        let src = concat!(
            "module @red {\n",
            "  func.func @main(\n",
            "    %x: tensor<4x8xf32>,\n",
            "    %init: tensor<f32>\n",
            "  ) -> (tensor<4xf32>, tensor<2x4xf32>) {\n",
            "    %r = stablehlo.reduce(%x init: %init)\n",
            "      applies stablehlo.add across dimensions = [1]\n",
            "      {tag = \"sum\"}\n",
            "      : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32> loc(\"pre.mlir\":1:1) {\n",
            "      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n",
            "        %s = stablehlo.add %lhs, %rhs : tensor<f32>\n",
            "        stablehlo.return %s : tensor<f32>\n",
            "    } loc(\"post_reduce.mlir\":10:2)\n",
            "    %rw = stablehlo.reduce_window(%x init: %init)\n",
            "      applies stablehlo.maximum\n",
            "      {window_dimensions = array<i64: 2, 2>}\n",
            "      : (tensor<4x8xf32>, tensor<f32>) -> tensor<2x4xf32> {\n",
            "      ^bb0(%a: tensor<f32>, %b: tensor<f32>):\n",
            "        %m = stablehlo.maximum %a, %b : tensor<f32>\n",
            "        stablehlo.return %m : tensor<f32>\n",
            "    } loc(\"post_rw.mlir\":20:4)\n",
            "    return %r, %rw : tensor<4xf32>, tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );

        let module = parse_mlir(src).expect("parse reduce and reduce_window short forms");
        let fn_id = module.functions()[0];
        let blk = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let ops = &module.blocks[blk].ops;

        let red_op = &module.ops[ops[0]];
        assert_eq!(red_op.name, OpName::new("stablehlo", "reduce"));
        assert!(red_op.custom_syntax);
        assert_eq!(red_op.operands.len(), 2);
        assert_eq!(red_op.regions.len(), 1);
        assert_eq!(
            red_op.attributes.get("reducer"),
            Some(&Attribute::String("stablehlo.add".to_string()))
        );
        assert_eq!(
            red_op.attributes.get("dimensions"),
            Some(&Attribute::DenseIntArray(vec![1]))
        );
        assert_eq!(
            red_op.attributes.get("tag"),
            Some(&Attribute::String("sum".to_string()))
        );
        assert_eq!(
            red_op.location,
            Location::FileLineCol {
                file: "post_reduce.mlir".to_string(),
                line: 10,
                col: 2,
            }
        );

        let rw_op = &module.ops[ops[1]];
        assert_eq!(rw_op.name, OpName::new("stablehlo", "reduce_window"));
        assert!(rw_op.custom_syntax);
        assert_eq!(rw_op.operands.len(), 2);
        assert_eq!(rw_op.regions.len(), 1);
        assert_eq!(
            rw_op.attributes.get("reducer"),
            Some(&Attribute::String("stablehlo.maximum".to_string()))
        );
        assert!(!rw_op.attributes.contains_key("dimensions"));
        assert_eq!(
            rw_op.attributes.get("window_dimensions"),
            Some(&Attribute::DenseIntArray(vec![2, 2]))
        );
        assert_eq!(
            rw_op.location,
            Location::FileLineCol {
                file: "post_rw.mlir".to_string(),
                line: 20,
                col: 4,
            }
        );

        let bad_reduce = concat!(
            "module @bad_red {\n",
            "  func.func @main(%x: tensor<4xf32>, %init: tensor<f32>) {\n",
            "    %r = stablehlo.reduce(%x %init) : tensor<f32>\n",
            "    return\n",
            "  }\n",
            "}\n",
        );
        let err = parse_mlir(bad_reduce).expect_err("missing init in reduce must fail");
        assert!(
            matches!(
                err,
                ParseError::Syntax { ref message, .. }
                    if message.contains("`init` in `stablehlo.reduce`")
            ),
            "unexpected error: {err:?}"
        );

        let bad_rw = concat!(
            "module @bad_rw {\n",
            "  func.func @main(%x: tensor<4xf32>, %init: tensor<f32>) {\n",
            "    %r = stablehlo.reduce_window(%x init: %init) tensor<f32>\n",
            "    return\n",
            "  }\n",
            "}\n",
        );
        let rw_err = parse_mlir(bad_rw).expect_err("missing colon in reduce_window must fail");
        assert!(
            matches!(
                rw_err,
                ParseError::Syntax { ref message, .. }
                    if message.contains("`:` type signature in `stablehlo.reduce_window`")
            ),
            "unexpected error: {rw_err:?}"
        );
    }

    #[test]
    fn test_op_tail_func_call_generic_ops_and_terminator_results() {
        let src = concat!(
            "module @tails {\n",
            "  func.func @callee(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {\n",
            "    return %x, %x : tensor<4xf32>, tensor<4xf32>\n",
            "  }\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c0, %c1 = func.call @callee(%x) {hint = \"fast\"}\n",
            "      : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) loc(\"call.mlir\":7:3)\n",
            "    %g = \"custom.with_regions\"(%c0) ({\n",
            "      scf.yield %c0 : tensor<4xf32>\n",
            "    }) : (tensor<4xf32>) -> tensor<4xf32> {\n",
            "      \"custom.yield\"(%c1) : (tensor<4xf32>) -> tensor<4xf32>\n",
            "      custom.return %c1 : tensor<4xf32>\n",
            "    } loc(\"gen_post.mlir\":15:5)\n",
            "    %y = scf.yield %g : tensor<4xf32>\n",
            "    return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );

        let module = parse_mlir(src).expect("parse func.call, generic ops, and terminators");
        let main_id = module.functions()[1];
        let blk = module.regions[module.ops[main_id].regions[0]].blocks[0];
        let ops = &module.blocks[blk].ops;

        // 1. func.call
        let call_op = &module.ops[ops[0]];
        assert_eq!(call_op.name, OpName::new("func", "call"));
        assert!(call_op.custom_syntax);
        assert!(call_op.regions.is_empty());
        assert_eq!(call_op.results.len(), 2);
        assert_eq!(
            call_op.attributes.get("callee"),
            Some(&Attribute::SymbolRef("callee".to_string()))
        );
        assert_eq!(
            call_op.attributes.get("hint"),
            Some(&Attribute::String("fast".to_string()))
        );
        assert_eq!(
            call_op.location,
            Location::FileLineCol {
                file: "call.mlir".to_string(),
                line: 7,
                col: 3,
            }
        );

        // 2. generic op preserves pre-colon region, parses post-colon region, post-region loc,
        //    and sets custom_syntax = false
        let gen_op = &module.ops[ops[1]];
        assert_eq!(gen_op.name, OpName::new("custom", "with_regions"));
        assert!(!gen_op.custom_syntax);
        assert_eq!(gen_op.regions.len(), 2);
        assert_eq!(
            gen_op.location,
            Location::FileLineCol {
                file: "gen_post.mlir".to_string(),
                line: 15,
                col: 5,
            }
        );

        // Custom scf.yield without LHS omits results
        let r0_blk = module.regions[gen_op.regions[0]].blocks[0];
        let custom_yield = &module.ops[module.blocks[r0_blk].ops[0]];
        assert_eq!(custom_yield.name, OpName::new("scf", "yield"));
        assert!(custom_yield.custom_syntax);
        assert!(custom_yield.results.is_empty());

        // Generic "custom.yield" without LHS does NOT omit results
        let r1_blk = module.regions[gen_op.regions[1]].blocks[0];
        let generic_yield = &module.ops[module.blocks[r1_blk].ops[0]];
        assert_eq!(generic_yield.name, OpName::new("custom", "yield"));
        assert!(!generic_yield.custom_syntax);
        assert_eq!(generic_yield.results.len(), 1);

        // Custom dialect return without LHS omits results
        let custom_return = &module.ops[module.blocks[r1_blk].ops[1]];
        assert_eq!(custom_return.name, OpName::new("custom", "return"));
        assert!(custom_return.custom_syntax);
        assert!(custom_return.results.is_empty());

        // Custom scf.yield WITH LHS preserves its result
        let bound_yield = &module.ops[ops[2]];
        assert_eq!(bound_yield.name, OpName::new("scf", "yield"));
        assert_eq!(bound_yield.results.len(), 1);
    }

    #[test]
    fn test_attr_dict_merging_in_convolution_pad_and_gather() {
        let src = concat!(
            "module @attr_merge {\n",
            "  func.func @main(\n",
            "    %img: tensor<1x8x8x3xf32>,\n",
            "    %flt: tensor<3x3x3x16xf32>,\n",
            "    %pad_val: tensor<f32>,\n",
            "    %tbl: tensor<8x4xf32>,\n",
            "    %idx: tensor<2x1xi32>\n",
            "  ) -> tensor<2x4xf32> {\n",
            "    %conv = stablehlo.convolution(%img, %flt)\n",
            "      {custom_conv = \"before\"},\n",
            "      dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],\n",
            "      window = {stride = [1, 1], pad = [[1, 1], [1, 1]]},\n",
            "      batch_group_count = 1 : i64,\n",
            "      {feature_group_count = 1 : i64, custom_conv = \"after\"}\n",
            "      : (tensor<1x8x8x3xf32>, tensor<3x3x3x16xf32>) -> tensor<1x8x8x16xf32>\n",
            "    %pd = stablehlo.pad %tbl, %pad_val,\n",
            "      {pad_note = \"pre\"},\n",
            "      low = [1, 2], high = [1, 2], interior = [0, 0],\n",
            "      {pad_extra = 42 : i64}\n",
            "      : (tensor<8x4xf32>, tensor<f32>) -> tensor<10x8xf32>\n",
            "    %g = stablehlo.gather %tbl, %idx,\n",
            "      {gather_tag = \"v1\"},\n",
            "      offset_dims = [1],\n",
            "      collapsed_slice_dims = [0],\n",
            "      start_index_map = [0],\n",
            "      index_vector_dim = 1,\n",
            "      slice_sizes = array<i64: 1, 4>,\n",
            "      indices_are_sorted = true,\n",
            "      {gather_tag = \"v2\"}\n",
            "      : (tensor<8x4xf32>, tensor<2x1xi32>) -> tensor<2x4xf32>\n",
            "    return %g : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );

        let module = parse_mlir(src).expect("parse attr dict merging across custom ops");
        let fn_id = module.functions()[0];
        let blk = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let ops = &module.blocks[blk].ops;

        let conv_op = &module.ops[ops[0]];
        assert_eq!(
            conv_op.attributes.get("custom_conv"),
            Some(&Attribute::String("after".to_string()))
        );
        assert_eq!(
            conv_op.attributes.get("batch_group_count"),
            Some(&Attribute::Int(1))
        );
        assert_eq!(
            conv_op.attributes.get("feature_group_count"),
            Some(&Attribute::Int(1))
        );
        assert_eq!(
            conv_op.attributes.get("window_strides"),
            Some(&Attribute::DenseIntArray(vec![1, 1]))
        );

        let pad_op = &module.ops[ops[1]];
        assert_eq!(
            pad_op.attributes.get("pad_note"),
            Some(&Attribute::String("pre".to_string()))
        );
        assert_eq!(
            pad_op.attributes.get("pad_extra"),
            Some(&Attribute::Int(42))
        );
        assert_eq!(
            pad_op.attributes.get("edge_padding_low"),
            Some(&Attribute::DenseIntArray(vec![1, 2]))
        );
        assert_eq!(
            pad_op.attributes.get("edge_padding_high"),
            Some(&Attribute::DenseIntArray(vec![1, 2]))
        );
        assert_eq!(
            pad_op.attributes.get("interior_padding"),
            Some(&Attribute::DenseIntArray(vec![0, 0]))
        );

        let gather_op = &module.ops[ops[2]];
        assert_eq!(
            gather_op.attributes.get("gather_tag"),
            Some(&Attribute::String("v2".to_string()))
        );
        assert_eq!(
            gather_op.attributes.get("indices_are_sorted"),
            Some(&Attribute::Bool(true))
        );
        assert_eq!(
            gather_op.attributes.get("slice_sizes"),
            Some(&Attribute::DenseIntArray(vec![1, 4]))
        );
    }
}
