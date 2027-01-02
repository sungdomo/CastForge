//! Shared selective quantization filtering (`QuantizeFilter`, `QuantizeConfig`, and glob matching).

use crate::ir::{Attribute, Location, Module, OpId, Operation, ValueDef, ValueId};
use crate::passes::OptionParser;
use crate::stablehlo::StableHloOp;

/// Shared selective quantization filter across all quantization passes.
///
/// Precedence rules:
/// 1. `op_types` restricts eligible operator types by intersecting with each pass's supported op
///    set (e.g. `stablehlo.dot_general` and `stablehlo.convolution` for compute-op passes).
/// 2. `include_nodes` restricts to matching nodes/tensors/locations when non-empty.
/// 3. `exclude_nodes` always takes precedence over `include_nodes`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuantizeFilter {
    /// Glob patterns for nodes, tensor keys, SSA names, or locations to exclude.
    pub exclude_nodes: Vec<String>,
    /// Optional allowlist of glob patterns for nodes, tensor keys, SSA names, or locations.
    pub include_nodes: Vec<String>,
    /// Optional allowlist of qualified or unqualified op-type glob patterns
    /// (e.g. `stablehlo.dot_general` or `dot_general`).
    pub op_types: Vec<String>,
}

/// Shared quantization configuration combining [`QuantizeFilter`] and warning verbosity.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuantizeConfig {
    /// Selective node, tensor, and operator-type filter.
    pub filter: QuantizeFilter,
    /// Suppresses non-fatal diagnostic warnings to stderr when `true`.
    pub quiet: bool,
}

impl QuantizeConfig {
    /// Creates a new [`QuantizeConfig`] from a filter and quiet flag.
    pub fn new(filter: QuantizeFilter, quiet: bool) -> Self {
        Self { filter, quiet }
    }
}

/// Parses a semicolon-separated pass-option filter list (trimming whitespace and dropping empties).
pub fn parse_filter_list_option(raw: &str) -> Vec<String> {
    raw.split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Deterministic wildcard glob matcher supporting exact matches, `*` (zero or more chars), and
/// `?` (any single char).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

impl QuantizeFilter {
    /// Returns `true` if no exclusion, inclusion, or op-type patterns are configured.
    pub fn is_empty(&self) -> bool {
        self.exclude_nodes.is_empty() && self.include_nodes.is_empty() && self.op_types.is_empty()
    }

    /// Parses `exclude_nodes`, `include_nodes`, and `op_types` from a pass [`OptionParser`].
    pub fn from_option_parser(p: &mut OptionParser<'_>) -> Self {
        let exclude_nodes = p
            .string_opt(&["exclude_nodes"])
            .map(|raw| parse_filter_list_option(&raw))
            .unwrap_or_default();
        let include_nodes = p
            .string_opt(&["include_nodes"])
            .map(|raw| parse_filter_list_option(&raw))
            .unwrap_or_default();
        let op_types = p
            .string_opt(&["op_types"])
            .map(|raw| parse_filter_list_option(&raw))
            .unwrap_or_default();
        Self {
            exclude_nodes,
            include_nodes,
            op_types,
        }
    }

    /// Builds a [`QuantizeFilter`] from repeatable CLI flag lists, splitting any embedded `;`.
    pub fn from_cli_args(
        exclude_nodes: &[String],
        include_nodes: &[String],
        op_types: &[String],
    ) -> Self {
        let flatten = |items: &[String]| -> Vec<String> {
            items
                .iter()
                .flat_map(|raw| parse_filter_list_option(raw))
                .collect()
        };
        Self {
            exclude_nodes: flatten(exclude_nodes),
            include_nodes: flatten(include_nodes),
            op_types: flatten(op_types),
        }
    }

    /// Applies CLI-level default filter lists for any field not overridden by pass-local options.
    pub fn apply_cli_defaults(&mut self, defaults: &Self) {
        if self.exclude_nodes.is_empty() && !defaults.exclude_nodes.is_empty() {
            self.exclude_nodes.clone_from(&defaults.exclude_nodes);
        }
        if self.include_nodes.is_empty() && !defaults.include_nodes.is_empty() {
            self.include_nodes.clone_from(&defaults.include_nodes);
        }
        if self.op_types.is_empty() && !defaults.op_types.is_empty() {
            self.op_types.clone_from(&defaults.op_types);
        }
    }

    /// Returns `true` if `op` is a supported compute op (`DotGeneral` or `Convolution`) and
    /// matches `self.op_types` (or `self.op_types` is empty).
    pub fn matches_compute_op_type(&self, op: &Operation) -> bool {
        if !is_default_compute_op(op) {
            return false;
        }
        self.op_types.is_empty()
            || self
                .op_types
                .iter()
                .any(|pat| matches_op_type_pattern(pat, op))
    }

    /// Creates a [`FilterTracker`] to evaluate candidates and track unmatched patterns.
    pub fn tracker(&self) -> FilterTracker<'_> {
        FilterTracker {
            filter: self,
            exclude_hits: vec![false; self.exclude_nodes.len()],
            include_hits: vec![false; self.include_nodes.len()],
            op_type_hits: vec![false; self.op_types.len()],
        }
    }
}

/// Stateful per-run filter evaluator that records which configured patterns matched at least one
/// operation or constant in the module.
pub struct FilterTracker<'a> {
    filter: &'a QuantizeFilter,
    exclude_hits: Vec<bool>,
    include_hits: Vec<bool>,
    op_type_hits: Vec<bool>,
}

impl<'a> FilterTracker<'a> {
    /// Evaluates whether a weight constant (`op_id` producing `const_val_id`) should be quantized.
    ///
    /// Matches against both the constant's identifiers (`TensorRef` key, SSA value name,
    /// `Location::Named`, op name) and its consumer operations via `module.users_of(const_val_id)`.
    pub fn allows_weight_constant(
        &mut self,
        module: &Module,
        op_id: OpId,
        const_val_id: ValueId,
    ) -> bool {
        if self.filter.is_empty() {
            return true;
        }
        let Some(op) = module.ops.get(op_id) else {
            return false;
        };
        let users = module.users_of(const_val_id);

        let op_type_ok = if self.filter.op_types.is_empty() {
            true
        } else {
            let mut matched_any = false;
            for (idx, pat) in self.filter.op_types.iter().enumerate() {
                let matches_const = matches_op_type_pattern(pat, op);
                let matches_user = users.iter().any(|&uid| {
                    module
                        .ops
                        .get(uid)
                        .is_some_and(|uop| matches_op_type_pattern(pat, uop))
                });
                if matches_const || matches_user {
                    self.op_type_hits[idx] = true;
                    matched_any = true;
                }
            }
            matched_any
        };

        let mut ids = Vec::new();
        collect_op_identifiers(module, op, &mut ids);
        for &uid in &users {
            if let Some(uop) = module.ops.get(uid) {
                collect_op_identifiers(module, uop, &mut ids);
            }
        }

        let include_ok = self.eval_include(&ids);
        let excluded = self.eval_exclude(&ids);
        op_type_ok && include_ok && !excluded
    }

    /// Evaluates whether a compute operation (`op_id`) should be quantized/lowered.
    ///
    /// Intersects `op_types` with the supported compute op set (`stablehlo.dot_general` and
    /// `stablehlo.convolution`), then applies `include_nodes` and `exclude_nodes` against the op's
    /// identifiers and any direct `stablehlo.constant` weight operand identifiers.
    pub fn allows_compute_op(&mut self, module: &Module, op_id: OpId) -> bool {
        let Some(op) = module.ops.get(op_id) else {
            return false;
        };
        if !is_default_compute_op(op) {
            return false;
        }
        if self.filter.is_empty() {
            return true;
        }

        let op_type_ok = if self.filter.op_types.is_empty() {
            true
        } else {
            let mut matched_any = false;
            for (idx, pat) in self.filter.op_types.iter().enumerate() {
                if matches_op_type_pattern(pat, op) {
                    self.op_type_hits[idx] = true;
                    matched_any = true;
                }
            }
            matched_any
        };
        if !op_type_ok {
            return false;
        }

        let mut ids = Vec::new();
        collect_op_identifiers(module, op, &mut ids);
        for &operand_id in &op.operands {
            if let Some(val) = module.values.get(operand_id)
                && let ValueDef::OpResult { op: def_op_id, .. } = val.def
                && let Some(def_op) = module.ops.get(def_op_id)
                && def_op.is_op("stablehlo", "constant")
            {
                collect_constant_operand_identifiers(module, def_op, operand_id, &mut ids);
            }
        }

        let include_ok = self.eval_include(&ids);
        let excluded = self.eval_exclude(&ids);
        include_ok && !excluded
    }

    /// Emits a non-fatal stderr warning for each configured pattern that matched zero operations
    /// or constants in the module, unless `quiet` or global quiet mode is active.
    pub fn warn_unmatched(&self, pass_name: &str, quiet: bool) {
        if quiet || self.filter.is_empty() {
            return;
        }
        for (pat, &hit) in self.filter.exclude_nodes.iter().zip(&self.exclude_hits) {
            if !hit {
                crate::diagnostics::warn_eprintln!(
                    "[castforge:warn] {pass_name}: filter option `exclude_nodes` pattern `{pat}` \
                     matched zero operations or constants in module"
                );
            }
        }
        for (pat, &hit) in self.filter.include_nodes.iter().zip(&self.include_hits) {
            if !hit {
                crate::diagnostics::warn_eprintln!(
                    "[castforge:warn] {pass_name}: filter option `include_nodes` pattern `{pat}` \
                     matched zero operations or constants in module"
                );
            }
        }
        for (pat, &hit) in self.filter.op_types.iter().zip(&self.op_type_hits) {
            if !hit {
                crate::diagnostics::warn_eprintln!(
                    "[castforge:warn] {pass_name}: filter option `op_types` pattern `{pat}` \
                     matched zero operations or constants in module"
                );
            }
        }
    }

    fn eval_include(&mut self, ids: &[String]) -> bool {
        if self.filter.include_nodes.is_empty() {
            return true;
        }
        let mut matched = false;
        for (idx, pat) in self.filter.include_nodes.iter().enumerate() {
            if ids.iter().any(|id| glob_match(pat, id)) {
                self.include_hits[idx] = true;
                matched = true;
            }
        }
        matched
    }

    fn eval_exclude(&mut self, ids: &[String]) -> bool {
        let mut matched = false;
        for (idx, pat) in self.filter.exclude_nodes.iter().enumerate() {
            if ids.iter().any(|id| glob_match(pat, id)) {
                self.exclude_hits[idx] = true;
                matched = true;
            }
        }
        matched
    }
}

fn is_default_compute_op(op: &Operation) -> bool {
    matches!(
        StableHloOp::from_op(op),
        Some(StableHloOp::DotGeneral { .. } | StableHloOp::Convolution { .. })
    )
}

fn matches_op_type_pattern(pattern: &str, op: &Operation) -> bool {
    let full = op.name.full_name();
    glob_match(pattern, &full) || glob_match(pattern, &op.name.name)
}

fn collect_op_identifiers(module: &Module, op: &Operation, out: &mut Vec<String>) {
    out.push(op.name.full_name());
    out.push(op.name.name.clone());
    if let Some(Attribute::TensorRef { key, .. }) = op.attributes.get("value") {
        out.push(key.clone());
    }
    if let Location::Named(name) = &op.location {
        out.push(name.clone());
    }
    for &res_id in &op.results {
        if let Some(ssa) = module
            .values
            .get(res_id)
            .and_then(|v| v.ssa_name.as_deref())
        {
            out.push(ssa.to_string());
        }
    }
}

fn collect_constant_operand_identifiers(
    module: &Module,
    const_op: &Operation,
    val_id: ValueId,
    out: &mut Vec<String>,
) {
    if let Some(Attribute::TensorRef { key, .. }) = const_op.attributes.get("value") {
        out.push(key.clone());
    }
    if let Location::Named(name) = &const_op.location {
        out.push(name.clone());
    }
    if let Some(ssa) = module
        .values
        .get(val_id)
        .and_then(|v| v.ssa_name.as_deref())
    {
        out.push(ssa.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn test_glob_match_exact_and_wildcards() {
        assert!(glob_match("lm_head", "lm_head"));
        assert!(!glob_match("lm_head", "lm_head_proj"));
        assert!(glob_match("embed_tokens*", "embed_tokens"));
        assert!(glob_match("embed_tokens*", "embed_tokens.weight"));
        assert!(glob_match("layers.*.attn.*", "layers.0.attn.q_proj"));
        assert!(!glob_match("layers.*.attn.*", "layers.0.mlp.gate_proj"));
        assert!(glob_match("layer_?_proj", "layer_0_proj"));
        assert!(!glob_match("layer_?_proj", "layer_10_proj"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("a*b*c", "axxxbyyyc"));
        assert!(!glob_match("a*b*c", "axxxbyyy"));
    }

    #[test]
    fn test_parse_filter_list_and_cli_defaults_precedence() {
        assert_eq!(
            parse_filter_list_option(" lm_head ; embed_tokens* ; ; layers.0.* "),
            vec!["lm_head", "embed_tokens*", "layers.0.*"]
        );

        let cli = QuantizeFilter::from_cli_args(
            &["lm_head;embed*".to_string()],
            &["layers.*".to_string()],
            &["stablehlo.dot_general".to_string()],
        );
        let mut local = QuantizeFilter {
            exclude_nodes: vec!["custom_skip".to_string()],
            include_nodes: Vec::new(),
            op_types: Vec::new(),
        };
        local.apply_cli_defaults(&cli);
        assert_eq!(local.exclude_nodes, vec!["custom_skip"]);
        assert_eq!(local.include_nodes, vec!["layers.*"]);
        assert_eq!(local.op_types, vec!["stablehlo.dot_general"]);
    }

    #[test]
    fn test_filter_precedence_exclude_over_include() {
        let mlir = r#"
module @precedence {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %layers_0_attn = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %layers_1_mlp = stablehlo.constant dense<2.0> : tensor<4x4xf32>
    %h = stablehlo.dot_general %x, %layers_0_attn, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %y = stablehlo.dot_general %h, %layers_1_mlp, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse precedence mlir");
        let filter = QuantizeFilter {
            include_nodes: vec!["layers_*".to_string()],
            exclude_nodes: vec!["layers_0_*".to_string()],
            op_types: Vec::new(),
        };
        let mut tracker = filter.tracker();
        let mut allowed = Vec::new();
        for (op_id, op) in &module.ops {
            if op.is_op("stablehlo", "constant") {
                let res_id = op.results[0];
                let ssa = module.values[res_id].ssa_name.clone().unwrap_or_default();
                if tracker.allows_weight_constant(&module, op_id, res_id) {
                    allowed.push(ssa);
                }
            }
        }
        assert_eq!(allowed, vec!["layers_1_mlp"]);
    }

    #[test]
    fn test_op_types_wildcard_intersects_supported_compute_ops() {
        let mlir = r#"
module @wildcard_compute {
  func.func @main(%x: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
    %w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %sum = stablehlo.add %dot, %b : tensor<2x4xf32>
    func.return %dot, %sum : tensor<2x4xf32>, tensor<2x4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse wildcard compute mlir");
        let filter = QuantizeFilter {
            op_types: vec!["*".to_string()],
            ..Default::default()
        };
        let mut tracker = filter.tracker();
        let mut allowed_ops = Vec::new();
        for (op_id, op) in &module.ops {
            if tracker.allows_compute_op(&module, op_id) {
                allowed_ops.push(op.name.full_name());
            }
            if op.is_op("stablehlo", "add") || op.is_op("func", "return") {
                assert!(!filter.matches_compute_op_type(op));
            }
        }
        assert_eq!(allowed_ops, vec!["stablehlo.dot_general"]);
    }

    #[test]
    fn test_warn_unmatched_respects_global_and_pass_quiet() {
        use crate::diagnostics::Verbosity;
        use crate::diagnostics::test_support::ScopedVerbosityGuard;

        let filter = QuantizeFilter {
            exclude_nodes: vec!["never_matched_exclude*".to_string()],
            include_nodes: vec!["never_matched_include*".to_string()],
            op_types: vec!["never_matched_op".to_string()],
        };
        let tracker = filter.tracker();

        // Pass-local quiet suppresses warnings regardless of global verbosity.
        {
            let _guard = ScopedVerbosityGuard::set(Verbosity::Normal);
            assert!(!crate::diagnostics::is_quiet());
            tracker.warn_unmatched("quantize-weights", true);
        }

        // Global quiet mode suppresses warnings even when pass-local `quiet` is false.
        {
            let _guard = ScopedVerbosityGuard::set(Verbosity::Quiet);
            assert!(crate::diagnostics::is_quiet());
            tracker.warn_unmatched("quantize-weights", false);
        }
    }
}
