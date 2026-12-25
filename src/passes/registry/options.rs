//! Internal `PassOptions` parsing helpers shared by pass registry modules.

use super::PassOptions;
use std::str::FromStr;

/// Repeated subgraph extraction options shared by `normalize-ir`, `outline-subgraphs`, and
/// `extract-subgraph`.
pub(super) struct SubgraphOptions {
    pub(super) target: String,
    pub(super) stop_at: String,
    pub(super) max_ops: Option<usize>,
    pub(super) keep_op: String,
}

/// Returns the value of the first key in `keys` present in `opts`, preserving alias order.
pub(super) fn raw<'a>(opts: &'a PassOptions, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| opts.get(*key).map(String::as_str))
}

/// Returns an owned `String` for the first present key in `keys`.
pub(super) fn opt_string(opts: &PassOptions, keys: &[&str]) -> Option<String> {
    raw(opts, keys).map(str::to_owned)
}

/// Returns an owned `String` for the first present key in `keys`, or `default`.
pub(super) fn string_or(opts: &PassOptions, keys: &[&str], default: &str) -> String {
    raw(opts, keys).unwrap_or(default).to_owned()
}

/// Returns an owned `String` for the first present key in `keys`, or an empty string.
pub(super) fn string_or_empty(opts: &PassOptions, keys: &[&str]) -> String {
    opt_string(opts, keys).unwrap_or_default()
}

/// Returns an owned `String` for the first present key in `keys`, or computes a fallback.
pub(super) fn string_or_else(
    opts: &PassOptions,
    keys: &[&str],
    default: impl FnOnce() -> String,
) -> String {
    opt_string(opts, keys).unwrap_or_else(default)
}

/// Parses the first present key in `keys` into `T`, returning `None` if absent or invalid.
pub(super) fn opt_parse<T: FromStr>(opts: &PassOptions, keys: &[&str]) -> Option<T> {
    raw(opts, keys).and_then(|s| s.parse::<T>().ok())
}

/// Parses the first present key in `keys` into `T`, falling back to `default` if absent or invalid.
pub(super) fn parse_or<T: FromStr>(opts: &PassOptions, keys: &[&str], default: T) -> T {
    opt_parse(opts, keys).unwrap_or(default)
}

/// Parses a boolean option matching `v == "true" || v == "1"`.
pub(super) fn bool_true_or_1(opts: &PassOptions, keys: &[&str], default: bool) -> bool {
    raw(opts, keys).map_or(default, |v| v == "true" || v == "1")
}

/// Parses a boolean option matching `v != "false" && v != "0"`.
pub(super) fn bool_not_false_or_0(opts: &PassOptions, keys: &[&str], default: bool) -> bool {
    raw(opts, keys).map_or(default, |v| v != "false" && v != "0")
}

/// Parses a boolean option matching `v != "false"`.
pub(super) fn bool_not_false(opts: &PassOptions, keys: &[&str], default: bool) -> bool {
    raw(opts, keys).map_or(default, |v| v != "false")
}

/// Parses a boolean option matching `"true" | "1" | "yes"`.
pub(super) fn bool_true_1_or_yes(opts: &PassOptions, keys: &[&str], default: bool) -> bool {
    raw(opts, keys).map_or(default, |v| matches!(v, "true" | "1" | "yes"))
}

/// Parses the shared subgraph extraction options (`target`/`output`, `stop_at`/`inputs`,
/// `max_ops`, and `keep_op`).
pub(super) fn subgraph_options(opts: &PassOptions) -> SubgraphOptions {
    SubgraphOptions {
        target: string_or_empty(opts, &["target", "output"]),
        stop_at: string_or_empty(opts, &["stop_at", "inputs"]),
        max_ops: opt_parse(opts, &["max_ops"]),
        keep_op: string_or_empty(opts, &["keep_op"]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_opts(pairs: &[(&str, &str)]) -> PassOptions {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn alias_precedence_respects_key_order() {
        let opts = make_opts(&[
            ("kv_lora_rank", "256"),
            ("latent_rank", "128"),
            ("rank", "64"),
        ]);
        assert_eq!(
            raw(&opts, &["kv_lora_rank", "latent_rank", "rank"]),
            Some("256")
        );
        assert_eq!(
            raw(&opts, &["latent_rank", "kv_lora_rank", "rank"]),
            Some("128")
        );
        assert_eq!(raw(&opts, &["missing", "rank"]), Some("64"));
        assert_eq!(raw(&opts, &["missing"]), None);
    }

    #[test]
    fn numeric_parse_and_fallback_behavior() {
        let opts = make_opts(&[
            ("size", "not_a_number"),
            ("tile_size", "32"),
            ("alpha", "0.25"),
            ("bits", "4"),
            ("chunk", "-8"),
            ("tol", "1e-5"),
        ]);
        // An invalid earlier alias yields None / default rather than falling through.
        assert_eq!(opt_parse::<usize>(&opts, &["size", "tile_size"]), None);
        assert_eq!(parse_or(&opts, &["size", "tile_size"], 16usize), 16);
        assert_eq!(parse_or(&opts, &["tile_size", "size"], 16usize), 32);
        assert_eq!(parse_or(&opts, &["missing"], 16usize), 16);
        assert_eq!(parse_or(&opts, &["bits"], 8u8), 4);
        assert_eq!(parse_or(&opts, &["chunk"], 1024i64), -8);
        assert!((parse_or(&opts, &["alpha"], 0.5f32) - 0.25).abs() < 1e-6);
        assert!((parse_or(&opts, &["tol"], 1e-4f64) - 1e-5).abs() < 1e-12);
    }

    #[test]
    fn string_helpers_and_defaults() {
        let opts = make_opts(&[("mode", "fast"), ("output", "%y")]);
        assert_eq!(
            opt_string(&opts, &["kind", "mode"]).as_deref(),
            Some("fast")
        );
        assert_eq!(opt_string(&opts, &["kind"]), None);
        assert_eq!(string_or(&opts, &["kind", "mode"], "all"), "fast");
        assert_eq!(string_or(&opts, &["kind"], "all"), "all");
        assert_eq!(string_or_empty(&opts, &["target", "output"]), "%y");
        assert_eq!(string_or_empty(&opts, &["missing"]), "");
        assert_eq!(
            string_or_else(&opts, &["missing"], || "computed".to_string()),
            "computed"
        );
    }

    #[test]
    fn four_boolean_predicates_remain_distinct() {
        let cases = [
            ("true", (true, true, true, true)),
            ("1", (true, true, true, true)),
            ("yes", (false, true, true, true)),
            ("0", (false, false, true, false)),
            ("false", (false, false, false, false)),
            ("other", (false, true, true, false)),
        ];
        for (val, (exp_t1, exp_nf0, exp_nf, exp_t1y)) in cases {
            let opts = make_opts(&[("flag", val)]);
            assert_eq!(bool_true_or_1(&opts, &["flag"], false), exp_t1, "val={val}");
            assert_eq!(bool_true_or_1(&opts, &["flag"], true), exp_t1, "val={val}");
            assert_eq!(
                bool_not_false_or_0(&opts, &["flag"], false),
                exp_nf0,
                "val={val}"
            );
            assert_eq!(
                bool_not_false_or_0(&opts, &["flag"], true),
                exp_nf0,
                "val={val}"
            );
            assert_eq!(bool_not_false(&opts, &["flag"], false), exp_nf, "val={val}");
            assert_eq!(bool_not_false(&opts, &["flag"], true), exp_nf, "val={val}");
            assert_eq!(
                bool_true_1_or_yes(&opts, &["flag"], false),
                exp_t1y,
                "val={val}"
            );
            assert_eq!(
                bool_true_1_or_yes(&opts, &["flag"], true),
                exp_t1y,
                "val={val}"
            );
        }

        let empty = PassOptions::new();
        assert!(!bool_true_or_1(&empty, &["flag"], false));
        assert!(bool_true_or_1(&empty, &["flag"], true));
        assert!(!bool_not_false_or_0(&empty, &["flag"], false));
        assert!(bool_not_false_or_0(&empty, &["flag"], true));
        assert!(!bool_not_false(&empty, &["flag"], false));
        assert!(bool_not_false(&empty, &["flag"], true));
        assert!(!bool_true_1_or_yes(&empty, &["flag"], false));
        assert!(bool_true_1_or_yes(&empty, &["flag"], true));
    }

    #[test]
    fn subgraph_options_helper_parses_aliases_and_defaults() {
        let empty = PassOptions::new();
        let defaults = subgraph_options(&empty);
        assert_eq!(defaults.target, "");
        assert_eq!(defaults.stop_at, "");
        assert_eq!(defaults.max_ops, None);
        assert_eq!(defaults.keep_op, "");

        let aliased = make_opts(&[
            ("output", "%out"),
            ("inputs", "%in0,%in1"),
            ("max_ops", "12"),
            ("keep_op", "dot_general"),
        ]);
        let parsed = subgraph_options(&aliased);
        assert_eq!(parsed.target, "%out");
        assert_eq!(parsed.stop_at, "%in0,%in1");
        assert_eq!(parsed.max_ops, Some(12));
        assert_eq!(parsed.keep_op, "dot_general");

        let primary = make_opts(&[
            ("target", "%t"),
            ("output", "%out"),
            ("stop_at", "%s"),
            ("inputs", "%in0"),
            ("max_ops", "invalid"),
        ]);
        let parsed_primary = subgraph_options(&primary);
        assert_eq!(parsed_primary.target, "%t");
        assert_eq!(parsed_primary.stop_at, "%s");
        assert_eq!(parsed_primary.max_ops, None);
    }
}
