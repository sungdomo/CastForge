//! Shared fuzzy-suggestion helpers for CLI subcommands, passes, targets, profiles, and symbols.

use std::cmp::Ordering;
use std::collections::HashSet;

/// Returns up to `max_results` closest candidate strings for `query`, ranked by edit distance and
/// Jaro-Winkler similarity.
pub(crate) fn closest_matches<'a>(
    query: &str,
    candidates: impl IntoIterator<Item = &'a str>,
    max_results: usize,
) -> Vec<&'a str> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() || max_results == 0 {
        return Vec::new();
    }
    let q_len = q.chars().count();

    let mut seen: HashSet<String> = HashSet::new();
    let mut scored: Vec<(usize, f64, &'a str)> = Vec::new();

    for cand in candidates {
        let c = cand.trim().to_ascii_lowercase();
        if c.is_empty() || c == q || !seen.insert(c.clone()) {
            continue;
        }
        let c_len = c.chars().count();
        let max_len = q_len.max(c_len);
        let min_len = q_len.min(c_len);
        let dist = strsim::damerau_levenshtein(&q, &c);
        let jw = strsim::jaro_winkler(&q, &c);
        let is_prefix = q_len >= 3 && c.starts_with(&q);

        let matched = if max_len <= 2 {
            dist <= 1 && min_len >= 2
        } else if max_len <= 3 {
            dist <= 1
        } else if max_len <= 6 {
            dist == 1 || (dist <= 2 && jw >= 0.75) || is_prefix
        } else {
            dist <= 2 || (dist <= 3 && jw >= 0.78) || (is_prefix && jw >= 0.80)
        };

        if matched {
            scored.push((dist, jw, cand));
        }
    }

    scored.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal))
            .then_with(|| a.2.cmp(b.2))
    });
    if let Some(&(best_dist, _, _)) = scored.first() {
        scored.retain(|(d, _, _)| *d <= best_dist);
    }
    scored.truncate(max_results);
    scored.into_iter().map(|(_, _, cand)| cand).collect()
}

/// Formats suggestions as `" Did you mean `a`?"` (or `""` when empty).
pub(crate) fn format_did_you_mean(suggestions: &[&str]) -> String {
    format_did_you_mean_with_prefix(suggestions, "")
}

/// Formats suggestions with an optional display prefix (such as `"@"` for MLIR symbols).
pub(crate) fn format_did_you_mean_with_prefix(suggestions: &[&str], prefix: &str) -> String {
    match suggestions {
        [] => String::new(),
        [a] => format!(" Did you mean `{prefix}{a}`?"),
        [a, b] => format!(" Did you mean `{prefix}{a}` or `{prefix}{b}`?"),
        [init @ .., last] => {
            let head: Vec<String> = init.iter().map(|s| format!("`{prefix}{s}`")).collect();
            format!(" Did you mean {}, or `{prefix}{last}`?", head.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_closest_matches_typos_and_non_matches() {
        let cmds = ["opt", "run", "codegen", "chain", "list-passes", "inspect"];
        assert_eq!(closest_matches("codegne", cmds, 3), vec!["codegen"]);
        assert!(closest_matches("zzzzzz", cmds, 3).is_empty());

        let passes = ["fuse-norm", "fuse-attention", "fuse-gemm", "cse", "dce"];
        assert_eq!(closest_matches("fuse-normm", passes, 3), vec!["fuse-norm"]);
        assert!(closest_matches("nonexistent-pass", passes, 3).is_empty());

        let arches = ["nvidia-hopper", "h100", "a100", "b200", "m3-max"];
        assert_eq!(closest_matches("h10", arches, 3), vec!["h100"]);
        assert!(closest_matches("unknown-gpu", arches, 3).is_empty());

        let targets = [
            "rust", "c", "wgsl", "cuda", "msl", "hip", "opencl", "header", "loop-ir", "lib",
        ];
        assert_eq!(closest_matches("hedaer", targets, 3), vec!["header"]);
        assert_eq!(closest_matches("loopir", targets, 3), vec!["loop-ir"]);
        assert!(closest_matches("invalid", targets, 3).is_empty());
    }

    #[test]
    fn test_format_did_you_mean() {
        assert_eq!(format_did_you_mean(&[]), "");
        assert_eq!(
            format_did_you_mean(&["codegen"]),
            " Did you mean `codegen`?"
        );
        assert_eq!(
            format_did_you_mean(&["mkn", "mnk"]),
            " Did you mean `mkn` or `mnk`?"
        );
        assert_eq!(
            format_did_you_mean_with_prefix(&["forward"], "@"),
            " Did you mean `@forward`?"
        );
    }
}
