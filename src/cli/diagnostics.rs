//! CLI source-labeling, input chunk splitting, and MLIR parse-error diagnostic helpers.

use crate::cli::args::VerifyDiagnosticsArg;
use crate::cli::read_input_bytes;
use crate::ir::{
    Location, Module, ParseError, ShapeVerifyError, VerifyError, is_mlir_bytecode, parse_mlir,
    parse_mlir_bytecode, render_parse_error_with_line_offset, should_use_color_for_choice,
};
use anyhow::{Context, Result};
use std::io::IsTerminal;
use std::path::PathBuf;

/// A single MLIR chunk extracted from a split input buffer, along with its 0-based starting
/// line offset in the original input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InputChunk<'a> {
    pub text: &'a str,
    pub line_offset: usize,
}

/// Splits `src` into independent MLIR chunks delimited by lines that match `marker` exactly
/// (ignoring trailing `\n` or `\r\n`), skipping empty or whitespace-only chunks.
pub(crate) fn split_input_chunks<'a>(src: &'a str, marker: &str) -> Result<Vec<InputChunk<'a>>> {
    if marker.is_empty() {
        anyhow::bail!("Invalid --split-input-file marker: marker must not be empty");
    }

    let mut chunks = Vec::new();
    let mut chunk_start_byte = 0usize;
    let mut chunk_start_line = 0usize;
    let mut cur_line = 0usize;
    let mut pos = 0usize;
    let bytes = src.as_bytes();

    while pos < bytes.len() {
        let line_start = pos;
        let nl_rel = bytes[pos..].iter().position(|&b| b == b'\n');
        let (line_end_no_nl, next_pos) = match nl_rel {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (bytes.len(), bytes.len()),
        };
        let line_end_clean = if line_end_no_nl > line_start && bytes[line_end_no_nl - 1] == b'\r' {
            line_end_no_nl - 1
        } else {
            line_end_no_nl
        };
        let line_str = &src[line_start..line_end_clean];
        if line_str == marker {
            let chunk_text = &src[chunk_start_byte..line_start];
            if !chunk_text.trim().is_empty() {
                chunks.push(InputChunk {
                    text: chunk_text,
                    line_offset: chunk_start_line,
                });
            }
            chunk_start_byte = next_pos;
            chunk_start_line = cur_line + 1;
        }
        cur_line += 1;
        pos = next_pos;
    }

    let tail = &src[chunk_start_byte..];
    if !tail.trim().is_empty() {
        chunks.push(InputChunk {
            text: tail,
            line_offset: chunk_start_line,
        });
    }

    Ok(chunks)
}

/// Returns the display label for a CLI input path (file path or `<stdin>`).
pub(crate) fn source_label(input: Option<&PathBuf>) -> String {
    match input {
        Some(path) if path.as_os_str() != "-" => path.display().to_string(),
        _ => "<stdin>".to_string(),
    }
}

/// Parses MLIR text for a CLI command, rendering source-snippet diagnostics with the failing
/// file path or `<stdin>` on error.
pub(crate) fn parse_mlir_with_diagnostics(src: &str, input: Option<&PathBuf>) -> Result<Module> {
    parse_mlir_with_diagnostics_at_offset(src, input, 0)
}

/// Parses raw MLIR input bytes, auto-detecting binary MLIR bytecode (`ML\xefR`) vs. UTF-8 text.
pub(crate) fn parse_mlir_bytes_with_diagnostics(
    bytes: &[u8],
    input: Option<&PathBuf>,
) -> Result<Module> {
    if is_mlir_bytecode(bytes) {
        let label = source_label(input);
        return parse_mlir_bytecode(bytes)
            .with_context(|| format!("Failed to decode MLIR bytecode from {label}"));
    }
    let label = source_label(input);
    let src = std::str::from_utf8(bytes).map_err(|err| {
        anyhow::anyhow!(
            "Failed to read {label} as UTF-8 MLIR text (and input does not start with \
             `ML\\xefR` bytecode magic): {err}"
        )
    })?;
    parse_mlir_with_diagnostics(src, input)
}

/// Reads raw input bytes from `input` (file path, `"-"`, or stdin) and parses either binary MLIR
/// bytecode (`ML\xefR`) or UTF-8 MLIR text.
pub(crate) fn load_mlir_module(input: Option<&PathBuf>) -> Result<Module> {
    let bytes = read_input_bytes(input)?;
    parse_mlir_bytes_with_diagnostics(&bytes, input)
}

/// Parses an MLIR chunk at 0-based `line_offset` in the original input, rendering source-snippet
/// diagnostics with original-file line numbers on error.
pub(crate) fn parse_mlir_with_diagnostics_at_offset(
    src: &str,
    input: Option<&PathBuf>,
    line_offset: usize,
) -> Result<Module> {
    let label = source_label(input);
    let use_color = should_use_color_for_choice(
        crate::cli::output::color_choice(),
        std::io::stderr().is_terminal(),
    );
    parse_mlir(src).map_err(|err| {
        anyhow::anyhow!(
            "{}",
            render_parse_error_with_line_offset(&label, src, &err, use_color, line_offset)
        )
    })
}

/// Severity level for an expected or observed CLI diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiagnosticSeverity {
    Error,
    Warning,
    Remark,
    Note,
}

impl DiagnosticSeverity {
    fn as_str(self) -> &'static str {
        match self {
            DiagnosticSeverity::Error => "error",
            DiagnosticSeverity::Warning => "warning",
            DiagnosticSeverity::Remark => "remark",
            DiagnosticSeverity::Note => "note",
        }
    }
}

/// A single diagnostic emitted while parsing, verifying, or transforming a chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ObservedDiagnostic {
    pub severity: DiagnosticSeverity,
    pub line: Option<usize>,
    pub message: String,
}

/// A parsed inline `expected-(error|warning|remark|note)` comment directive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpectedDiagnostic {
    pub severity: DiagnosticSeverity,
    pub target_line: Option<usize>,
    pub explicit_offset: bool,
    pub substring: String,
    pub count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffsetSpec {
    None,
    Plus(usize),
    Minus(usize),
    Absolute(usize),
    Above,
    Below,
    Unknown,
}

struct RawDirective {
    severity: DiagnosticSeverity,
    offset: OffsetSpec,
    count: usize,
    substring: String,
    chunk_line_idx: usize,
}

/// Converts a [`ParseError`] into an [`ObservedDiagnostic`].
pub(crate) fn diagnostic_from_parse_error(err: &ParseError) -> ObservedDiagnostic {
    ObservedDiagnostic {
        severity: DiagnosticSeverity::Error,
        line: Some(err.span().line),
        message: err.message(),
    }
}

fn location_line(loc: &Location) -> Option<usize> {
    match loc {
        Location::FileLineCol { line, .. } => Some(*line as usize),
        Location::Unknown | Location::Named(_) => None,
    }
}

/// Converts a [`VerifyError`] (recursively flattening [`VerifyError::Multiple`]) into one or more
/// [`ObservedDiagnostic`] entries.
pub(crate) fn diagnostics_from_verify_error(err: &VerifyError) -> Vec<ObservedDiagnostic> {
    match err {
        VerifyError::Multiple(errs) => errs
            .iter()
            .flat_map(diagnostics_from_verify_error)
            .collect(),
        other => vec![ObservedDiagnostic {
            severity: DiagnosticSeverity::Error,
            line: other.location().and_then(location_line),
            message: other.to_string(),
        }],
    }
}

/// Converts a slice of [`ShapeVerifyError`] entries into [`ObservedDiagnostic`] entries.
pub(crate) fn diagnostics_from_shape_errors(
    errors: &[ShapeVerifyError],
) -> Vec<ObservedDiagnostic> {
    errors
        .iter()
        .map(|err| ObservedDiagnostic {
            severity: DiagnosticSeverity::Error,
            line: location_line(&err.location),
            message: err.to_string(),
        })
        .collect()
}

/// Converts an `anyhow::Error` (e.g., from pass execution or weight loading) into one or more
/// [`ObservedDiagnostic`] entries, preserving structured [`VerifyError`] / [`ParseError`] source
/// locations when present in the error chain.
pub(crate) fn diagnostics_from_anyhow_error(err: &anyhow::Error) -> Vec<ObservedDiagnostic> {
    for cause in err.chain() {
        if let Some(verify_err) = cause.downcast_ref::<VerifyError>() {
            return diagnostics_from_verify_error(verify_err);
        }
        if let Some(parse_err) = cause.downcast_ref::<ParseError>() {
            return vec![diagnostic_from_parse_error(parse_err)];
        }
    }
    vec![ObservedDiagnostic {
        severity: DiagnosticSeverity::Error,
        line: None,
        message: format!("{err:#}"),
    }]
}

/// Extracts the `//` line comment body from `line`, ignoring `//` inside double-quoted strings.
fn extract_line_comment(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return Some(&line[i + 2..]);
        }
        i += 1;
    }
    None
}

fn is_directive_boundary_before(s: &str, idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    !matches!(
        s.as_bytes()[idx - 1],
        b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-'
    )
}

fn is_directive_boundary_after(s: &str, idx: usize) -> bool {
    if idx >= s.len() {
        return true;
    }
    !matches!(
        s.as_bytes()[idx],
        b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-'
    )
}

fn find_next_directive(comment: &str, start: usize) -> Option<(usize, usize, DiagnosticSeverity)> {
    const PREFIXES: [(&str, DiagnosticSeverity); 4] = [
        ("expected-error", DiagnosticSeverity::Error),
        ("expected-warning", DiagnosticSeverity::Warning),
        ("expected-remark", DiagnosticSeverity::Remark),
        ("expected-note", DiagnosticSeverity::Note),
    ];

    let mut best: Option<(usize, usize, DiagnosticSeverity)> = None;
    for (kw, sev) in PREFIXES {
        let mut search_from = start;
        while let Some(rel) = comment[search_from..].find(kw) {
            let pos = search_from + rel;
            let end = pos + kw.len();
            if is_directive_boundary_before(comment, pos)
                && is_directive_boundary_after(comment, end)
            {
                if best.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                    best = Some((pos, end, sev));
                }
                break;
            }
            search_from = pos + 1;
        }
    }
    best
}

fn parse_offset_spec<'a>(
    rest: &'a str,
    file_label: &str,
    orig_line: usize,
) -> Result<(OffsetSpec, &'a str)> {
    let Some(after_at) = rest.strip_prefix('@') else {
        return Ok((OffsetSpec::None, rest));
    };
    let tok_len = after_at
        .find(|c: char| c.is_ascii_whitespace() || c == '{')
        .unwrap_or(after_at.len());
    let tok = &after_at[..tok_len];
    let tail = &after_at[tok_len..];
    if tok.is_empty() {
        anyhow::bail!(
            "{file_label}:{orig_line}: malformed expected-* directive: empty `@` line offset"
        );
    }
    let spec = if tok == "above" {
        OffsetSpec::Above
    } else if tok == "below" {
        OffsetSpec::Below
    } else if tok == "unknown" {
        OffsetSpec::Unknown
    } else if let Some(num_str) = tok.strip_prefix('+') {
        let n: usize = num_str.parse().map_err(|_| {
            anyhow::anyhow!(
                "{file_label}:{orig_line}: malformed expected-* directive: invalid offset `@{tok}`"
            )
        })?;
        if n == 0 {
            anyhow::bail!(
                "{file_label}:{orig_line}: malformed expected-* directive: offset `@+0` must be \
                 >= 1"
            );
        }
        OffsetSpec::Plus(n)
    } else if let Some(num_str) = tok.strip_prefix('-') {
        let n: usize = num_str.parse().map_err(|_| {
            anyhow::anyhow!(
                "{file_label}:{orig_line}: malformed expected-* directive: invalid offset `@{tok}`"
            )
        })?;
        if n == 0 {
            anyhow::bail!(
                "{file_label}:{orig_line}: malformed expected-* directive: offset `@-0` must be \
                 >= 1"
            );
        }
        OffsetSpec::Minus(n)
    } else {
        let n: usize = tok.parse().map_err(|_| {
            anyhow::anyhow!(
                "{file_label}:{orig_line}: malformed expected-* directive: invalid offset `@{tok}`"
            )
        })?;
        if n == 0 {
            anyhow::bail!(
                "{file_label}:{orig_line}: malformed expected-* directive: line number `@0` must \
                 be >= 1"
            );
        }
        OffsetSpec::Absolute(n)
    };
    Ok((spec, tail))
}

/// Parses all inline `expected-(error|warning|remark|note)` directives in `chunk_text`, mapping
/// target line numbers through 0-based `line_offset`.
pub(crate) fn parse_expected_diagnostics(
    chunk_text: &str,
    line_offset: usize,
    file_label: &str,
) -> Result<Vec<ExpectedDiagnostic>> {
    let lines: Vec<&str> = chunk_text.lines().collect();
    let mut raw_directives = Vec::new();
    let mut is_directive_comment_line = vec![false; lines.len()];

    for (idx, line_str) in lines.iter().enumerate() {
        let Some(comment) = extract_line_comment(line_str) else {
            continue;
        };
        let orig_line = line_offset + idx + 1;
        let mut cursor = 0usize;
        let mut found_any = false;

        while let Some((_, after_kw, severity)) = find_next_directive(comment, cursor) {
            found_any = true;
            let rest = comment[after_kw..].trim_start_matches([' ', '\t']);
            let (offset, after_offset) = parse_offset_spec(rest, file_label, orig_line)?;
            let after_offset = after_offset.trim_start_matches([' ', '\t']);

            let (count, after_count) = if after_offset
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_digit)
            {
                let digit_end = after_offset
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(after_offset.len());
                let count_str = &after_offset[..digit_end];
                let count: usize = count_str.parse().map_err(|_| {
                    anyhow::anyhow!(
                        "{file_label}:{orig_line}: malformed expected-* directive: invalid count \
                         `{count_str}`"
                    )
                })?;
                if count == 0 {
                    anyhow::bail!(
                        "{file_label}:{orig_line}: malformed expected-* directive: repeat count \
                         must be >= 1"
                    );
                }
                (
                    count,
                    after_offset[digit_end..].trim_start_matches([' ', '\t']),
                )
            } else {
                (1usize, after_offset)
            };

            let Some(after_open) = after_count.strip_prefix("{{") else {
                anyhow::bail!(
                    "{file_label}:{orig_line}: malformed expected-{} directive: missing \
                     `{{{{...}}}}` message delimiter",
                    severity.as_str()
                );
            };
            let Some(close_rel) = after_open.find("}}") else {
                anyhow::bail!(
                    "{file_label}:{orig_line}: malformed expected-{} directive: missing closing \
                     `}}}}` delimiter",
                    severity.as_str()
                );
            };
            let substring = after_open[..close_rel].to_string();
            raw_directives.push(RawDirective {
                severity,
                offset,
                count,
                substring,
                chunk_line_idx: idx,
            });

            // Advance cursor past `}}` in `comment`.
            cursor = (comment.len() - after_open.len()) + close_rel + 2;
        }

        if found_any && line_str.trim_start().starts_with("//") {
            is_directive_comment_line[idx] = true;
        }
    }

    let mut expected = Vec::with_capacity(raw_directives.len());
    for raw in raw_directives {
        let idx = raw.chunk_line_idx;
        let orig_line = line_offset + idx + 1;
        let (target_line, explicit_offset) = match raw.offset {
            OffsetSpec::None => (Some(orig_line), false),
            OffsetSpec::Plus(n) => {
                let target = orig_line.checked_add(n).ok_or_else(|| {
                    anyhow::anyhow!(
                        "{file_label}:{orig_line}: malformed expected-{} directive: `@+{n}` \
                         overflows line number",
                        raw.severity.as_str()
                    )
                })?;
                (Some(target), true)
            }
            OffsetSpec::Minus(n) => {
                if n > idx {
                    anyhow::bail!(
                        "{file_label}:{orig_line}: malformed expected-{} directive: `@-{n}` \
                         refers before the start of the chunk",
                        raw.severity.as_str()
                    );
                }
                (Some(orig_line - n), true)
            }
            OffsetSpec::Absolute(n) => {
                let target = line_offset.checked_add(n).ok_or_else(|| {
                    anyhow::anyhow!(
                        "{file_label}:{orig_line}: malformed expected-{} directive: `@{n}` \
                         overflows line number",
                        raw.severity.as_str()
                    )
                })?;
                (Some(target), true)
            }
            OffsetSpec::Above => {
                let mut cur = idx;
                while cur > 0 && is_directive_comment_line[cur - 1] {
                    cur -= 1;
                }
                if cur == 0 {
                    anyhow::bail!(
                        "{file_label}:{orig_line}: malformed expected-{} directive: `@above` has \
                         no preceding line in chunk",
                        raw.severity.as_str()
                    );
                }
                (Some(line_offset + cur), true)
            }
            OffsetSpec::Below => {
                let mut cur = idx + 1;
                while cur < lines.len() && is_directive_comment_line[cur] {
                    cur += 1;
                }
                if cur >= lines.len() {
                    anyhow::bail!(
                        "{file_label}:{orig_line}: malformed expected-{} directive: `@below` has \
                         no following line in chunk",
                        raw.severity.as_str()
                    );
                }
                (Some(line_offset + cur + 1), true)
            }
            OffsetSpec::Unknown => (None, true),
        };
        expected.push(ExpectedDiagnostic {
            severity: raw.severity,
            target_line,
            explicit_offset,
            substring: raw.substring,
            count: raw.count,
        });
    }

    Ok(expected)
}

/// Verifies `observed` diagnostics for `chunk` against its inline `expected-*` comments.
/// Returns a list of human-readable failure messages (empty when all expectations match).
pub(crate) fn verify_chunk_diagnostics(
    chunk: InputChunk<'_>,
    file_label: &str,
    mode: VerifyDiagnosticsArg,
    observed: &[ObservedDiagnostic],
) -> Vec<String> {
    let expected = match parse_expected_diagnostics(chunk.text, chunk.line_offset, file_label) {
        Ok(exp) => exp,
        Err(err) => return vec![err.to_string()],
    };

    let mut remaining: Vec<usize> = expected.iter().map(|e| e.count).collect();
    let mut unexpected = Vec::new();

    // First match located diagnostics against exact target lines.
    for obs in observed.iter().filter(|d| d.line.is_some()) {
        let matched_idx = expected.iter().enumerate().find_map(|(i, exp)| {
            (remaining[i] > 0
                && exp.severity == obs.severity
                && exp.target_line == obs.line
                && obs.message.contains(&exp.substring))
            .then_some(i)
        });
        if let Some(i) = matched_idx {
            remaining[i] -= 1;
        } else {
            unexpected.push(obs);
        }
    }

    // Next match unlocated (`Location::Unknown`) diagnostics against `@unknown` or line-less
    // expectations (directives without an explicit `@...` offset).
    for obs in observed.iter().filter(|d| d.line.is_none()) {
        let matched_idx = expected.iter().enumerate().find_map(|(i, exp)| {
            (remaining[i] > 0
                && exp.severity == obs.severity
                && (exp.target_line.is_none() || !exp.explicit_offset)
                && obs.message.contains(&exp.substring))
            .then_some(i)
        });
        if let Some(i) = matched_idx {
            remaining[i] -= 1;
        } else {
            unexpected.push(obs);
        }
    }

    let mut failures = Vec::new();
    if mode == VerifyDiagnosticsArg::All {
        for obs in unexpected {
            match obs.line {
                Some(line) => failures.push(format!(
                    "{file_label}:{line}: unexpected {}: {}",
                    obs.severity.as_str(),
                    obs.message
                )),
                None => failures.push(format!(
                    "{file_label}:<unknown>: unexpected {}: {}",
                    obs.severity.as_str(),
                    obs.message
                )),
            }
        }
    }

    for (exp, rem) in expected.iter().zip(remaining.iter()) {
        if *rem > 0 {
            let loc = match exp.target_line {
                Some(line) => format!("{file_label}:{line}"),
                None => format!("{file_label}:<unknown>"),
            };
            if exp.count > 1 {
                failures.push(format!(
                    "{loc}: expected {} not produced ({rem} remaining): \"{}\"",
                    exp.severity.as_str(),
                    exp.substring
                ));
            } else {
                failures.push(format!(
                    "{loc}: expected {} not produced: \"{}\"",
                    exp.severity.as_str(),
                    exp.substring
                ));
            }
        }
    }

    failures
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_input_chunks_default_and_custom_markers() {
        let src = "module @a {}\n// -----\nmodule @b {}\n";
        let chunks = split_input_chunks(src, "// -----").expect("split default marker");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "module @a {}\n");
        assert_eq!(chunks[0].line_offset, 0);
        assert_eq!(chunks[1].text, "module @b {}\n");
        assert_eq!(chunks[1].line_offset, 2);

        let custom = "module @a {}\n### SPLIT ###\nmodule @b {}\n";
        let custom_chunks = split_input_chunks(custom, "### SPLIT ###").expect("split custom");
        assert_eq!(custom_chunks.len(), 2);
        assert_eq!(custom_chunks[1].line_offset, 2);
    }

    #[test]
    fn test_split_input_chunks_crlf_and_leading_trailing_markers() {
        let src =
            "// -----\r\nmodule @a {}\r\n// -----\r\n\r\n// -----\r\nmodule @b {}\r\n// -----\r\n";
        let chunks = split_input_chunks(src, "// -----").expect("split crlf");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "module @a {}\r\n");
        assert_eq!(chunks[0].line_offset, 1);
        assert_eq!(chunks[1].text, "module @b {}\r\n");
        assert_eq!(chunks[1].line_offset, 5);
    }

    #[test]
    fn test_split_input_chunks_rejects_empty_marker() {
        let err = split_input_chunks("module @a {}\n", "").expect_err("empty marker must fail");
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn test_parse_mlir_with_diagnostics_at_offset_reports_original_line() {
        let full = concat!(
            "module @ok {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    return %x : tensor<4xf32>\n",
            "  }\n",
            "}\n",
            "// -----\n",
            "module @bad {\n",
            "  func.func @g(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.add %x, %x, bogus : tensor<4xf32>\n",
            "    return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let chunks = split_input_chunks(full, "// -----").expect("split chunks");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1].line_offset, 6);

        let path = PathBuf::from("batch.mlir");
        let err = parse_mlir_with_diagnostics_at_offset(
            chunks[1].text,
            Some(&path),
            chunks[1].line_offset,
        )
        .expect_err("second chunk must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("batch.mlir:9:"),
            "unexpected diagnostic: {msg}"
        );
    }

    #[test]
    fn test_parse_expected_diagnostics_severities_and_offsets() {
        let chunk = concat!(
            "// expected-error@+1 {{next line error}}\n",
            "%0 = bad.op // expected-warning {{same line warn}}\n",
            "// expected-note@above {{note for line 2}}\n",
            "// expected-remark @above {{remark also for line 2}}\n",
            "// expected-error @below {{error for line 7}}\n",
            "// expected-note@below {{note also for line 7}}\n",
            "%1 = another.op\n",
            "// expected-error@-1 {{previous line error}}\n",
            "// expected-error@unknown {{unlocated error}}\n",
        );
        let exps = parse_expected_diagnostics(chunk, 10, "t.mlir").expect("parse directives");
        assert_eq!(exps.len(), 8);
        assert_eq!(exps[0].severity, DiagnosticSeverity::Error);
        assert_eq!(exps[0].target_line, Some(12));
        assert_eq!(exps[0].substring, "next line error");

        assert_eq!(exps[1].severity, DiagnosticSeverity::Warning);
        assert_eq!(exps[1].target_line, Some(12));
        assert!(!exps[1].explicit_offset);

        assert_eq!(exps[2].severity, DiagnosticSeverity::Note);
        assert_eq!(exps[2].target_line, Some(12));

        assert_eq!(exps[3].severity, DiagnosticSeverity::Remark);
        assert_eq!(exps[3].target_line, Some(12));

        assert_eq!(exps[4].severity, DiagnosticSeverity::Error);
        assert_eq!(exps[4].target_line, Some(17));

        assert_eq!(exps[5].severity, DiagnosticSeverity::Note);
        assert_eq!(exps[5].target_line, Some(17));

        assert_eq!(exps[6].severity, DiagnosticSeverity::Error);
        assert_eq!(exps[6].target_line, Some(17));

        assert_eq!(exps[7].severity, DiagnosticSeverity::Error);
        assert_eq!(exps[7].target_line, None);
        assert!(exps[7].explicit_offset);
    }

    #[test]
    fn test_parse_expected_diagnostics_rejects_offset_overflow() {
        let plus_overflow = "// expected-error@+18446744073709551615 {{x}}\nmodule {}\n";
        let err = parse_expected_diagnostics(plus_overflow, 0, "overflow.mlir")
            .expect_err("overflowing @+ offset must fail");
        assert!(err.to_string().contains("overflows line number"));

        let abs_overflow = "// expected-error@18446744073709551615 {{x}}\nmodule {}\n";
        let err = parse_expected_diagnostics(abs_overflow, 10, "overflow.mlir")
            .expect_err("overflowing @abs offset must fail");
        assert!(err.to_string().contains("overflows line number"));
    }

    #[test]
    fn test_parse_expected_diagnostics_rejects_malformed_directives() {
        let missing_open = "// expected-error@+1 missing braces\nmodule {}\n";
        let err = parse_expected_diagnostics(missing_open, 0, "bad.mlir")
            .expect_err("missing {{ must fail");
        assert!(err.to_string().contains("bad.mlir:1"));
        assert!(err.to_string().contains("missing `{{...}}`"));

        let missing_close = "// expected-error {{unterminated\n";
        let err2 = parse_expected_diagnostics(missing_close, 4, "bad.mlir")
            .expect_err("missing }} must fail");
        assert!(err2.to_string().contains("bad.mlir:5"));
        assert!(err2.to_string().contains("missing closing `}}`"));

        let bad_offset = "// expected-error@bogus {{msg}}\n";
        let err3 = parse_expected_diagnostics(bad_offset, 0, "bad.mlir")
            .expect_err("invalid offset must fail");
        assert!(err3.to_string().contains("invalid offset `@bogus`"));

        let underflow = "// expected-error@-2 {{msg}}\n";
        let err4 = parse_expected_diagnostics(underflow, 0, "bad.mlir")
            .expect_err("underflow offset must fail");
        assert!(err4.to_string().contains("before the start of the chunk"));

        // String literal containing `// expected-error` must NOT be treated as a directive.
        let in_str = "  %c = \"foo.bar\"() { msg = \"// expected-error no braces\" } : () -> ()\n";
        let ok = parse_expected_diagnostics(in_str, 0, "ok.mlir").expect("string literal ignored");
        assert!(ok.is_empty());
    }

    #[test]
    fn test_verify_chunk_diagnostics_all_vs_only_expected_and_unlocated() {
        let chunk_text = concat!(
            "// expected-error@+1 {{mismatched operand shapes}}\n",
            "%y = stablehlo.add %a, %b : tensor<4xf32>\n",
        );
        let chunk = InputChunk {
            text: chunk_text,
            line_offset: 5,
        };
        let obs_match = vec![ObservedDiagnostic {
            severity: DiagnosticSeverity::Error,
            line: Some(7),
            message: "Operation `stablehlo.add` has mismatched operand shapes".to_string(),
        }];
        assert!(
            verify_chunk_diagnostics(chunk, "t.mlir", VerifyDiagnosticsArg::All, &obs_match)
                .is_empty()
        );

        // Extra unexpected error fails in `All` mode, passes in `OnlyExpected` mode.
        let obs_extra = vec![
            obs_match[0].clone(),
            ObservedDiagnostic {
                severity: DiagnosticSeverity::Error,
                line: Some(8),
                message: "extra failure".to_string(),
            },
        ];
        let all_failures =
            verify_chunk_diagnostics(chunk, "t.mlir", VerifyDiagnosticsArg::All, &obs_extra);
        assert_eq!(all_failures.len(), 1);
        assert!(all_failures[0].contains("t.mlir:8: unexpected error: extra failure"));

        let only_expected_failures = verify_chunk_diagnostics(
            chunk,
            "t.mlir",
            VerifyDiagnosticsArg::OnlyExpected,
            &obs_extra,
        );
        assert!(only_expected_failures.is_empty());

        // Unproduced expectation fails in both modes.
        let missing =
            verify_chunk_diagnostics(chunk, "t.mlir", VerifyDiagnosticsArg::OnlyExpected, &[]);
        assert_eq!(missing.len(), 1);
        assert!(missing[0].contains("t.mlir:7: expected error not produced"));

        // Unlocated (`Location::Unknown`) diagnostic matches line-less expectation.
        let unloc_chunk = InputChunk {
            text: "// expected-error {{module pass failed}}\nmodule @m {}\n",
            line_offset: 0,
        };
        let unloc_obs = vec![ObservedDiagnostic {
            severity: DiagnosticSeverity::Error,
            line: None,
            message: "Pass `foo` failed: module pass failed".to_string(),
        }];
        assert!(
            verify_chunk_diagnostics(unloc_chunk, "u.mlir", VerifyDiagnosticsArg::All, &unloc_obs)
                .is_empty()
        );
    }
}
