//! Zero-dependency source diagnostic renderer for MLIR parse errors (`castforge_ir::diagnostic`).

use crate::parser::{ParseError, Span};
use std::ffi::OsStr;
use std::fmt::Write as _;

const TAB_WIDTH: usize = 4;

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_BOLD_RED: &str = "\x1b[1;31m";
const ANSI_BOLD_BLUE: &str = "\x1b[1;34m";

/// Policy controlling whether ANSI color escape codes are emitted in diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorChoice {
    /// Automatically detect color support from environment variables and terminal status.
    #[default]
    Auto,
    /// Always emit ANSI color escape codes, overriding environment variables and terminal status.
    Always,
    /// Never emit ANSI color escape codes, overriding environment variables and terminal status.
    Never,
}

/// Returns `true` when ANSI color output is permitted under [`ColorChoice::Auto`] (following
/// `NO_COLOR`, `CLICOLOR`, `CLICOLOR_FORCE`, `FORCE_COLOR`, and terminal status).
pub fn should_use_color(is_terminal: bool) -> bool {
    should_use_color_for_choice(ColorChoice::Auto, is_terminal)
}

/// Returns `true` when ANSI color output should be enabled for the given [`ColorChoice`] and
/// terminal status.
///
/// In [`ColorChoice::Auto`] mode:
/// - A present, non-empty `NO_COLOR` disables color (per <https://no-color.org/>).
/// - Otherwise, a non-empty `CLICOLOR_FORCE` or `FORCE_COLOR` whose value is not `"0"` enables
///   color even when `is_terminal` is `false` or `CLICOLOR=0`.
/// - Otherwise, `CLICOLOR=0` disables color.
/// - Otherwise, color follows `is_terminal`.
pub fn should_use_color_for_choice(choice: ColorChoice, is_terminal: bool) -> bool {
    should_use_color_with(
        choice,
        is_terminal,
        std::env::var_os("NO_COLOR").as_deref(),
        std::env::var_os("CLICOLOR").as_deref(),
        std::env::var_os("CLICOLOR_FORCE").as_deref(),
        std::env::var_os("FORCE_COLOR").as_deref(),
    )
}

fn env_var_forces_color(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != OsStr::new("0"))
}

fn should_use_color_with(
    choice: ColorChoice,
    is_terminal: bool,
    no_color: Option<&OsStr>,
    clicolor: Option<&OsStr>,
    clicolor_force: Option<&OsStr>,
    force_color: Option<&OsStr>,
) -> bool {
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => {
            if no_color.is_some_and(|v| !v.is_empty()) {
                false
            } else if env_var_forces_color(clicolor_force) || env_var_forces_color(force_color) {
                true
            } else if clicolor == Some(OsStr::new("0")) {
                false
            } else {
                is_terminal
            }
        }
    }
}

/// Renders a [`ParseError`] against `src` with `source_name` (a file path or `<stdin>`) without
/// ANSI color escape codes.
pub fn render_parse_error(source_name: &str, src: &str, err: &ParseError) -> String {
    render_parse_error_with_color(source_name, src, err, false)
}

/// Renders a [`ParseError`] against `src` with `source_name` (a file path or `<stdin>`),
/// optionally applying ANSI color escape codes when `use_color` is `true`.
pub fn render_parse_error_with_color(
    source_name: &str,
    src: &str,
    err: &ParseError,
    use_color: bool,
) -> String {
    render_parse_error_with_line_offset(source_name, src, err, use_color, 0)
}

/// Renders a [`ParseError`] against `src` with `source_name` (a file path or `<stdin>`),
/// adding a 0-based `line_offset` to displayed line numbers while indexing `src` with chunk-local
/// line numbers.
pub fn render_parse_error_with_line_offset(
    source_name: &str,
    src: &str,
    err: &ParseError,
    use_color: bool,
    line_offset: usize,
) -> String {
    render_span_snippet_with_line_offset(
        source_name,
        src,
        err.span(),
        &err.message(),
        use_color,
        line_offset,
    )
}

/// Renders a formatted diagnostic header, numbered source line, and multi-character caret
/// underline for `span` inside `src`.
pub fn render_span_snippet(
    source_name: &str,
    src: &str,
    span: Span,
    message: &str,
    use_color: bool,
) -> String {
    render_span_snippet_with_line_offset(source_name, src, span, message, use_color, 0)
}

/// Renders a formatted diagnostic header, numbered source line, and multi-character caret
/// underline for `span` inside `src`, adding a 0-based `line_offset` to the displayed line
/// number while looking up the snippet line using the chunk-local line number.
pub fn render_span_snippet_with_line_offset(
    source_name: &str,
    src: &str,
    span: Span,
    message: &str,
    use_color: bool,
    line_offset: usize,
) -> String {
    let local_line_no = span.line.max(1);
    let display_line_no = local_line_no.saturating_add(line_offset);
    let col_no = span.col.max(1);

    let (red, blue, reset) = if use_color {
        (ANSI_BOLD_RED, ANSI_BOLD_BLUE, ANSI_RESET)
    } else {
        ("", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(out, "{red}error{reset}: {message}");

    let line_info = find_line_bounds(src, local_line_no);
    let gutter_width = display_line_no.to_string().len();
    let pad = " ".repeat(gutter_width);

    let _ = write!(
        out,
        "{pad}{blue}-->{reset} {source_name}:{display_line_no}:{col_no}"
    );

    let Some((line_start, line_end)) = line_info else {
        return out;
    };

    let raw_line = &src[line_start..line_end];
    let display_line = expand_tabs(raw_line);

    let (caret_offset, caret_len) = compute_caret_range(src, raw_line, line_start, line_end, span);
    let caret_pad = " ".repeat(caret_offset);
    let carets = "^".repeat(caret_len.max(1));

    let _ = write!(
        out,
        "\n{pad} {blue}|{reset}\n\
         {blue}{display_line_no:>gutter_width$} |{reset} {display_line}\n\
         {pad} {blue}|{reset} {caret_pad}{red}{carets}{reset}",
    );
    out
}

/// Finds the `(start_byte, end_byte)` of the 1-based `target_line` in `src`, stripping any
/// trailing `\r` or `\n`. Handles EOF spans on a trailing newline cleanly.
fn find_line_bounds(src: &str, target_line: usize) -> Option<(usize, usize)> {
    if src.is_empty() {
        return (target_line == 1).then_some((0, 0));
    }

    let bytes = src.as_bytes();
    let mut cur_line = 1usize;
    let mut line_start = 0usize;

    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            if cur_line == target_line {
                let mut line_end = idx;
                if line_end > line_start && bytes[line_end - 1] == b'\r' {
                    line_end -= 1;
                }
                return Some((line_start, line_end));
            }
            cur_line += 1;
            line_start = idx + 1;
        }
    }

    if cur_line == target_line {
        let mut line_end = bytes.len();
        if line_end > line_start && bytes[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        return Some((line_start, line_end));
    }

    None
}

fn clamp_floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn clamp_ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn display_width(s: &str) -> usize {
    s.chars()
        .map(|ch| if ch == '\t' { TAB_WIDTH } else { 1 })
        .sum()
}

fn expand_tabs(s: &str) -> String {
    if !s.contains('\t') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        if ch == '\t' {
            for _ in 0..TAB_WIDTH {
                out.push(' ');
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn compute_caret_range(
    src: &str,
    raw_line: &str,
    line_start: usize,
    line_end: usize,
    span: Span,
) -> (usize, usize) {
    let start_in_src = clamp_floor_char_boundary(src, span.start);
    let end_in_src = clamp_ceil_char_boundary(src, span.end).max(start_in_src);

    if start_in_src >= line_start && start_in_src <= line_end {
        let rel_start = start_in_src - line_start;
        let rel_end = end_in_src.min(line_end).saturating_sub(line_start);
        let prefix = &raw_line[..rel_start];
        let token = &raw_line[rel_start..rel_end.max(rel_start)];
        let offset = display_width(prefix);
        let len = display_width(token).max(1);
        return (offset, len);
    }

    // Fallback to 1-based column coordinate if byte offsets fall outside this line.
    let target_chars = span.col.saturating_sub(1);
    let prefix_width: usize = raw_line
        .chars()
        .take(target_chars)
        .map(|ch| if ch == '\t' { TAB_WIDTH } else { 1 })
        .sum();
    (prefix_width, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_mlir;

    #[test]
    fn test_render_multi_char_token_underline() {
        let src = concat!(
            "module @bad {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.add %x, %x, bogus_kw : tensor<4xf32>\n",
            "    return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let err = parse_mlir(src).expect_err("bogus_kw must fail");
        let rendered = render_parse_error("model.mlir", src, &err);
        assert!(rendered.contains("--> model.mlir:3:32"));
        assert!(rendered.contains("3 |     %y = stablehlo.add %x, %x, bogus_kw : tensor<4xf32>"));
        assert!(rendered.contains("^^^^^^^^"));
        assert!(!rendered.contains("\x1b["));
    }

    #[test]
    fn test_render_multibyte_utf8_tabs_crlf_and_eof() {
        // Multi-byte UTF-8 and tabs with CRLF line endings
        let src = concat!(
            "module @m {\r\n",
            "\t// café 🚀\r\n",
            "\t%y = stablehlo.add %x, %missing : tensor<4xf32>\r\n",
            "}\r\n",
        );
        let span = Span {
            line: 3,
            col: 25,
            start: src.find("%missing").expect("find %missing"),
            end: src.find("%missing").expect("find %missing") + "%missing".len(),
        };
        let rendered = render_span_snippet(
            "<stdin>",
            src,
            span,
            "Undefined SSA value `%missing`",
            false,
        );
        assert!(rendered.contains("--> <stdin>:3:25"));
        assert!(!rendered.contains('\r'));
        assert!(rendered.contains("^^^^^^^^"));

        // Multi-byte character before token on the same line
        let utf8_line = "module @m { \"héllo🚀\" bogus_tok }";
        let tok_start = utf8_line.find("bogus_tok").expect("find bogus_tok");
        let utf8_span = Span {
            line: 1,
            col: utf8_line[..tok_start].chars().count() + 1,
            start: tok_start,
            end: tok_start + "bogus_tok".len(),
        };
        let utf8_rendered = render_span_snippet("utf8.mlir", utf8_line, utf8_span, "bad", false);
        assert!(utf8_rendered.contains("^^^^^^^^^"));

        // End-of-file span on empty and non-empty source
        let eof_src = "module @unclosed {\n";
        let eof_span = Span {
            line: 2,
            col: 1,
            start: eof_src.len(),
            end: eof_src.len(),
        };
        let eof_rendered =
            render_span_snippet("eof.mlir", eof_src, eof_span, "Unexpected EOF", false);
        assert!(eof_rendered.contains("--> eof.mlir:2:1"));
        assert!(eof_rendered.contains('^'));

        let empty_rendered = render_span_snippet(
            "<stdin>",
            "",
            Span {
                line: 1,
                col: 1,
                start: 0,
                end: 0,
            },
            "Empty input",
            false,
        );
        assert!(empty_rendered.contains("--> <stdin>:1:1"));
    }

    #[test]
    fn test_color_policy_respects_tty_and_no_color() {
        // Default Auto mode follows TTY when no env vars are set.
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            None,
            None,
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            true,
            None,
            None,
            None,
            None,
        ));

        // Non-empty NO_COLOR disables color; empty NO_COLOR="" does not (no-color.org).
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            true,
            Some(OsStr::new("1")),
            None,
            None,
            None,
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            true,
            Some(OsStr::new("")),
            None,
            None,
            None,
        ));
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            Some(OsStr::new("")),
            None,
            None,
            None,
        ));

        // CLICOLOR=0 disables color in Auto mode even on a TTY; non-"0" values follow TTY.
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            true,
            None,
            Some(OsStr::new("0")),
            None,
            None,
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            true,
            None,
            Some(OsStr::new("1")),
            None,
            None,
        ));
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            Some(OsStr::new("1")),
            None,
            None,
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            true,
            None,
            Some(OsStr::new("")),
            None,
            None,
        ));

        // CLICOLOR_FORCE and FORCE_COLOR enable color on non-TTY (and override CLICOLOR=0)
        // unless empty or "0".
        assert!(should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            Some(OsStr::new("1")),
            None,
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            true,
            None,
            Some(OsStr::new("0")),
            Some(OsStr::new("1")),
            None,
        ));
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            Some(OsStr::new("0")),
            None,
        ));
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            Some(OsStr::new("")),
            None,
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            None,
            Some(OsStr::new("1")),
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            true,
            None,
            Some(OsStr::new("0")),
            None,
            Some(OsStr::new("1")),
        ));
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            None,
            Some(OsStr::new("0")),
        ));
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            false,
            None,
            None,
            None,
            Some(OsStr::new("")),
        ));

        // Non-empty NO_COLOR takes precedence over CLICOLOR_FORCE/FORCE_COLOR in Auto mode,
        // while empty NO_COLOR="" allows force vars to enable color.
        assert!(!should_use_color_with(
            ColorChoice::Auto,
            true,
            Some(OsStr::new("1")),
            None,
            Some(OsStr::new("1")),
            Some(OsStr::new("1")),
        ));
        assert!(should_use_color_with(
            ColorChoice::Auto,
            false,
            Some(OsStr::new("")),
            None,
            Some(OsStr::new("1")),
            None,
        ));

        // Explicit Always / Never override env vars and TTY state.
        assert!(should_use_color_with(
            ColorChoice::Always,
            false,
            Some(OsStr::new("1")),
            Some(OsStr::new("0")),
            None,
            None,
        ));
        assert!(!should_use_color_with(
            ColorChoice::Never,
            true,
            None,
            Some(OsStr::new("1")),
            Some(OsStr::new("1")),
            Some(OsStr::new("1")),
        ));
    }

    #[test]
    fn test_render_parse_error_with_line_offset() {
        let chunk = concat!(
            "module @second {\n",
            "  func.func @g(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.add %x, %x, bad_tok : tensor<4xf32>\n",
            "    return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let err = parse_mlir(chunk).expect_err("bad_tok must fail");
        let rendered = render_parse_error_with_line_offset("multi.mlir", chunk, &err, false, 10);
        assert!(rendered.contains("--> multi.mlir:13:32"));
        assert!(rendered.contains("13 |     %y = stablehlo.add %x, %x, bad_tok : tensor<4xf32>"));
        assert!(rendered.contains("   |                                ^^^^^^^"));
        assert!(!rendered.contains("\x1b["));
    }
}
