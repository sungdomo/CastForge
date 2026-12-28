//! CLI source-labeling, input chunk splitting, and MLIR parse-error diagnostic helpers.

use crate::cli::read_input_bytes;
use crate::ir::{
    Module, is_mlir_bytecode, parse_mlir, parse_mlir_bytecode, render_parse_error_with_line_offset,
    should_use_color,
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
    let use_color = should_use_color(std::io::stderr().is_terminal());
    parse_mlir(src).map_err(|err| {
        anyhow::anyhow!(
            "{}",
            render_parse_error_with_line_offset(&label, src, &err, use_color, line_offset)
        )
    })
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
}
