//! Shared file and terminal-guarded stdin input helpers for `castforge` CLI subcommands.

use anyhow::{Context, Result};
use std::fs;
use std::io::{IsTerminal, Read};
use std::path::PathBuf;

/// Reads UTF-8 text from `input`, or from stdin when `input` is `None` or `"-"`.
///
/// Fails immediately with usage guidance when `input` is omitted and stdin is an interactive
/// terminal; explicit `"-"` still reads from stdin even on a terminal.
pub(crate) fn read_input_text(input: Option<&PathBuf>) -> Result<String> {
    let stdin = std::io::stdin();
    let is_tty = stdin.is_terminal();
    read_input_text_with(input, is_tty, &mut stdin.lock())
}

/// Reads raw bytes from `input`, or from stdin when `input` is `None` or `"-"`.
///
/// Fails immediately with usage guidance when `input` is omitted and stdin is an interactive
/// terminal; explicit `"-"` still reads from stdin even on a terminal.
pub(crate) fn read_input_bytes(input: Option<&PathBuf>) -> Result<Vec<u8>> {
    let stdin = std::io::stdin();
    let is_tty = stdin.is_terminal();
    read_input_bytes_with(input, is_tty, &mut stdin.lock())
}

fn read_input_text_with<R: Read>(
    input: Option<&PathBuf>,
    stdin_is_terminal: bool,
    reader: &mut R,
) -> Result<String> {
    match input {
        Some(path) if path.as_os_str() != "-" => {
            fs::read_to_string(path).with_context(|| format!("Failed to read {}", path.display()))
        }
        other => {
            if other.is_none() && stdin_is_terminal {
                anyhow::bail!(
                    "No input file specified and stdin is an interactive terminal \
                     (pass a file path or `-` to read from stdin)"
                );
            }
            let mut buf = String::new();
            reader
                .read_to_string(&mut buf)
                .context("Failed to read from stdin")?;
            Ok(buf)
        }
    }
}

fn read_input_bytes_with<R: Read>(
    input: Option<&PathBuf>,
    stdin_is_terminal: bool,
    reader: &mut R,
) -> Result<Vec<u8>> {
    match input {
        Some(path) if path.as_os_str() != "-" => {
            fs::read(path).with_context(|| format!("Failed to read {}", path.display()))
        }
        other => {
            if other.is_none() && stdin_is_terminal {
                anyhow::bail!(
                    "No input file specified and stdin is an interactive terminal \
                     (pass a file path or `-` to read from stdin)"
                );
            }
            let mut buf = Vec::new();
            reader
                .read_to_end(&mut buf)
                .context("Failed to read from stdin")?;
            Ok(buf)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{read_input_bytes_with, read_input_text_with};
    use std::io::Cursor;
    use std::path::PathBuf;

    #[test]
    fn test_read_input_text_rejects_missing_input_on_terminal() {
        let mut cursor = Cursor::new(b"ignored".as_slice());
        let err = read_input_text_with(None, true, &mut cursor)
            .expect_err("omitted input on terminal should fail");
        let msg = err.to_string();
        assert!(msg.contains("interactive terminal"), "unexpected: {msg}");
        assert!(msg.contains("`-`"), "unexpected: {msg}");
    }

    #[test]
    fn test_read_input_bytes_rejects_missing_input_on_terminal() {
        let mut cursor = Cursor::new(b"GGUF".as_slice());
        let err = read_input_bytes_with(None, true, &mut cursor)
            .expect_err("omitted binary input on terminal should fail");
        let msg = err.to_string();
        assert!(msg.contains("interactive terminal"), "unexpected: {msg}");
        assert!(msg.contains("`-`"), "unexpected: {msg}");
    }

    #[test]
    fn test_read_input_explicit_dash_reads_even_on_terminal() {
        let dash = PathBuf::from("-");
        let mut text_cursor = Cursor::new(b"module @m {}".as_slice());
        let text = read_input_text_with(Some(&dash), true, &mut text_cursor)
            .expect("explicit `-` text read on terminal should succeed");
        assert_eq!(text, "module @m {}");

        let mut bin_cursor = Cursor::new(b"\x00\x01GGUF".as_slice());
        let bytes = read_input_bytes_with(Some(&dash), true, &mut bin_cursor)
            .expect("explicit `-` binary read on terminal should succeed");
        assert_eq!(bytes, b"\x00\x01GGUF");
    }

    #[test]
    fn test_read_input_piped_stdin_reads_without_path() {
        let mut text_cursor = Cursor::new(b"module @piped {}".as_slice());
        let text = read_input_text_with(None, false, &mut text_cursor)
            .expect("piped text read should succeed");
        assert_eq!(text, "module @piped {}");

        let mut bin_cursor = Cursor::new(b"\x93NUMPY".as_slice());
        let bytes = read_input_bytes_with(None, false, &mut bin_cursor)
            .expect("piped binary read should succeed");
        assert_eq!(bytes, b"\x93NUMPY");
    }
}
