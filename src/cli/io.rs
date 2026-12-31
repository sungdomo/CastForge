//! Shared file, terminal-guarded stdin input, and `BrokenPipe`-safe stdout output helpers for
//! `castforge` CLI subcommands.

use anyhow::{Context, Result};
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

/// Reads raw bytes from `input`, or from stdin when `input` is `None` or `"-"`.
///
/// Fails immediately with usage guidance when `input` is omitted and stdin is an interactive
/// terminal; explicit `"-"` still reads from stdin even on a terminal.
pub(crate) fn read_input_bytes(input: Option<&PathBuf>) -> Result<Vec<u8>> {
    let stdin = std::io::stdin();
    let is_tty = stdin.is_terminal();
    read_input_bytes_with(input, is_tty, &mut stdin.lock())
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

pub(crate) fn open_exclusive_temp(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

/// Atomically writes `bytes` to `path` via an exclusively created sibling temporary file.
pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    const MAX_TMP_ATTEMPTS: usize = 64;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    let (tmp_path, mut file) = (|| -> std::io::Result<(PathBuf, fs::File)> {
        for _ in 0..MAX_TMP_ATTEMPTS {
            let mut rand_bytes = [0u8; 16];
            getrandom::fill(&mut rand_bytes)
                .map_err(|err| std::io::Error::other(err.to_string()))?;
            let rand_id = u128::from_ne_bytes(rand_bytes);
            let candidate = parent.join(format!(".{fname}.castforge_tmp.{rand_id:032x}"));
            match open_exclusive_temp(&candidate) {
                Ok(file) => return Ok((candidate, file)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to create unique temporary file",
        ))
    })()
    .with_context(|| format!("Failed to write {}", path.display()))?;

    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res.with_context(|| format!("Failed to write {}", path.display()))
}

/// Writes text to `output` atomically, or to locked stdout when `output` is `None`.
///
/// Suppresses `std::io::ErrorKind::BrokenPipe` on both write and flush so piping CLI output to
/// downstream readers that close early exits cleanly, while propagating any other I/O error.
pub(crate) fn write_text_output(output: Option<&PathBuf>, content: &str) -> Result<()> {
    if let Some(out_path) = output {
        atomic_write_bytes(out_path, content.as_bytes())?;
    } else {
        let mut stdout = std::io::stdout().lock();
        write_text_to_writer(&mut stdout, content)?;
    }
    Ok(())
}

fn write_text_to_writer<W: Write>(writer: &mut W, content: &str) -> Result<()> {
    if let Err(err) = writer.write_all(content.as_bytes()) {
        if err.kind() != std::io::ErrorKind::BrokenPipe {
            return Err(err).context("Failed to write to stdout");
        }
        return Ok(());
    }
    if let Err(err) = writer.flush()
        && err.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(err).context("Failed to flush stdout");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{read_input_bytes_with, write_text_to_writer};
    use std::io::{self, Cursor, ErrorKind, Write};
    use std::path::PathBuf;

    struct FailingWriter {
        write_err: Option<ErrorKind>,
        flush_err: Option<ErrorKind>,
        buf: Vec<u8>,
        flushed: bool,
    }

    impl FailingWriter {
        fn new(write_err: Option<ErrorKind>, flush_err: Option<ErrorKind>) -> Self {
            Self {
                write_err,
                flush_err,
                buf: Vec::new(),
                flushed: false,
            }
        }
    }

    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(kind) = self.write_err {
                return Err(io::Error::new(kind, "injected write error"));
            }
            self.buf.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushed = true;
            if let Some(kind) = self.flush_err {
                return Err(io::Error::new(kind, "injected flush error"));
            }
            Ok(())
        }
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
        let mut bin_cursor = Cursor::new(b"\x00\x01GGUF".as_slice());
        let bytes = read_input_bytes_with(Some(&dash), true, &mut bin_cursor)
            .expect("explicit `-` binary read on terminal should succeed");
        assert_eq!(bytes, b"\x00\x01GGUF");
    }

    #[test]
    fn test_read_input_piped_stdin_reads_without_path() {
        let mut bin_cursor = Cursor::new(b"\x93NUMPY".as_slice());
        let bytes = read_input_bytes_with(None, false, &mut bin_cursor)
            .expect("piped binary read should succeed");
        assert_eq!(bytes, b"\x93NUMPY");
    }

    #[test]
    fn test_write_text_to_writer_flushes_and_suppresses_broken_pipe() {
        let mut ok_writer = FailingWriter::new(None, None);
        write_text_to_writer(&mut ok_writer, "hello\n").expect("normal write should succeed");
        assert_eq!(ok_writer.buf, b"hello\n");
        assert!(ok_writer.flushed, "write_text_output must flush stdout");

        let mut broken_write = FailingWriter::new(Some(ErrorKind::BrokenPipe), None);
        write_text_to_writer(&mut broken_write, "hello\n")
            .expect("BrokenPipe on write must return Ok(())");

        let mut broken_flush = FailingWriter::new(None, Some(ErrorKind::BrokenPipe));
        write_text_to_writer(&mut broken_flush, "hello\n")
            .expect("BrokenPipe on flush must return Ok(())");
    }

    #[test]
    fn test_write_text_to_writer_propagates_non_broken_pipe_errors() {
        let mut write_denied = FailingWriter::new(Some(ErrorKind::PermissionDenied), None);
        let err = write_text_to_writer(&mut write_denied, "hello\n")
            .expect_err("PermissionDenied on write must return Err");
        assert!(
            err.to_string().contains("Failed to write to stdout"),
            "unexpected error: {err}"
        );

        let mut flush_denied = FailingWriter::new(None, Some(ErrorKind::PermissionDenied));
        let err = write_text_to_writer(&mut flush_denied, "hello\n")
            .expect_err("PermissionDenied on flush must return Err");
        assert!(
            err.to_string().contains("Failed to flush stdout"),
            "unexpected error: {err}"
        );
    }
}
