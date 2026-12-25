#![cfg(feature = "cli")]
//! End-to-end CLI tests exercising `castforge` binary commands, Quick Start workflows,
//! stdin/stdout pipelines, and error exit codes.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_castforge")
}

fn repo_file(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn unique_tmp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "castforge_cli_e2e_{prefix}_{}_{seq}.{ext}",
        std::process::id()
    ))
}

fn run_cli(args: &[&str], stdin_data: Option<&str>) -> Output {
    let mut cmd = Command::new(bin_path());
    cmd.args(args);
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn castforge binary");
    if let Some(input) = stdin_data
        && let Some(mut stdin) = child.stdin.take()
    {
        stdin
            .write_all(input.as_bytes())
            .expect("write stdin to castforge");
    }
    child.wait_with_output().expect("wait for castforge")
}

#[test]
fn test_cli_quickstart_commands_succeed() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");
    let surgery = repo_file("examples/weight_surgery.mlir");
    let surgery_s = surgery.to_str().expect("surgery path utf8");

    // 1. opt -p O3 --verify-numerics
    let opt_out = run_cli(&["opt", llama_s, "-p", "O3", "--verify-numerics"], None);
    assert!(
        opt_out.status.success(),
        "opt failed: {}",
        String::from_utf8_lossy(&opt_out.stderr)
    );
    let opt_stdout = String::from_utf8_lossy(&opt_out.stdout);
    assert!(opt_stdout.contains("module @"));
    assert!(opt_stdout.contains("func.func"));

    // 2. chain command
    let chain_out = run_cli(
        &[
            "chain",
            llama_s,
            "-s",
            "fuse-norm | fuse-attention | schedule-loops(size=16,isa=avx2) | codegen-rust",
        ],
        None,
    );
    assert!(
        chain_out.status.success(),
        "chain failed: {}",
        String::from_utf8_lossy(&chain_out.stderr)
    );
    assert!(String::from_utf8_lossy(&chain_out.stdout).contains("pub fn "));

    // 3. autotune --arch h100
    let auto_out = run_cli(&["autotune", llama_s, "-p", "O3", "--arch", "h100"], None);
    assert!(
        auto_out.status.success(),
        "autotune failed: {}",
        String::from_utf8_lossy(&auto_out.stderr)
    );

    // 4. export --format gguf
    let tmp_gguf = unique_tmp_path("model", "gguf");
    let tmp_gguf_s = tmp_gguf.to_str().expect("tmp_gguf utf8");
    let exp_out = run_cli(
        &[
            "export", llama_s, "-p", "O2", "--format", "gguf", "-o", tmp_gguf_s,
        ],
        None,
    );
    assert!(
        exp_out.status.success(),
        "export gguf failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    let gguf_bytes = fs::read(&tmp_gguf).expect("read exported gguf");
    let _ = fs::remove_file(&tmp_gguf);
    assert!(gguf_bytes.starts_with(b"GGUF"));

    // 5. viz --format html
    let tmp_html = unique_tmp_path("trace", "html");
    let tmp_html_s = tmp_html.to_str().expect("tmp_html utf8");
    let viz_out = run_cli(
        &[
            "viz",
            surgery_s,
            "-p",
            "merge-weights(method=slerp,t=0.5),quantize(bits=8)",
            "--format",
            "html",
            "-o",
            tmp_html_s,
        ],
        None,
    );
    assert!(
        viz_out.status.success(),
        "viz html failed: {}",
        String::from_utf8_lossy(&viz_out.stderr)
    );
    let html_str = fs::read_to_string(&tmp_html).expect("read exported html");
    let _ = fs::remove_file(&tmp_html);
    assert!(html_str.contains("<!DOCTYPE html>"));
    assert_eq!(html_str.matches("</script>").count(), 1);

    // 6. list-passes --tree
    let list_out = run_cli(&["list-passes", "--tree"], None);
    assert!(list_out.status.success());
    let list_stdout = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_stdout.contains("O3"));
    assert!(list_stdout.contains("optimize-serving"));

    // 7. Stdin -> stdout composition (fuse-norm | codegen -t c)
    let llama_src = fs::read_to_string(&llama).expect("read llama_block.mlir");
    let pipe_1 = run_cli(&["fuse-norm", "-"], Some(&llama_src));
    assert!(
        pipe_1.status.success(),
        "fuse-norm stdin failed: {}",
        String::from_utf8_lossy(&pipe_1.stderr)
    );
    let stage1_mlir = String::from_utf8(pipe_1.stdout).expect("utf8 mlir");
    let pipe_2 = run_cli(&["codegen", "-", "-t", "c"], Some(&stage1_mlir));
    assert!(
        pipe_2.status.success(),
        "codegen stdin failed: {}",
        String::from_utf8_lossy(&pipe_2.stderr)
    );
    assert!(String::from_utf8_lossy(&pipe_2.stdout).contains("#include <math.h>"));
}

#[test]
fn test_cli_negative_error_cases() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    let bad_pass = run_cli(&["opt", llama_s, "-p", "nonexistent-pass"], None);
    assert!(!bad_pass.status.success());
    assert!(String::from_utf8_lossy(&bad_pass.stderr).contains("Unknown pass"));

    let bad_target = run_cli(&["codegen", llama_s, "-t", "ptx"], None);
    assert!(!bad_target.status.success());
    assert!(String::from_utf8_lossy(&bad_target.stderr).contains("Unknown codegen target"));

    let bad_arch = run_cli(&["autotune", llama_s, "--arch", "unknown-gpu"], None);
    assert!(!bad_arch.status.success());
    assert!(String::from_utf8_lossy(&bad_arch.stderr).contains("Unknown hardware architecture"));

    let missing_file = run_cli(&["opt", "/nonexistent/castforge_missing_model.mlir"], None);
    assert!(!missing_file.status.success());

    // Mistyped built-in subcommands fail immediately without reading stdin and suggest closest
    // subcommand.
    let typo_sub = run_cli(&["codgen"], None);
    assert!(!typo_sub.status.success());
    let typo_sub_err = String::from_utf8_lossy(&typo_sub.stderr);
    assert!(
        typo_sub_err.contains("Did you mean subcommand `codegen`"),
        "got stderr: {typo_sub_err}"
    );

    let typo_sub_flags = run_cli(&["codgen", llama_s, "-t", "rust"], None);
    assert!(!typo_sub_flags.status.success());
    let typo_sub_flags_err = String::from_utf8_lossy(&typo_sub_flags.stderr);
    assert!(
        typo_sub_flags_err.contains("Did you mean subcommand `codegen`"),
        "got stderr: {typo_sub_flags_err}"
    );

    let typo_alias = run_cli(&["targetz"], None);
    assert!(!typo_alias.status.success());
    let typo_alias_err = String::from_utf8_lossy(&typo_alias.stderr);
    assert!(
        typo_alias_err.contains("Did you mean subcommand `targets`"),
        "got stderr: {typo_alias_err}"
    );

    // Mistyped direct pass fails immediately without reading stdin and suggests closest pass.
    let typo_pass = run_cli(&["canoniclize"], None);
    assert!(!typo_pass.status.success());
    let typo_pass_err = String::from_utf8_lossy(&typo_pass.stderr);
    assert!(
        typo_pass_err.contains("Did you mean") && typo_pass_err.contains("`canonicalize`"),
        "got stderr: {typo_pass_err}"
    );
}
