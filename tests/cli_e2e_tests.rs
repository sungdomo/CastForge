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
}

#[test]
fn test_cli_opt_instrumentation_and_verify_each_flags() {
    let sample_mlir = r#"
module @inst_test {
  func.func @main(%arg0: tensor<4x8xf32>, %bias: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %t1 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
    %t2 = stablehlo.transpose %t1, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
    %sum = stablehlo.add %t2, %bias : tensor<4x8xf32>
    %dup = stablehlo.add %t2, %bias : tensor<4x8xf32>
    %dead = stablehlo.multiply %dup, %bias : tensor<4x8xf32>
    return %sum : tensor<4x8xf32>
  }
}
"#;

    // 1. --print-ir-before-all and --print-ir-after-all stream to stderr while stdout stays clean.
    let all_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "fold-views,cse,dce",
            "--print-ir-before-all",
            "--print-ir-after-all",
        ],
        Some(sample_mlir),
    );
    assert!(
        all_out.status.success(),
        "opt failed: {}",
        String::from_utf8_lossy(&all_out.stderr)
    );
    let all_stdout = String::from_utf8_lossy(&all_out.stdout);
    let all_stderr = String::from_utf8_lossy(&all_out.stderr);
    assert!(all_stdout.contains("module @inst_test"));
    assert!(!all_stdout.contains("IR Dump"));
    for pass in ["fold-views", "cse", "dce"] {
        assert!(all_stderr.contains(&format!("// -----// IR Dump Before {pass} //----- //")));
        assert!(all_stderr.contains(&format!("// -----// IR Dump After {pass} //----- //")));
    }

    // 2. --print-ir-after-change prints IR only for passes where changed == true.
    let change_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "fold-views,fold-views",
            "--print-ir-after-change",
        ],
        Some(sample_mlir),
    );
    assert!(change_out.status.success());
    let change_stderr = String::from_utf8_lossy(&change_out.stderr);
    assert_eq!(
        change_stderr
            .matches("// -----// IR Dump After fold-views //----- //")
            .count(),
        1
    );

    // 3. Combined --print-ir-before=cse, --pass-timing, --telemetry-json, and --generic.
    let tmp_tel = unique_tmp_path("telemetry", "json");
    let tmp_tel_s = tmp_tel.to_str().expect("tmp_tel utf8");
    let combo_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "fold-views,cse,dce",
            "--print-ir-before=cse",
            "--pass-timing",
            "--telemetry-json",
            tmp_tel_s,
            "--generic",
        ],
        Some(sample_mlir),
    );
    assert!(
        combo_out.status.success(),
        "combo opt failed: {}",
        String::from_utf8_lossy(&combo_out.stderr)
    );
    let combo_stderr = String::from_utf8_lossy(&combo_out.stderr);
    let combo_stdout = String::from_utf8_lossy(&combo_out.stdout);
    assert!(combo_stderr.contains("// -----// IR Dump Before cse //----- //"));
    assert!(combo_stderr.contains("\"stablehlo.add\""));
    assert!(combo_stderr.contains("CastForge Pass Execution Timing"));
    assert!(!combo_stdout.contains("IR Dump"));
    assert!(!combo_stdout.contains("CastForge Pass Execution Timing"));

    let tel_str = fs::read_to_string(&tmp_tel).expect("read telemetry json");
    let _ = fs::remove_file(&tmp_tel);
    let tel_val: serde_json::Value = serde_json::from_str(&tel_str).expect("valid telemetry json");
    let tel_arr = tel_val.as_array().expect("telemetry json array");
    assert_eq!(tel_arr.len(), 3);
    assert_eq!(tel_arr[0]["pass_name"], "fold-views");
    assert_eq!(tel_arr[1]["pass_name"], "cse");
    assert_eq!(tel_arr[2]["pass_name"], "dce");

    // 4. --verify-each precedence and flushing --print-ir-before on verification failure.
    let bad_call_mlir = r#"
module @bad_verify {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = func.call @missing_callee(%x) : (tensor<4xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;
    let fail_verify = run_cli(
        &["opt", "-", "-p", "dce", "--print-ir-before=dce"],
        Some(bad_call_mlir),
    );
    assert!(!fail_verify.status.success());
    let fail_stderr = String::from_utf8_lossy(&fail_verify.stderr);
    assert!(fail_stderr.contains("// -----// IR Dump Before dce //----- //"));
    assert!(fail_stderr.contains("IR verification failed after pass `dce`"));

    let skip_verify = run_cli(
        &["opt", "-", "-p", "dce", "--verify-each=false"],
        Some(bad_call_mlir),
    );
    assert!(
        skip_verify.status.success(),
        "--verify-each=false failed: {}",
        String::from_utf8_lossy(&skip_verify.stderr)
    );

    // TOML config with verify_after_each_pass = false remains authoritative without --verify-each.
    let tmp_cfg = unique_tmp_path("pipeline", "toml");
    let tmp_cfg_s = tmp_cfg.to_str().expect("tmp_cfg utf8");
    fs::write(
        &tmp_cfg,
        "[settings]\nverify_after_each_pass = false\n\n[[pipeline]]\npass = \"dce\"\n",
    )
    .expect("write pipeline toml");

    let cfg_ok = run_cli(&["opt", "-", "--config", tmp_cfg_s], Some(bad_call_mlir));
    assert!(
        cfg_ok.status.success(),
        "config with verify_after_each_pass=false failed: {}",
        String::from_utf8_lossy(&cfg_ok.stderr)
    );

    let cfg_override = run_cli(
        &["opt", "-", "--config", tmp_cfg_s, "--verify-each=true"],
        Some(bad_call_mlir),
    );
    let _ = fs::remove_file(&tmp_cfg);
    assert!(!cfg_override.status.success());
    assert!(
        String::from_utf8_lossy(&cfg_override.stderr)
            .contains("IR verification failed after pass `dce`")
    );

    // 5. Pass name validation: unknown pass errors; valid unscheduled pass warns.
    let bad_flag_pass = run_cli(
        &["opt", "-", "-p", "dce", "--print-ir-before=not-a-pass"],
        Some(sample_mlir),
    );
    assert!(!bad_flag_pass.status.success());
    assert!(
        String::from_utf8_lossy(&bad_flag_pass.stderr)
            .contains("Unknown pass `not-a-pass` in --print-ir-before")
    );

    let unsched_pass = run_cli(
        &["opt", "-", "-p", "dce", "--print-ir-after=cse"],
        Some(sample_mlir),
    );
    assert!(unsched_pass.status.success());
    assert!(
        String::from_utf8_lossy(&unsched_pass.stderr)
            .contains("Pass `cse` specified in --print-ir-after is not scheduled")
    );
}

#[cfg(unix)]
#[test]
fn test_cli_opt_output_resists_predictable_temp_symlink() {
    use std::os::unix::fs::PermissionsExt;

    let run_dir = unique_tmp_path("symlink_e2e", "dir");
    fs::create_dir_all(&run_dir).expect("create e2e temp dir");
    let canary = run_dir.join("target_marker.txt");
    let out_file = run_dir.join("marker_out.mlir");
    let input_mlir = repo_file("examples/mlp_redundant.mlir");

    fs::write(&canary, b"CANARY_SECRET").expect("write canary");

    let output = Command::new("bash")
        .arg("-c")
        .arg(
            r#"set -euo pipefail
PID="$$"
ln -s "$1" "$2/.marker_out.mlir.castforge_tmp.${PID}.0"
exec "$3" opt "$4" -o "$5""#,
        )
        .arg("--")
        .arg(&canary)
        .arg(&run_dir)
        .arg(bin_path())
        .arg(&input_mlir)
        .arg(&out_file)
        .output()
        .expect("run bash symlink test");

    assert!(
        output.status.success(),
        "castforge opt failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        fs::read(&canary).expect("read canary"),
        b"CANARY_SECRET",
        "canary file must not be overwritten"
    );
    let out_meta = fs::symlink_metadata(&out_file).expect("stat output file");
    assert!(out_meta.file_type().is_file());
    assert_eq!(out_meta.permissions().mode() & 0o777, 0o600);
    let out_content = fs::read_to_string(&out_file).expect("read output mlir");
    assert!(out_content.contains("module "));

    let _ = fs::remove_dir_all(&run_dir);
}
