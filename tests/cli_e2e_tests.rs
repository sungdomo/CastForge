#![cfg(feature = "cli")]
//! End-to-end CLI tests exercising `castforge` binary commands, Quick Start workflows,
//! stdin/stdout pipelines, and error exit codes.

use std::fmt::Write as _;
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

    // 1. Invalid integer option on pass
    let bad_bits = run_cli(&["opt", llama_s, "-p", "quantize(bits=four)"], None);
    assert!(!bad_bits.status.success());
    let bad_bits_err = String::from_utf8_lossy(&bad_bits.stderr);
    assert!(
        bad_bits_err.contains("quantize") && bad_bits_err.contains("bits"),
        "unexpected stderr: {bad_bits_err}"
    );

    // 2. Invalid boolean option on pass
    let bad_bool = run_cli(&["opt", llama_s, "-p", "quantize(awq_salient=flase)"], None);
    assert!(!bad_bool.status.success());
    let bad_bool_err = String::from_utf8_lossy(&bad_bool.stderr);
    assert!(
        bad_bool_err.contains("quantize") && bad_bool_err.contains("awq_salient"),
        "unexpected stderr: {bad_bool_err}"
    );

    // 3. Unknown integer option on O3
    let bad_o3 = run_cli(&["opt", llama_s, "-p", "O3(bits=8)"], None);
    assert!(!bad_o3.status.success());
    let bad_o3_err = String::from_utf8_lossy(&bad_o3.stderr);
    assert!(
        bad_o3_err.contains("O3") && bad_o3_err.contains("bits"),
        "unexpected stderr: {bad_o3_err}"
    );

    // 4. Malformed translator stage options in chain
    let bad_chain = run_cli(
        &[
            "chain",
            llama_s,
            "-s",
            "codegen-rust(tile_size=abc,parallel=invalid,unknown_key=99)",
        ],
        None,
    );
    assert!(!bad_chain.status.success());
    let bad_chain_err = String::from_utf8_lossy(&bad_chain.stderr);
    assert!(
        bad_chain_err.contains("codegen-rust"),
        "unexpected stderr: {bad_chain_err}"
    );

    // 5. Conflicting -c/--config and -p/--passes on opt
    let pipeline_toml = repo_file("examples/pipeline.toml");
    let pipeline_s = pipeline_toml.to_str().expect("pipeline.toml utf8");
    let conflict = run_cli(&["opt", llama_s, "-c", pipeline_s, "-p", "dce"], None);
    assert!(!conflict.status.success());
    let conflict_err = String::from_utf8_lossy(&conflict.stderr);
    assert!(
        conflict_err.contains("cannot be used with"),
        "unexpected stderr: {conflict_err}"
    );

    // 6. Unknown export extension without -f/--format
    let tmp_pt = unique_tmp_path("out", "pt");
    let tmp_pt_s = tmp_pt.to_str().expect("tmp_pt utf8");
    let bad_export = run_cli(&["export", llama_s, "-o", tmp_pt_s], None);
    assert!(!bad_export.status.success());
    let bad_export_err = String::from_utf8_lossy(&bad_export.stderr);
    assert!(
        bad_export_err.contains("Unrecognized export file extension")
            && bad_export_err.contains("-f/--format"),
        "unexpected stderr: {bad_export_err}"
    );

    // 7. Unknown import extension without -f/--format
    let bad_import = run_cli(&["import", tmp_pt_s], None);
    assert!(!bad_import.status.success());
    let bad_import_err = String::from_utf8_lossy(&bad_import.stderr);
    assert!(
        bad_import_err.contains("Unrecognized import file extension")
            && bad_import_err.contains("-f/--format"),
        "unexpected stderr: {bad_import_err}"
    );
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

    let output = Command::new("sh")
        .arg("-c")
        .arg(
            r#"set -eu
PID="$$"
ln -s "$1" "$2/.marker_out.mlir.castforge_tmp.${PID}.0"
exec "$3" opt "$4" -o "$5""#,
        )
        .arg("sh")
        .arg(&canary)
        .arg(&run_dir)
        .arg(bin_path())
        .arg(&input_mlir)
        .arg(&out_file)
        .output()
        .expect("run sh symlink test");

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

#[test]
fn test_cli_parse_and_verification_diagnostics() {
    let valid_mlir = concat!(
        "module @good {\n",
        "  func.func @ok(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    func.return %x : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let bad_syntax_mlir = concat!(
        "module @bad {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %y = stablehlo.add %x, %x, bogus_kw : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );

    let good_path = unique_tmp_path("diag_good", "mlir");
    let bad_path = unique_tmp_path("diag_bad", "mlir");
    fs::write(&good_path, valid_mlir).expect("write good_path");
    fs::write(&bad_path, bad_syntax_mlir).expect("write bad_path");
    let good_s = good_path.to_str().expect("good path utf8");
    let bad_s = bad_path.to_str().expect("bad path utf8");

    // 1. `castforge parse` on malformed file prints filename, line:col, source line, and caret
    let parse_out = run_cli(&["parse", bad_s], None);
    assert!(!parse_out.status.success());
    let parse_err = String::from_utf8_lossy(&parse_out.stderr);
    assert!(
        parse_err.contains(&format!("{bad_s}:3:32")),
        "missing file:line:col in: {parse_err}"
    );
    assert!(
        parse_err.contains("3 |     %y = stablehlo.add %x, %x, bogus_kw : tensor<4xf32>"),
        "missing source line in: {parse_err}"
    );
    assert!(
        parse_err.contains("^^^^^^^^"),
        "missing caret underline in: {parse_err}"
    );
    assert!(
        !parse_err.contains("\x1b["),
        "unexpected ANSI escape in non-tty stderr: {parse_err}"
    );

    // 2. `castforge diff` with two files reports the exact failing file path
    let diff_out = run_cli(&["diff", good_s, bad_s], None);
    assert!(!diff_out.status.success());
    let diff_err = String::from_utf8_lossy(&diff_out.stderr);
    assert!(
        diff_err.contains(&format!("{bad_s}:3:32")),
        "diff must report failing second file: {diff_err}"
    );
    assert!(diff_err.contains("^^^^^^^^"));

    // 3. `castforge link` with two files reports the exact failing file path
    let link_out = run_cli(&["link", good_s, bad_s], None);
    assert!(!link_out.status.success());
    let link_err = String::from_utf8_lossy(&link_out.stderr);
    assert!(
        link_err.contains(&format!("{bad_s}:3:32")),
        "link must report failing second file: {link_err}"
    );
    assert!(link_err.contains("^^^^^^^^"));

    let _ = fs::remove_file(&good_path);
    let _ = fs::remove_file(&bad_path);

    // 4. `castforge parse` and `castforge inspect` on malformed stdin print `<stdin>:line:col`
    let parse_stdin = run_cli(&["parse", "-"], Some(bad_syntax_mlir));
    assert!(!parse_stdin.status.success());
    let parse_stdin_err = String::from_utf8_lossy(&parse_stdin.stderr);
    assert!(
        parse_stdin_err.contains("<stdin>:3:32"),
        "parse stdin missing <stdin>:3:32 in: {parse_stdin_err}"
    );
    assert!(parse_stdin_err.contains("^^^^^^^^"));

    let inspect_stdin = run_cli(&["inspect", "-"], Some(bad_syntax_mlir));
    assert!(!inspect_stdin.status.success());
    let inspect_stdin_err = String::from_utf8_lossy(&inspect_stdin.stderr);
    assert!(
        inspect_stdin_err.contains("<stdin>:3:32"),
        "inspect stdin missing <stdin>:3:32 in: {inspect_stdin_err}"
    );
    assert!(inspect_stdin_err.contains("^^^^^^^^"));

    // 5. `castforge opt` on ImplicitBroadcast with loc("model.py":42:8)
    let bcast_mlir = concat!(
        "module @bcast {\n",
        "  func.func @main(%a: tensor<2x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {\n",
        "    %y = stablehlo.add %a, %b : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32> ",
        "loc(\"model.py\":42:8)\n",
        "    func.return %y : tensor<2x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let opt_out = run_cli(&["opt", "-"], Some(bcast_mlir));
    assert!(!opt_out.status.success());
    let opt_err = String::from_utf8_lossy(&opt_out.stderr);
    assert!(opt_err.contains("@main"), "missing @main in: {opt_err}");
    assert!(opt_err.contains("%y"), "missing %y in: {opt_err}");
    assert!(
        opt_err.contains("loc(\"model.py\":42:8)"),
        "missing loc in: {opt_err}"
    );
    assert!(
        opt_err.contains("tensor<2x4xf32> vs tensor<4xf32>"),
        "missing readable tensor shapes in: {opt_err}"
    );

    // 6. `castforge parse --verify-shapes` reports both shape mismatches in one run
    let two_shapes_mlir = concat!(
        "module @shapes {\n",
        "  func.func @main(%x: tensor<2x4xf32>) -> tensor<3x3xf32> {\n",
        "    %y1 = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<3x3xf32> ",
        "loc(\"model.py\":99:4)\n",
        "    %y2 = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<5x5xf32> ",
        "loc(\"model.py\":104:4)\n",
        "    func.return %y1 : tensor<3x3xf32>\n",
        "  }\n",
        "}\n",
    );
    let shapes_out = run_cli(&["parse", "-", "--verify-shapes"], Some(two_shapes_mlir));
    assert!(!shapes_out.status.success());
    let shapes_err = String::from_utf8_lossy(&shapes_out.stderr);
    assert!(
        shapes_err.contains("@main")
            && shapes_err.contains("%y1")
            && shapes_err.contains("loc(\"model.py\":99:4)"),
        "missing first shape error in: {shapes_err}"
    );
    assert!(
        shapes_err.contains("%y2") && shapes_err.contains("loc(\"model.py\":104:4)"),
        "missing second shape error in: {shapes_err}"
    );
}

#[test]
fn test_cli_direct_pass_validation_help_and_equals_flags() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. Mistyped top-level subcommand with flags fails early and suggests `codegen`
    let typo = run_cli(&["codegne", llama_s, "-t", "rust"], None);
    assert!(!typo.status.success());
    let typo_err = String::from_utf8_lossy(&typo.stderr);
    assert!(
        typo_err.contains("Unknown subcommand or pass `codegne`"),
        "unexpected stderr: {typo_err}"
    );
    assert!(
        typo_err.contains("`codegen`"),
        "expected `codegen` suggestion in stderr: {typo_err}"
    );
    assert!(
        !typo_err.contains("Unrecognized argument `-t`"),
        "should not complain about `-t` before validating subcommand: {typo_err}"
    );

    // 2. Mistyped pass name as DirectPass suggests closest pass
    let pass_typo = run_cli(&["fuse-normm", llama_s], None);
    assert!(!pass_typo.status.success());
    let pass_typo_err = String::from_utf8_lossy(&pass_typo.stderr);
    assert!(
        pass_typo_err.contains("`fuse-norm`"),
        "expected `fuse-norm` suggestion: {pass_typo_err}"
    );

    // 3. Valid direct pass with --help and -h exits 0 with description, options, and flags
    for flag in ["--help", "-h"] {
        let help_out = run_cli(&["cse", flag], None);
        assert!(
            help_out.status.success(),
            "cse {flag} failed: {}",
            String::from_utf8_lossy(&help_out.stderr)
        );
        let stdout = String::from_utf8_lossy(&help_out.stdout);
        assert!(stdout.contains("castforge cse"));
        assert!(stdout.contains("gvn=<val>"));
        assert!(stdout.contains("--output"));
    }

    // 4. Direct pass with --output=<path> and --tolerance=<float> succeeds
    let tmp_out = unique_tmp_path("direct_cse", "mlir");
    let out_arg = format!("--output={}", tmp_out.display());
    let eq_out = run_cli(
        &[
            "cse",
            llama_s,
            &out_arg,
            "--verify-numerics",
            "--tolerance=1e-3",
        ],
        None,
    );
    assert!(
        eq_out.status.success(),
        "cse --output=... failed: {}",
        String::from_utf8_lossy(&eq_out.stderr)
    );
    let written = fs::read_to_string(&tmp_out).expect("read direct pass output");
    let _ = fs::remove_file(&tmp_out);
    assert!(written.contains("func.func @forward"));
}

#[test]
fn test_cli_fuzzy_suggestions_and_function_listing() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. opt -p fuse-normm suggests fuse-norm
    let bad_pass = run_cli(&["opt", llama_s, "-p", "fuse-normm"], None);
    assert!(!bad_pass.status.success());
    let pass_err = String::from_utf8_lossy(&bad_pass.stderr);
    assert!(
        pass_err.contains("`fuse-norm`"),
        "expected `fuse-norm` suggestion: {pass_err}"
    );

    // 2. codegen -t invalid lists all 10 targets including header, loop-ir, lib
    let bad_tgt = run_cli(&["codegen", llama_s, "-t", "invalid"], None);
    assert!(!bad_tgt.status.success());
    let tgt_err = String::from_utf8_lossy(&bad_tgt.stderr);
    for expected in [
        "rust", "c", "wgsl", "cuda", "msl", "hip", "opencl", "header", "loop-ir", "lib",
    ] {
        assert!(
            tgt_err.contains(expected),
            "missing target `{expected}` in: {tgt_err}"
        );
    }

    // 3. codegen -t hedaer suggests header
    let typo_tgt = run_cli(&["codegen", llama_s, "-t", "hedaer"], None);
    assert!(!typo_tgt.status.success());
    let typo_tgt_err = String::from_utf8_lossy(&typo_tgt.stderr);
    assert!(
        typo_tgt_err.contains("`header`"),
        "expected `header` suggestion: {typo_tgt_err}"
    );

    // 4. chain with arch=h10 suggests h100
    let bad_arch = run_cli(
        &["chain", llama_s, "--stages", "codegen-rust(arch=h10)"],
        None,
    );
    assert!(!bad_arch.status.success());
    let arch_err = String::from_utf8_lossy(&bad_arch.stderr);
    assert!(
        arch_err.contains("`h100`"),
        "expected `h100` suggestion: {arch_err}"
    );

    // 5. viz -f mrmaid suggests mermaid; codegen --loop-order mkk suggests mkn/mnk;
    //    codegen --simd-isa avx51 suggests avx512
    let bad_viz = run_cli(&["viz", llama_s, "-f", "mrmaid"], None);
    assert!(!bad_viz.status.success());
    assert!(String::from_utf8_lossy(&bad_viz.stderr).contains("`mermaid`"));

    let bad_order = run_cli(&["codegen", llama_s, "--loop-order", "mkk"], None);
    assert!(!bad_order.status.success());
    let order_err = String::from_utf8_lossy(&bad_order.stderr);
    assert!(order_err.contains("`mkn`") || order_err.contains("`mnk`"));

    let bad_isa = run_cli(&["codegen", llama_s, "--simd-isa", "avx51"], None);
    assert!(!bad_isa.status.success());
    assert!(String::from_utf8_lossy(&bad_isa.stderr).contains("`avx512`"));

    // 6. run --func missing lists available module functions; --func forwrad suggests @forward
    let missing_fn = run_cli(&["run", llama_s, "--func", "missing"], None);
    assert!(!missing_fn.status.success());
    let missing_fn_err = String::from_utf8_lossy(&missing_fn.stderr);
    assert!(
        missing_fn_err.contains("Available functions: @forward"),
        "expected available functions list: {missing_fn_err}"
    );

    let typo_fn = run_cli(&["run", llama_s, "--func", "forwrad"], None);
    assert!(!typo_fn.status.success());
    let typo_fn_err = String::from_utf8_lossy(&typo_fn.stderr);
    assert!(
        typo_fn_err.contains("Did you mean `@forward`?"),
        "expected `@forward` suggestion: {typo_fn_err}"
    );

    // 7. Large module with >10 functions caps displayed list with remaining count
    let mut many_fns = String::from("module @many {\n");
    for i in 0..12 {
        let _ = write!(
            many_fns,
            "  func.func @fn_{i}(%x: tensor<2xf32>) -> tensor<2xf32> {{\n\
             \x20   func.return %x : tensor<2xf32>\n\
             \x20 }}\n"
        );
    }
    many_fns.push_str("}\n");
    let capped = run_cli(&["run", "-", "--func", "missing"], Some(&many_fns));
    assert!(!capped.status.success());
    let capped_err = String::from_utf8_lossy(&capped.stderr);
    assert!(
        capped_err.contains("(and 2 more; 12 total)"),
        "expected capped function list: {capped_err}"
    );

    // Multi-pass direct invocation must remain valid.
    let mlp = repo_file("examples/mlp_redundant.mlir");
    let mlp_s = mlp.to_str().expect("mlp path utf8");
    let multi = run_cli(&["dce,cse", mlp_s, "-q"], None);
    assert!(
        multi.status.success(),
        "multi-pass direct invocation failed: {}",
        String::from_utf8_lossy(&multi.stderr)
    );
}

#[test]
fn test_cli_profile_and_viz_reports_accuracy() {
    let call_sccp = repo_file("examples/call_and_sccp.mlir");
    let call_sccp_s = call_sccp.to_str().expect("call_and_sccp path utf8");
    let surgery = repo_file("examples/weight_surgery.mlir");
    let surgery_s = surgery.to_str().expect("weight_surgery path utf8");
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama_block path utf8");

    // 1. call_and_sccp.mlir: 128 FLOPs (no double counting) + func.call(@scale_and_bias) row
    let prof_call = run_cli(&["profile", call_sccp_s], None);
    assert!(
        prof_call.status.success(),
        "profile call_and_sccp failed: {}",
        String::from_utf8_lossy(&prof_call.stderr)
    );
    let call_out = String::from_utf8_lossy(&prof_call.stdout);
    assert!(call_out.contains("Total FLOPs: 128"), "got:\n{call_out}");
    assert!(!call_out.contains("Total FLOPs: 192"), "got:\n{call_out}");
    assert!(
        call_out.contains("func.call(@scale_and_bias)"),
        "got:\n{call_out}"
    );
    assert!(call_out.contains("%called"), "got:\n{call_out}");
    assert!(call_out.contains("Latency"), "got:\n{call_out}");

    // 2. weight_surgery.mlir -p quantize-weights: +120 B traffic regression
    let prof_surg = run_cli(&["profile", surgery_s, "-p", "quantize-weights"], None);
    assert!(
        prof_surg.status.success(),
        "profile weight_surgery failed: {}",
        String::from_utf8_lossy(&prof_surg.stderr)
    );
    let surg_out = String::from_utf8_lossy(&prof_surg.stdout);
    assert!(
        surg_out.contains("Memory Traffic Increase: +120 B"),
        "got:\n{surg_out}"
    );
    assert!(surg_out.contains("regression"), "got:\n{surg_out}");
    assert!(
        !surg_out.contains("0 B (0.0% reduction)"),
        "got:\n{surg_out}"
    );

    // 3. Constant-foldable module with -p fold-constants,dce -> empty-state note, not 1.00x
    let foldable = concat!(
        "module @fold_all {\n",
        "  func.func @main() -> tensor<4xf32> {\n",
        "    %a = stablehlo.constant dense<2.0> : tensor<4xf32>\n",
        "    %b = stablehlo.constant dense<3.0> : tensor<4xf32>\n",
        "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
        "    func.return %c : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let prof_fold = run_cli(
        &["profile", "-", "-p", "fold-constants,dce"],
        Some(foldable),
    );
    assert!(
        prof_fold.status.success(),
        "profile fold_all failed: {}",
        String::from_utf8_lossy(&prof_fold.stderr)
    );
    let fold_out = String::from_utf8_lossy(&prof_fold.stdout);
    assert!(
        fold_out.contains("no runtime compute or memory operations"),
        "got:\n{fold_out}"
    );
    assert!(
        fold_out.contains("all compute eliminated"),
        "got:\n{fold_out}"
    );
    assert!(
        !fold_out.contains("Est. Speedup: 1.00x"),
        "got:\n{fold_out}"
    );

    // 4. Already metadata-only module (0 -> 0 latency) reports 1.00x speedup and 0 B change
    let meta_only = concat!(
        "module @meta_only {\n",
        "  func.func @main() -> tensor<4xf32> {\n",
        "    %a = stablehlo.constant dense<5.0> : tensor<4xf32>\n",
        "    func.return %a : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let prof_meta = run_cli(&["profile", "-", "-p", "dce"], Some(meta_only));
    assert!(prof_meta.status.success());
    let meta_out = String::from_utf8_lossy(&prof_meta.stdout);
    assert!(
        meta_out.contains("Memory Traffic Delta: 0 B (0.0% change)"),
        "got:\n{meta_out}"
    );
    assert!(meta_out.contains("Est. Speedup: 1.00x"), "got:\n{meta_out}");

    // 5. llama_block.mlir -p O2 Mermaid & DOT distinguish all 4 composites + category styles
    let mmd_res = run_cli(&["viz", llama_s, "-p", "O2", "--format", "mermaid"], None);
    assert!(mmd_res.status.success());
    let mmd = String::from_utf8_lossy(&mmd_res.stdout);
    for expected in [
        "%norm = stablehlo.composite (castforge.fused_residual_rmsnorm)",
        "%q = stablehlo.composite (castforge.fused_rope)",
        "%attn = stablehlo.composite (castforge.fused_attention)",
        "%ffn = stablehlo.composite (castforge.fused_gated_mlp)",
        "classDef composite",
    ] {
        assert!(mmd.contains(expected), "missing {expected} in:\n{mmd}");
    }

    let dot_res = run_cli(&["viz", llama_s, "-p", "O2", "--format", "dot"], None);
    assert!(dot_res.status.success());
    let dot = String::from_utf8_lossy(&dot_res.stdout);
    for expected in [
        "%norm = stablehlo.composite (castforge.fused_residual_rmsnorm)",
        "%q = stablehlo.composite (castforge.fused_rope)",
        "%attn = stablehlo.composite (castforge.fused_attention)",
        "%ffn = stablehlo.composite (castforge.fused_gated_mlp)",
        "fillcolor=\"#dcfce7\"",
    ] {
        assert!(dot.contains(expected), "missing {expected} in:\n{dot}");
    }
}

#[test]
fn test_cli_pass_tier_logging_and_warnings() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. opt with hint + simulation passes prints [hint], [simulation], and both warnings
    let opt_out = run_cli(
        &["opt", llama_s, "-p", "lower-tensor-cores,quantize-fp8"],
        None,
    );
    assert!(
        opt_out.status.success(),
        "opt failed: {}",
        String::from_utf8_lossy(&opt_out.stderr)
    );
    let stderr = String::from_utf8_lossy(&opt_out.stderr);
    let tc_line = stderr
        .lines()
        .find(|l| l.contains("[castforge:pass]") && l.contains("lower-tensor-cores"))
        .expect("lower-tensor-cores log line");
    assert!(tc_line.contains("[hint]"), "missing [hint]: {tc_line}");
    let fp8_line = stderr
        .lines()
        .find(|l| l.contains("[castforge:pass]") && l.contains("quantize-fp8"))
        .expect("quantize-fp8 log line");
    assert!(
        fp8_line.contains("[simulation]"),
        "missing [simulation]: {fp8_line}"
    );
    assert!(
        stderr.contains("src/codegen/"),
        "missing hint codegen warning: {stderr}"
    );
    assert!(
        stderr.contains("fake-quantization") || stderr.contains("packed hardware types"),
        "missing simulation warning: {stderr}"
    );

    // 2. --quiet and --stats=false suppress both pass logs and tier warnings
    for quiet_flag in ["-q", "--stats=false"] {
        let q_out = run_cli(
            &[
                "opt",
                llama_s,
                "-p",
                "lower-tensor-cores,quantize-fp8",
                quiet_flag,
            ],
            None,
        );
        assert!(q_out.status.success());
        let q_stderr = String::from_utf8_lossy(&q_out.stderr);
        assert!(
            !q_stderr.contains("[castforge:pass]") && !q_stderr.contains("[castforge:warn]"),
            "expected quiet stderr for {quiet_flag}, got: {q_stderr}"
        );
    }

    // 3. Direct pass invocation discloses tier and warning on stderr
    let direct_out = run_cli(&["lower-tensor-cores", llama_s], None);
    assert!(direct_out.status.success());
    let direct_stderr = String::from_utf8_lossy(&direct_out.stderr);
    assert!(direct_stderr.contains("[hint]"));
    assert!(direct_stderr.contains("src/codegen/"));

    // 4. codegen with hint pass emits stderr disclosure warning without polluting stdout
    let cg_out = run_cli(
        &["codegen", llama_s, "-p", "lower-tensor-cores", "-t", "rust"],
        None,
    );
    assert!(cg_out.status.success());
    let cg_stderr = String::from_utf8_lossy(&cg_out.stderr);
    assert!(cg_stderr.contains("src/codegen/"));
    let cg_stdout = String::from_utf8_lossy(&cg_out.stdout);
    assert!(cg_stdout.contains("pub fn "));
    assert!(!cg_stdout.contains("[castforge:warn]"));

    // 5. opt --bisect with hint pass prints [hint] tag and disclosure warning on stderr
    let bisect_out = run_cli(
        &["opt", llama_s, "-p", "lower-tensor-cores", "--bisect"],
        None,
    );
    assert!(
        bisect_out.status.success(),
        "opt --bisect failed: {}",
        String::from_utf8_lossy(&bisect_out.stderr)
    );
    let bisect_stderr = String::from_utf8_lossy(&bisect_out.stderr);
    assert!(bisect_stderr.contains("[hint]"));
    assert!(bisect_stderr.contains("src/codegen/"));
}

#[test]
fn test_cli_list_passes_tier_filter_and_legend() {
    // 1. --tier hint returns all 19 hint passes as valid JSON
    let hint_json = run_cli(&["list-passes", "--tier", "hint", "--json"], None);
    assert!(hint_json.status.success());
    let hint_stdout = String::from_utf8_lossy(&hint_json.stdout);
    assert!(!hint_stdout.contains("Tier Legend:"));
    let hint_items: Vec<serde_json::Value> =
        serde_json::from_str(&hint_stdout).expect("valid hint json");
    assert_eq!(hint_items.len(), 19);
    assert!(hint_items.iter().all(|v| v["tier"] == "hint"));

    // 2. --tier simulation returns all 5 simulation passes
    let sim_json = run_cli(&["list-passes", "--tier", "simulation", "--json"], None);
    assert!(sim_json.status.success());
    let sim_items: Vec<serde_json::Value> =
        serde_json::from_str(&String::from_utf8_lossy(&sim_json.stdout)).expect("valid sim json");
    assert_eq!(sim_items.len(), 5);
    assert!(sim_items.iter().all(|v| v["tier"] == "simulation"));

    // 3. Unknown --tier is rejected with a clear error
    let bad_tier = run_cli(&["list-passes", "--tier", "unknown-tier"], None);
    assert!(!bad_tier.status.success());
    assert!(String::from_utf8_lossy(&bad_tier.stderr).contains("Unknown pass tier"));

    // 4. Positional `list-passes hint` matches hint passes (non-zero matches)
    let pos_hint = run_cli(&["list-passes", "hint", "--json"], None);
    assert!(pos_hint.status.success());
    let pos_items: Vec<serde_json::Value> =
        serde_json::from_str(&String::from_utf8_lossy(&pos_hint.stdout)).expect("valid json");
    assert!(pos_items.len() >= 19);
    assert!(pos_items.iter().any(|v| v["name"] == "lower-tensor-cores"));

    // 5. Text mode displays tier legend defining all four tiers
    let text_out = run_cli(&["list-passes"], None);
    assert!(text_out.status.success());
    let text_stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(text_stdout.contains("Tier Legend:"));
    assert!(text_stdout.contains("rewrite"));
    assert!(text_stdout.contains("hint"));
    assert!(text_stdout.contains("simulation"));
    assert!(text_stdout.contains("preset"));
}

#[test]
fn test_cli_strict_rewrites_guard() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. opt --strict-rewrites rejects hint pass
    let opt_hint = run_cli(
        &[
            "opt",
            llama_s,
            "-p",
            "lower-tensor-cores",
            "--strict-rewrites",
        ],
        None,
    );
    assert!(!opt_hint.status.success());
    let opt_hint_err = String::from_utf8_lossy(&opt_hint.stderr);
    assert!(opt_hint_err.contains("lower-tensor-cores"));
    assert!(opt_hint_err.contains("hint"));

    // 2. codegen --strict-rewrites rejects simulation pass
    let cg_sim = run_cli(
        &[
            "codegen",
            llama_s,
            "-p",
            "quantize-fp8",
            "-t",
            "rust",
            "--strict-rewrites",
        ],
        None,
    );
    assert!(!cg_sim.status.success());
    let cg_sim_err = String::from_utf8_lossy(&cg_sim.stderr);
    assert!(cg_sim_err.contains("quantize-fp8"));
    assert!(cg_sim_err.contains("simulation"));

    // 3. opt --strict-rewrites allows rewrite and preset passes
    let opt_ok = run_cli(
        &["opt", llama_s, "-p", "O1,dce", "--strict-rewrites", "-q"],
        None,
    );
    assert!(
        opt_ok.status.success(),
        "opt --strict-rewrites failed on rewrite/preset: {}",
        String::from_utf8_lossy(&opt_ok.stderr)
    );

    // 4. codegen --strict-rewrites allows rewrite passes
    let cg_ok = run_cli(
        &[
            "codegen",
            llama_s,
            "-p",
            "canonicalize",
            "-t",
            "rust",
            "--strict-rewrites",
        ],
        None,
    );
    assert!(
        cg_ok.status.success(),
        "codegen --strict-rewrites failed on rewrite: {}",
        String::from_utf8_lossy(&cg_ok.stderr)
    );

    // 5. Composite & preset passes dispatching to simulation/hint children must also be rejected
    for spec in ["quantize(scheme=fp8)", "schedule-loops", "optimize-serving"] {
        let rej = run_cli(&["opt", llama_s, "-p", spec, "--strict-rewrites"], None);
        assert!(
            !rej.status.success(),
            "expected --strict-rewrites to reject `{spec}`"
        );
    }
}

#[test]
fn test_cli_autotune_flags_split_output_and_codegen_roundtrip() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. Default autotune output has lowercase --loop-order, rectangular --reg-tile MxN,
    //    Status column, and divider matching header width.
    let auto_out = run_cli(&["autotune", llama_s, "-p", "O3", "--arch", "h100"], None);
    assert!(
        auto_out.status.success(),
        "autotune failed: {}",
        String::from_utf8_lossy(&auto_out.stderr)
    );
    let table = String::from_utf8(auto_out.stdout).expect("utf8 autotune table");
    let lines: Vec<&str> = table.lines().collect();
    assert!(lines.len() >= 6, "unexpected table:\n{table}");
    let rec_line = lines[2];
    assert!(rec_line.contains("Recommended Schedule:"), "{rec_line}");
    assert!(rec_line.contains("--loop-order mnk"), "{rec_line}");
    assert!(!rec_line.contains("--loop-order Mnk"), "{rec_line}");
    assert!(rec_line.contains("--reg-tile 2x4"), "{rec_line}");
    assert!(rec_line.contains("--prefetch 4"), "{rec_line}");
    let header_line = lines[3];
    let divider_line = lines[4];
    assert!(header_line.contains("Status"), "{header_line}");
    assert_eq!(header_line.len(), divider_line.len());
    assert!(divider_line.chars().all(|c| c == '-'));
    assert!(lines[5].contains("analytical"), "{}", lines[5]);

    // 2. Pass the exact emitted flag string directly into `castforge codegen`.
    let start = rec_line.find('(').expect("open paren") + 1;
    let end = rec_line.rfind(')').expect("close paren");
    let emitted_flags: Vec<&str> = rec_line[start..end].split_whitespace().collect();
    let mut cg_args = vec!["codegen", llama_s, "-p", "O3", "-t", "rust"];
    cg_args.extend(emitted_flags);
    let cg_out = run_cli(&cg_args, None);
    assert!(
        cg_out.status.success(),
        "codegen with autotune flags failed: {}",
        String::from_utf8_lossy(&cg_out.stderr)
    );
    assert!(String::from_utf8_lossy(&cg_out.stdout).contains("pub fn "));

    // 3. Backward-compatible square `--reg-tile 2` still works, invalid value fails.
    let sq_out = run_cli(&["codegen", llama_s, "-t", "rust", "--reg-tile", "2"], None);
    assert!(
        sq_out.status.success(),
        "codegen --reg-tile 2 failed: {}",
        String::from_utf8_lossy(&sq_out.stderr)
    );
    let bad_rt = run_cli(
        &["codegen", llama_s, "-t", "rust", "--reg-tile", "2x"],
        None,
    );
    assert!(!bad_rt.status.success());
    assert!(String::from_utf8_lossy(&bad_rt.stderr).contains("Invalid register tile"));

    // 4. `autotune --json -o out.mlir --report-out out.json` writes MLIR to -o and JSON to
    //    --report-out, leaving stdout clean.
    let tmp_mlir = unique_tmp_path("tuned", "mlir");
    let tmp_json = unique_tmp_path("tuned", "json");
    let tmp_mlir_s = tmp_mlir.to_str().expect("tmp_mlir utf8");
    let tmp_json_s = tmp_json.to_str().expect("tmp_json utf8");
    let split_out = run_cli(
        &[
            "autotune",
            llama_s,
            "-p",
            "O3",
            "--arch",
            "h100",
            "--json",
            "-o",
            tmp_mlir_s,
            "--report-out",
            tmp_json_s,
        ],
        None,
    );
    assert!(
        split_out.status.success(),
        "autotune split output failed: {}",
        String::from_utf8_lossy(&split_out.stderr)
    );
    assert!(split_out.stdout.is_empty(), "expected empty stdout");
    let mlir_text = fs::read_to_string(&tmp_mlir).expect("read stamped mlir");
    let json_text = fs::read_to_string(&tmp_json).expect("read json report");
    let _ = fs::remove_file(&tmp_mlir);
    let _ = fs::remove_file(&tmp_json);

    assert!(mlir_text.contains("module @"), "expected MLIR in -o");
    assert!(
        mlir_text.contains("loop_reg_m"),
        "expected stamped schedule"
    );
    let parsed: serde_json::Value = serde_json::from_str(&json_text).expect("valid JSON report");
    assert_eq!(parsed["best"]["status"]["kind"], "analytical");
}

#[test]
fn test_cli_opt_verify_numerics_diagnostics_and_quiet_flag() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. Passing --verify-numerics honors -q / --stats=false.
    let quiet_out = run_cli(
        &["opt", llama_s, "-p", "O3", "--verify-numerics", "-q"],
        None,
    );
    assert!(quiet_out.status.success());
    assert!(
        !String::from_utf8_lossy(&quiet_out.stderr).contains("[castforge:verify]"),
        "quiet mode should suppress passing verify summary"
    );

    let verbose_out = run_cli(&["opt", llama_s, "-p", "O3", "--verify-numerics"], None);
    assert!(verbose_out.status.success());
    assert!(
        String::from_utf8_lossy(&verbose_out.stderr).contains("[castforge:verify] passed: true")
    );

    // 2. Failing --verify-numerics reports output index, element index, expected, and actual.
    let quant_mlir = concat!(
        "module @quant_err {\n",
        "  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
        "    %w = stablehlo.constant dense<[[0.13, -0.77], [0.41, 0.92]]> : tensor<2x2xf32>\n",
        "    %y = stablehlo.dot_general %x, %w : ",
        "(tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    func.return %y : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let fail_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "quantize(bits=4)",
            "--verify-numerics",
            "--tolerance",
            "1e-6",
        ],
        Some(quant_mlir),
    );
    assert!(
        !fail_out.status.success(),
        "quantize(bits=4) should exceed 1e-7 tol"
    );
    let stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(
        stderr.contains("output[0]["),
        "missing output index: {stderr}"
    );
    assert!(
        stderr.contains("expected="),
        "missing expected value: {stderr}"
    );
    assert!(stderr.contains("actual="), "missing actual value: {stderr}");
    assert!(stderr.contains("abs_diff="), "missing abs_diff: {stderr}");
}

fn make_npy_f32(shape: &[usize], vals: &[f32], fortran_order: bool) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    };
    let fo = if fortran_order { "True" } else { "False" };
    let hdr = format!("{{'descr': '<f4', 'fortran_order': {fo}, 'shape': {shape_str}, }}\n");
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn test_cli_run_and_opt_with_tensor_files_and_rtol_atol() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let mlir = r#"module @add_mod {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<4xf32>
    %a0 = stablehlo.add %a, %z : tensor<4xf32>
    %out = stablehlo.add %a0, %b : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("add_mod", "mlir");
    fs::write(&mlir_path, mlir).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");

    let npy_a_path = unique_tmp_path("input_a", "npy");
    fs::write(
        &npy_a_path,
        make_npy_f32(&[4], &[1.0, 2.0, 3.0, 4.0], false),
    )
    .expect("write npy");
    let npy_a_s = npy_a_path.to_str().expect("npy_a utf8");

    let mut st_b = TensorStore::new();
    st_b.insert(TensorEntry::from_f32(
        "b",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![10.0, 20.0, 30.0, 40.0],
    ));
    let st_b_path = unique_tmp_path("input_b", "safetensors");
    st_b.save_safetensors_file(&st_b_path)
        .expect("write safetensors b");
    let st_b_s = st_b_path.to_str().expect("st_b utf8");

    let mut st_ab = TensorStore::new();
    st_ab.insert(TensorEntry::from_f32(
        "a",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    st_ab.insert(TensorEntry::from_f32(
        "b",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![10.0, 20.0, 30.0, 40.0],
    ));
    let st_ab_path = unique_tmp_path("input_ab", "safetensors");
    st_ab
        .save_safetensors_file(&st_ab_path)
        .expect("write safetensors ab");
    let st_ab_s = st_ab_path.to_str().expect("st_ab utf8");

    // 1. castforge run with repeatable --input-file (.npy + .safetensors) and --json
    let run_files = run_cli(
        &[
            "run",
            mlir_s,
            "-p",
            "canonicalize",
            "--input-file",
            npy_a_s,
            "--input-file",
            st_b_s,
            "--atol",
            "1e-5",
            "--rtol",
            "1e-3",
            "--json",
        ],
        None,
    );
    assert!(
        run_files.status.success(),
        "run --input-file failed: {}",
        String::from_utf8_lossy(&run_files.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&run_files.stdout).expect("parse run --json");
    assert_eq!(parsed["passed"], serde_json::json!(true));
    assert_eq!(
        parsed["outputs"],
        serde_json::json!([[11.0, 22.0, 33.0, 44.0]])
    );
    assert!(parsed.get("max_abs_diff").is_some());
    assert!(parsed.get("max_rel_diff").is_some());
    assert!(parsed.get("tolerance").is_some());
    assert!(parsed.get("atol").is_some());
    assert!(parsed.get("rtol").is_some());

    // 2. castforge run with --inputs "@a.npy;@b.safetensors" and legacy --tolerance
    let at_spec = format!("@{npy_a_s};@{st_b_s}");
    let run_at = run_cli(
        &[
            "run",
            mlir_s,
            "-p",
            "canonicalize",
            "--inputs",
            &at_spec,
            "--tolerance",
            "1e-4",
            "--json",
        ],
        None,
    );
    assert!(
        run_at.status.success(),
        "run --inputs @file failed: {}",
        String::from_utf8_lossy(&run_at.stderr)
    );
    let parsed_at: serde_json::Value =
        serde_json::from_slice(&run_at.stdout).expect("parse run @file --json");
    assert_eq!(parsed_at["passed"], serde_json::json!(true));
    assert_eq!(
        parsed_at["outputs"],
        serde_json::json!([[11.0, 22.0, 33.0, 44.0]])
    );

    // 3. castforge opt --verify-numerics with single multi-tensor .safetensors and --atol/--rtol
    let opt_st = run_cli(
        &[
            "opt",
            mlir_s,
            "-p",
            "canonicalize",
            "--verify-numerics",
            "--input-file",
            st_ab_s,
            "--atol",
            "1e-5",
            "--rtol",
            "1e-3",
        ],
        None,
    );
    assert!(
        opt_st.status.success(),
        "opt --verify-numerics --input-file failed: {}",
        String::from_utf8_lossy(&opt_st.stderr)
    );
    let opt_stderr = String::from_utf8_lossy(&opt_st.stderr);
    assert!(opt_stderr.contains("[castforge:verify] passed: true"));

    // 4. castforge opt --verify-numerics with --inputs @a.npy;10,20,30,40 and legacy --tolerance
    let mixed_spec = format!("@{npy_a_s};10,20,30,40");
    let opt_mixed = run_cli(
        &[
            "opt",
            mlir_s,
            "-p",
            "canonicalize",
            "--verify-numerics",
            "--inputs",
            &mixed_spec,
            "--tolerance",
            "1e-4",
        ],
        None,
    );
    assert!(
        opt_mixed.status.success(),
        "opt mixed --inputs failed: {}",
        String::from_utf8_lossy(&opt_mixed.stderr)
    );

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&npy_a_path);
    let _ = fs::remove_file(&st_b_path);
    let _ = fs::remove_file(&st_ab_path);
}

#[test]
fn test_cli_tensor_input_and_tolerance_negative_cases() {
    let mlir = r#"module @add_err {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %out = stablehlo.add %a, %b : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("add_err", "mlir");
    fs::write(&mlir_path, mlir).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");

    let npy_ok = unique_tmp_path("ok", "npy");
    fs::write(&npy_ok, make_npy_f32(&[4], &[1.0, 2.0, 3.0, 4.0], false)).expect("write npy");
    let npy_ok_s = npy_ok.to_str().expect("npy_ok utf8");

    let npy_short = unique_tmp_path("short", "npy");
    fs::write(&npy_short, make_npy_f32(&[3], &[1.0, 2.0, 3.0], false)).expect("write short npy");
    let npy_short_s = npy_short.to_str().expect("npy_short utf8");

    let npy_fortran = unique_tmp_path("fortran", "npy");
    fs::write(
        &npy_fortran,
        make_npy_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0], true),
    )
    .expect("write fortran npy");
    let npy_fortran_s = npy_fortran.to_str().expect("npy_fortran utf8");

    // Conflicting --inputs and --input-file
    let conflict = run_cli(
        &[
            "run",
            mlir_s,
            "--inputs",
            "1,2,3,4;5,6,7,8",
            "--input-file",
            npy_ok_s,
        ],
        None,
    );
    assert!(!conflict.status.success());
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("Conflicting flags"));

    // Negative --atol and --rtol
    let neg_atol = run_cli(
        &["opt", mlir_s, "--verify-numerics", "--atol", "-1e-4"],
        None,
    );
    assert!(!neg_atol.status.success());
    assert!(String::from_utf8_lossy(&neg_atol.stderr).contains("Invalid --atol"));

    let nan_rtol = run_cli(
        &["run", mlir_s, "-p", "canonicalize", "--rtol", "NaN"],
        None,
    );
    assert!(!nan_rtol.status.success());
    assert!(String::from_utf8_lossy(&nan_rtol.stderr).contains("Invalid --rtol"));

    // Fortran-order .npy rejected
    let fortran_err = run_cli(
        &[
            "run",
            mlir_s,
            "--input-file",
            npy_fortran_s,
            "--input-file",
            npy_ok_s,
        ],
        None,
    );
    assert!(!fortran_err.status.success());
    assert!(String::from_utf8_lossy(&fortran_err.stderr).contains("Fortran-order"));

    // Tensor count mismatch (1 input provided for 2-arg function)
    let count_err = run_cli(&["run", mlir_s, "--input-file", npy_ok_s], None);
    assert!(!count_err.status.success());
    assert!(String::from_utf8_lossy(&count_err.stderr).contains("count mismatch"));

    // Tensor length mismatch (3 elements for tensor<4xf32>)
    let len_err = run_cli(
        &[
            "run",
            mlir_s,
            "--input-file",
            npy_short_s,
            "--input-file",
            npy_ok_s,
        ],
        None,
    );
    assert!(!len_err.status.success());
    assert!(String::from_utf8_lossy(&len_err.stderr).contains("length mismatch"));

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&npy_ok);
    let _ = fs::remove_file(&npy_short);
    let _ = fs::remove_file(&npy_fortran);
}

#[test]
fn test_cli_import_sharded_hf_and_safetensors_index() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let dir = std::env::temp_dir().join(format!("castforge_cli_sharded_hf_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create cli sharded dir");

    let cfg = r#"{
        "model_type": "llama",
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "seq_len": 2
    }"#;
    fs::write(dir.join("config.json"), cfg).expect("write config.json");

    let mut shard1 = TensorStore::new();
    for suffix in [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
    ] {
        shard1.insert(TensorEntry::from_f32(
            format!("model.layers.0.{suffix}"),
            TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32),
            vec![0.1; 16],
        ));
    }
    shard1
        .save_safetensors_file(dir.join("model-00001-of-00002.safetensors"))
        .expect("write shard1");

    let mut shard2 = TensorStore::new();
    shard2.insert(TensorEntry::from_f32(
        "model.layers.0.mlp.gate_proj.weight",
        TensorType::new(vec![Dim::Static(4), Dim::Static(8)], DType::F32),
        vec![0.2; 32],
    ));
    shard2.insert(TensorEntry::from_f32(
        "model.layers.0.mlp.up_proj.weight",
        TensorType::new(vec![Dim::Static(4), Dim::Static(8)], DType::F32),
        vec![0.3; 32],
    ));
    shard2.insert(TensorEntry::from_f32(
        "model.layers.0.mlp.down_proj.weight",
        TensorType::new(vec![Dim::Static(8), Dim::Static(4)], DType::F32),
        vec![0.4; 32],
    ));
    shard2
        .save_safetensors_file(dir.join("model-00002-of-00002.safetensors"))
        .expect("write shard2");

    let index_path = dir.join("model.safetensors.index.json");
    let index_json = r#"{
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.v_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.mlp.gate_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.0.mlp.up_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors"
        }
    }"#;
    fs::write(&index_path, index_json).expect("write index.json");

    let dir_s = dir.to_str().expect("dir utf8");
    let idx_s = index_path.to_str().expect("index utf8");

    // 1. castforge import <hf_dir>
    let hf_out = run_cli(&["import", dir_s], None);
    assert!(
        hf_out.status.success(),
        "import sharded hf dir failed: {}",
        String::from_utf8_lossy(&hf_out.stderr)
    );
    let hf_mlir = String::from_utf8_lossy(&hf_out.stdout);
    assert!(hf_mlir.contains("dense_resource<model.layers.0.self_attn.q_proj.weight>"));
    assert!(hf_mlir.contains("dense_resource<model.layers.0.mlp.down_proj.weight>"));

    // 2. castforge import <model.safetensors.index.json>
    let idx_out = run_cli(&["import", idx_s], None);
    assert!(
        idx_out.status.success(),
        "import index.json failed: {}",
        String::from_utf8_lossy(&idx_out.stderr)
    );
    let idx_mlir = String::from_utf8_lossy(&idx_out.stdout);
    assert!(idx_mlir.contains("dense_resource<model.layers.0.self_attn.q_proj.weight>"));

    // 3. castforge export with --weights <model.safetensors.index.json>
    let tmp_mlir = dir.join("imported.mlir");
    fs::write(&tmp_mlir, hf_mlir.as_ref()).expect("write imported.mlir");
    let tmp_out_st = dir.join("exported.safetensors");
    let exp_out = run_cli(
        &[
            "export",
            tmp_mlir.to_str().expect("mlir utf8"),
            "--weights",
            idx_s,
            "--format",
            "safetensors",
            "-o",
            tmp_out_st.to_str().expect("out st utf8"),
        ],
        None,
    );
    assert!(
        exp_out.status.success(),
        "export with --weights index.json failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    assert!(tmp_out_st.is_file());

    // 4. Missing shard returns clear error naming the missing shard
    fs::remove_file(dir.join("model-00002-of-00002.safetensors")).expect("remove shard2");
    let missing_out = run_cli(&["import", dir_s], None);
    assert!(!missing_out.status.success());
    let missing_err = String::from_utf8_lossy(&missing_out.stderr);
    assert!(
        missing_err.contains("model-00002-of-00002.safetensors"),
        "expected missing shard name in stderr, got: {missing_err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_strict_hf_onnx_and_gguf_diagnostics() {
    use castforge::ir::{DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType};

    let pid = std::process::id();
    let base_dir = std::env::temp_dir().join(format!("castforge_cli_strict_{pid}"));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create base_dir");

    // 1. GPT-2 config.json -> exit code 1, names gpt2 and supported architectures
    let gpt2_dir = base_dir.join("gpt2");
    fs::create_dir_all(&gpt2_dir).expect("create gpt2_dir");
    let gpt2_cfg_path = gpt2_dir.join("config.json");
    fs::write(
        &gpt2_cfg_path,
        concat!(
            r#"{"model_type":"gpt2","hidden_size":4,"intermediate_size":8,"#,
            r#""num_hidden_layers":1,"num_attention_heads":2}"#
        ),
    )
    .expect("write gpt2 config");
    let gpt2_out = run_cli(
        &["import", gpt2_cfg_path.to_str().expect("gpt2 path")],
        None,
    );
    assert_eq!(gpt2_out.status.code(), Some(1));
    let gpt2_stderr = String::from_utf8_lossy(&gpt2_out.stderr);
    assert!(gpt2_stderr.contains("gpt2"), "stderr: {gpt2_stderr}");
    assert!(gpt2_stderr.contains("llama"), "stderr: {gpt2_stderr}");
    assert!(gpt2_stderr.contains("qwen2"), "stderr: {gpt2_stderr}");
    assert!(gpt2_stderr.contains("mistral"), "stderr: {gpt2_stderr}");
    assert!(gpt2_stderr.contains("deepseek_v2"), "stderr: {gpt2_stderr}");

    // 2. HF config without weights -> fails by default, succeeds with --synthetic-weights
    let synth_dir = base_dir.join("llama_no_weights");
    fs::create_dir_all(&synth_dir).expect("create synth_dir");
    let llama_cfg = concat!(
        r#"{"model_type":"llama","hidden_size":4,"intermediate_size":8,"#,
        r#""num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1}"#
    );
    fs::write(synth_dir.join("config.json"), llama_cfg).expect("write llama config");

    let no_w_out = run_cli(&["import", synth_dir.to_str().expect("synth dir")], None);
    assert_eq!(no_w_out.status.code(), Some(1));
    let no_w_stderr = String::from_utf8_lossy(&no_w_out.stderr);
    assert!(
        no_w_stderr.contains("model.layers.0.self_attn.q_proj.weight"),
        "stderr: {no_w_stderr}"
    );

    let synth_out = run_cli(
        &[
            "import",
            synth_dir.to_str().expect("synth dir"),
            "--synthetic-weights",
        ],
        None,
    );
    assert!(
        synth_out.status.success(),
        "synthetic import failed: {}",
        String::from_utf8_lossy(&synth_out.stderr)
    );
    assert!(String::from_utf8_lossy(&synth_out.stderr).contains("--synthetic-weights"));
    assert!(String::from_utf8_lossy(&synth_out.stdout).contains("module @hf_llama"));

    // 3. Real HF checkpoint with GQA + I8 + sharded safetensors
    let real_dir = base_dir.join("llama_real_sharded");
    fs::create_dir_all(&real_dir).expect("create real_dir");
    fs::write(real_dir.join("config.json"), llama_cfg).expect("write real config");
    let mut shard1 = TensorStore::new();
    shard1.insert(TensorEntry::from_f32(
        "model.layers.0.self_attn.q_proj.weight",
        TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32),
        vec![1.5; 16],
    ));
    shard1.insert(TensorEntry::from_f32(
        "model.layers.0.self_attn.k_proj.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(4)], DType::F32),
        vec![2.25; 8],
    ));
    shard1.insert(TensorEntry {
        name: "model.layers.0.self_attn.v_proj.weight".to_string(),
        ty: TensorType::new(vec![Dim::Static(2), Dim::Static(4)], DType::I8),
        backing: TensorBacking::QuantizedI8 {
            data: vec![7i8; 8],
            scale: 0.5,
            zero_point: 0,
        },
    });
    shard1.insert(TensorEntry::from_f32(
        "model.layers.0.self_attn.o_proj.weight",
        TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32),
        vec![1.75; 16],
    ));
    let mut shard2 = TensorStore::new();
    shard2.insert(TensorEntry::from_f32(
        "model.layers.0.mlp.gate_proj.weight",
        TensorType::new(vec![Dim::Static(8), Dim::Static(4)], DType::F32),
        vec![3.25; 32],
    ));
    shard2.insert(TensorEntry::from_f32(
        "model.layers.0.mlp.up_proj.weight",
        TensorType::new(vec![Dim::Static(8), Dim::Static(4)], DType::F32),
        vec![4.25; 32],
    ));
    shard2.insert(TensorEntry::from_f32(
        "model.layers.0.mlp.down_proj.weight",
        TensorType::new(vec![Dim::Static(4), Dim::Static(8)], DType::F32),
        vec![5.25; 32],
    ));
    shard1
        .save_safetensors_file(real_dir.join("model-00001-of-00002.safetensors"))
        .expect("save shard1");
    shard2
        .save_safetensors_file(real_dir.join("model-00002-of-00002.safetensors"))
        .expect("save shard2");
    let index_json = r#"{
  "weight_map": {
    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
    "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
    "model.layers.0.self_attn.v_proj.weight": "model-00001-of-00002.safetensors",
    "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
    "model.layers.0.mlp.gate_proj.weight": "model-00002-of-00002.safetensors",
    "model.layers.0.mlp.up_proj.weight": "model-00002-of-00002.safetensors",
    "model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors"
  }
}"#;
    fs::write(real_dir.join("model.safetensors.index.json"), index_json)
        .expect("write safetensors index");

    let real_out = run_cli(&["import", real_dir.to_str().expect("real dir")], None);
    assert!(
        real_out.status.success(),
        "real sharded import failed: {}",
        String::from_utf8_lossy(&real_out.stderr)
    );
    let real_stdout = String::from_utf8_lossy(&real_out.stdout);
    assert!(
        real_stdout.contains("dense_resource<model.layers.0.self_attn.k_proj.weight>"),
        "expected lazy dense_resource k_proj: {real_stdout}"
    );
    assert!(
        real_stdout.contains("stablehlo.transpose"),
        "expected lazy transpose for PyTorch [out, in] weights: {real_stdout}"
    );
    assert!(
        real_stdout.contains("stablehlo.broadcast_in_dim"),
        "expected lazy GQA head broadcast: {real_stdout}"
    );
    assert!(
        real_stdout.contains("stablehlo.convert"),
        "expected lazy dtype convert for i8 v_proj: {real_stdout}"
    );

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn test_cli_link_three_modules_and_strict_compose_errors() {
    let base_dir =
        std::env::temp_dir().join(format!("castforge_link_strict_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let m1_path = base_dir.join("m1.mlir");
    let m2_path = base_dir.join("m2.mlir");
    let m3_path = base_dir.join("m3.mlir");
    let void_path = base_dir.join("void_fn.mlir");
    let no_arg_path = base_dir.join("no_arg.mlir");

    let m1_src = r#"
module @m1 {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.add %x, %x : tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let m2_src = r#"
module @m2 {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.tanh %x : tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let m3_src = r#"
module @m3 {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.exponential %x : tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let void_src = r#"
module @void_mod {
  func.func @void_fn(%x: tensor<2x4xf32>) {
    func.return
  }
}
"#;
    let no_arg_src = r#"
module @no_arg_mod {
  func.func @no_args() -> tensor<2x4xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<2x4xf32>
    func.return %c : tensor<2x4xf32>
  }
}
"#;

    fs::write(&m1_path, m1_src).expect("write m1");
    fs::write(&m2_path, m2_src).expect("write m2");
    fs::write(&m3_path, m3_src).expect("write m3");
    fs::write(&void_path, void_src).expect("write void");
    fs::write(&no_arg_path, no_arg_src).expect("write no_arg");

    let m1 = m1_path.to_str().expect("m1 str");
    let m2 = m2_path.to_str().expect("m2 str");
    let m3 = m3_path.to_str().expect("m3 str");
    let void_s = void_path.to_str().expect("void str");
    let no_arg_s = no_arg_path.to_str().expect("no_arg str");

    // 1. Linking three modules with @main produces @main, @main_linked_0, @main_linked_1
    let link3 = run_cli(&["link", m1, m2, m3], None);
    assert!(
        link3.status.success(),
        "3-module link failed: {}",
        String::from_utf8_lossy(&link3.stderr)
    );
    let link3_ir = String::from_utf8_lossy(&link3.stdout);
    assert_eq!(link3_ir.matches("func.func @main(").count(), 1);
    assert_eq!(link3_ir.matches("func.func @main_linked_0(").count(), 1);
    assert_eq!(link3_ir.matches("func.func @main_linked_1(").count(), 1);

    // 2. --compose with misspelled symbols exits non-zero with missing & available symbols
    let typo_out = run_cli(&["link", m1, m2, "--compose", "missing_a,missing_b"], None);
    assert!(!typo_out.status.success());
    let typo_err = String::from_utf8_lossy(&typo_out.stderr);
    assert!(typo_err.contains("missing_a"), "stderr: {typo_err}");
    assert!(typo_err.contains("@main"), "stderr: {typo_err}");
    assert!(typo_err.contains("@main_linked_0"), "stderr: {typo_err}");

    // 3. --compose on single-function module exits non-zero
    let single_out = run_cli(&["link", m1, "--compose", "main,other"], None);
    assert!(!single_out.status.success());
    let single_err = String::from_utf8_lossy(&single_out.stderr);
    assert!(
        single_err.contains("at least 2 functions"),
        "stderr: {single_err}"
    );

    // 4. --compose with colliding entry_name exits non-zero
    let collide_out = run_cli(
        &["link", m1, m2, "--compose", "main,main_linked_0:main"],
        None,
    );
    assert!(!collide_out.status.success());
    let collide_err = String::from_utf8_lossy(&collide_out.stderr);
    assert!(
        collide_err.contains("@main") && collide_err.contains("already exists"),
        "stderr: {collide_err}"
    );

    // 5. --compose with zero-output first function exits non-zero
    let zout = run_cli(&["link", void_s, m2, "--compose", "void_fn,main"], None);
    assert!(!zout.status.success());
    let zout_err = String::from_utf8_lossy(&zout.stderr);
    assert!(zout_err.contains("no return values"), "stderr: {zout_err}");

    // 6. --compose with zero-input second function exits non-zero
    let zin = run_cli(&["link", m1, no_arg_s, "--compose", "main,no_args"], None);
    assert!(!zin.status.success());
    let zin_err = String::from_utf8_lossy(&zin.stderr);
    assert!(zin_err.contains("no input parameters"), "stderr: {zin_err}");

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn test_cli_declarative_flag_prerequisites_and_conflicts() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. `run` rejects verification/bisection flags without `-p/--passes` or `--bisect`.
    for args in [
        vec!["run", llama_s, "--bisect"],
        vec!["run", llama_s, "--bisect-cmd", "true"],
        vec!["run", llama_s, "--tolerance", "1e-3"],
        vec!["run", llama_s, "--atol", "1e-3"],
        vec!["run", llama_s, "--rtol", "1e-3"],
        vec!["run", llama_s, "-p", "canonicalize", "--bisect-cmd", "true"],
    ] {
        let out = run_cli(&args, None);
        assert!(
            !out.status.success(),
            "expected failure for `castforge {}`",
            args.join(" ")
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("required arguments were not provided"),
            "expected clap prerequisite error for `{args:?}`, got: {stderr}"
        );
    }

    // 2. `opt` rejects numeric/bisect flags without `--verify-numerics` or `--bisect`,
    //    `--bisect-cmd` without `--bisect`, and conflicting `--inputs` + `--input-file`.
    let npy_dummy = unique_tmp_path("opt_flag_check", "npy");
    fs::write(&npy_dummy, make_npy_f32(&[2], &[1.0, 2.0], false)).expect("write dummy npy");
    let npy_s = npy_dummy.to_str().expect("npy path utf8");

    for args in [
        vec!["opt", llama_s, "--inputs", "1,2"],
        vec!["opt", llama_s, "--input-file", npy_s],
        vec!["opt", llama_s, "--tolerance", "1e-3"],
        vec!["opt", llama_s, "--atol", "1e-3"],
        vec!["opt", llama_s, "--rtol", "1e-3"],
        vec!["opt", llama_s, "--bisect-cmd", "true"],
        vec!["opt", llama_s, "--verify-numerics", "--bisect-cmd", "true"],
    ] {
        let out = run_cli(&args, None);
        assert!(
            !out.status.success(),
            "expected failure for `castforge {}`",
            args.join(" ")
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("required arguments were not provided"),
            "expected clap prerequisite error for `{args:?}`, got: {stderr}"
        );
    }

    let opt_conflict = run_cli(
        &[
            "opt",
            llama_s,
            "--verify-numerics",
            "--inputs",
            "1,2",
            "--input-file",
            npy_s,
        ],
        None,
    );
    assert!(!opt_conflict.status.success());
    let opt_conflict_err = String::from_utf8_lossy(&opt_conflict.stderr);
    assert!(
        opt_conflict_err.contains("cannot be used with"),
        "expected clap conflict error, got: {opt_conflict_err}"
    );

    // 3. `diff a.mlir b.mlir -p canonicalize` fails with clap conflict error.
    let diff_conflict = run_cli(&["diff", llama_s, llama_s, "-p", "canonicalize"], None);
    assert!(!diff_conflict.status.success());
    let diff_err = String::from_utf8_lossy(&diff_conflict.stderr);
    assert!(
        diff_err.contains("cannot be used with"),
        "expected clap conflict error for diff, got: {diff_err}"
    );

    // 4. `inspect` rejects `--passes` and `--weights` on `.safetensors` inputs.
    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "w",
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    let st_path = unique_tmp_path("inspect_weights", "safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("write safetensors");
    let st_s = st_path.to_str().expect("st path utf8");

    let insp_pass = run_cli(&["inspect", st_s, "-p", "canonicalize"], None);
    assert!(!insp_pass.status.success());
    let insp_pass_err = String::from_utf8_lossy(&insp_pass.stderr);
    assert!(
        insp_pass_err.contains("--passes") && insp_pass_err.contains(".safetensors"),
        "unexpected inspect --passes error: {insp_pass_err}"
    );

    let insp_weights = run_cli(&["inspect", st_s, "-w", st_s], None);
    assert!(!insp_weights.status.success());
    let insp_weights_err = String::from_utf8_lossy(&insp_weights.stderr);
    assert!(
        insp_weights_err.contains("--weights") && insp_weights_err.contains(".safetensors"),
        "unexpected inspect --weights error: {insp_weights_err}"
    );

    let insp_both = run_cli(&["inspect", st_s, "-p", "canonicalize", "-w", st_s], None);
    assert!(!insp_both.status.success());
    let insp_both_err = String::from_utf8_lossy(&insp_both.stderr);
    assert!(
        insp_both_err.contains("--passes") && insp_both_err.contains("--weights"),
        "unexpected inspect both-flags error: {insp_both_err}"
    );

    let _ = fs::remove_file(&npy_dummy);
    let _ = fs::remove_file(&st_path);
}

#[test]
fn test_cli_tensor_shape_validation_npy_and_safetensors() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let mlir = r#"module @mat_mod {
  func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %y = stablehlo.add %x, %x : tensor<2x3xf32>
    func.return %y : tensor<2x3xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("shape_mod", "mlir");
    fs::write(&mlir_path, mlir).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    let vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let npy_ok = unique_tmp_path("shape_2x3", "npy");
    fs::write(&npy_ok, make_npy_f32(&[2, 3], &vals, false)).expect("write 2x3 npy");
    let npy_ok_s = npy_ok.to_str().expect("npy_ok utf8");

    let npy_bad = unique_tmp_path("shape_3x2", "npy");
    fs::write(&npy_bad, make_npy_f32(&[3, 2], &vals, false)).expect("write 3x2 npy");
    let npy_bad_s = npy_bad.to_str().expect("npy_bad utf8");

    let mut st_ok = TensorStore::new();
    st_ok.insert(TensorEntry::from_f32(
        "x",
        TensorType::new(vec![Dim::Static(2), Dim::Static(3)], DType::F32),
        vals.to_vec(),
    ));
    let st_ok_path = unique_tmp_path("shape_2x3", "safetensors");
    st_ok
        .save_safetensors_file(&st_ok_path)
        .expect("write 2x3 safetensors");
    let st_ok_s = st_ok_path.to_str().expect("st_ok utf8");

    let mut st_bad = TensorStore::new();
    st_bad.insert(TensorEntry::from_f32(
        "x",
        TensorType::new(vec![Dim::Static(3), Dim::Static(2)], DType::F32),
        vals.to_vec(),
    ));
    let st_bad_path = unique_tmp_path("shape_3x2", "safetensors");
    st_bad
        .save_safetensors_file(&st_bad_path)
        .expect("write 3x2 safetensors");
    let st_bad_s = st_bad_path.to_str().expect("st_bad utf8");

    // Transposed 3x2 .npy and .safetensors fail via both --input-file and --inputs @path.
    let at_npy_bad = format!("@{npy_bad_s}");
    let at_st_bad = format!("@{st_bad_s}");
    for args in [
        vec!["run", mlir_s, "--input-file", npy_bad_s],
        vec!["run", mlir_s, "--inputs", &at_npy_bad],
        vec!["run", mlir_s, "--input-file", st_bad_s],
        vec!["run", mlir_s, "--inputs", &at_st_bad],
    ] {
        let out = run_cli(&args, None);
        assert!(
            !out.status.success(),
            "expected shape mismatch failure for {args:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("shape mismatch") && stderr.contains("2x3") && stderr.contains("3x2"),
            "expected 2x3 vs 3x2 shape mismatch for {args:?}, got: {stderr}"
        );
    }

    // Matching 2x3 .npy, 2x3 .safetensors, and inline --inputs succeed and evaluate properly.
    for args in [
        vec!["run", mlir_s, "--input-file", npy_ok_s, "--json"],
        vec!["run", mlir_s, "--input-file", st_ok_s, "--json"],
        vec!["run", mlir_s, "--inputs", "1,2,3,4,5,6", "--json"],
    ] {
        let out = run_cli(&args, None);
        assert!(
            out.status.success(),
            "expected success for {args:?}, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("parse run --json");
        assert_eq!(
            parsed["outputs"],
            serde_json::json!([[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]])
        );
    }

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&npy_ok);
    let _ = fs::remove_file(&npy_bad);
    let _ = fs::remove_file(&st_ok_path);
    let _ = fs::remove_file(&st_bad_path);
}

#[cfg(unix)]
#[test]
fn test_cli_interactive_terminal_stdin_guard_inspect_and_chain() {
    let py_script = r#"
import os, pty, select, subprocess, sys
master, slave = pty.openpty()
proc = subprocess.Popen(
    sys.argv[1:],
    stdin=slave,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
os.close(slave)
try:
    out, err = proc.communicate(timeout=5)
except subprocess.TimeoutExpired:
    proc.kill()
    os.close(master)
    sys.stderr.write("TIMED_OUT\n")
    sys.exit(124)
os.close(master)
sys.stdout.buffer.write(out)
sys.stderr.buffer.write(err)
sys.exit(proc.returncode)
"#;

    for sub_args in [vec!["inspect"], vec!["chain", "-s", "import-gguf"]] {
        let mut cmd = Command::new("python3");
        cmd.arg("-c").arg(py_script).arg(bin_path()).args(&sub_args);
        let output = cmd.output().expect("run python3 pty harness");
        assert!(
            !output.status.success(),
            "expected non-zero exit on interactive terminal for {sub_args:?}"
        );
        assert_ne!(
            output.status.code(),
            Some(124),
            "command hung on interactive terminal for {sub_args:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("interactive terminal"),
            "expected interactive terminal error for {sub_args:?}, got: {stderr}"
        );
    }
}

#[test]
fn test_cli_split_input_file_parse_opt_and_run() {
    let multi_lf = concat!(
        "// -----\n",
        "module @first {\n",
        "  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %0 = stablehlo.add %x, %x : tensor<2xf32>\n",
        "    return %0 : tensor<2xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @second {\n",
        "  func.func @g(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %0 = stablehlo.multiply %x, %x : tensor<2xf32>\n",
        "    return %0 : tensor<2xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
    );

    let tmp_in = unique_tmp_path("split_multi", "mlir");
    fs::write(&tmp_in, multi_lf).expect("write split input file");
    let tmp_in_s = tmp_in.to_str().expect("tmp_in utf8");

    // 1. parse with --split-input-file BEFORE positional input (verifies require_equals = true)
    let parse_out = run_cli(&["parse", "--split-input-file", tmp_in_s], None);
    assert!(
        parse_out.status.success(),
        "parse --split-input-file failed: {}",
        String::from_utf8_lossy(&parse_out.stderr)
    );
    let parse_stdout = String::from_utf8_lossy(&parse_out.stdout);
    let parse_parts: Vec<&str> = parse_stdout.split("// -----\n").collect();
    assert_eq!(parse_parts.len(), 2, "expected 2 chunks: {parse_stdout}");
    assert!(parse_parts[0].contains("module @first"));
    assert!(parse_parts[1].contains("module @second"));

    // 2. opt via stdin with custom input and output split markers and CRLF endings
    let multi_crlf = multi_lf
        .replace("// -----", "/// SPLIT")
        .replace('\n', "\r\n");
    let opt_out = run_cli(
        &[
            "opt",
            "-p",
            "canonicalize",
            "-q",
            "--split-input-file=/// SPLIT",
            "--output-split-marker=### NEXT ###",
        ],
        Some(&multi_crlf),
    );
    assert!(
        opt_out.status.success(),
        "opt --split-input-file failed: {}",
        String::from_utf8_lossy(&opt_out.stderr)
    );
    let opt_stdout = String::from_utf8_lossy(&opt_out.stdout);
    let opt_parts: Vec<&str> = opt_stdout.split("### NEXT ###\n").collect();
    assert_eq!(opt_parts.len(), 2, "expected 2 opt chunks: {opt_stdout}");
    assert!(opt_parts[0].contains("module @first"));
    assert!(opt_parts[1].contains("module @second"));

    // 3. run in split text mode with custom output split marker
    let run_text = run_cli(
        &[
            "run",
            "--split-input-file",
            "--output-split-marker=--- RESULT ---",
            "--inputs",
            "2.0,3.0",
            tmp_in_s,
        ],
        None,
    );
    assert!(
        run_text.status.success(),
        "run --split-input-file failed: {}",
        String::from_utf8_lossy(&run_text.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run_text.stdout);
    let run_parts: Vec<&str> = run_stdout.split("--- RESULT ---\n").collect();
    assert_eq!(run_parts.len(), 2, "expected 2 run chunks: {run_stdout}");
    assert!(run_parts[0].contains("4.0") && run_parts[0].contains("6.0"));
    assert!(run_parts[1].contains("4.0") && run_parts[1].contains("9.0"));

    // 4. run --json in split mode emits a JSON array (both without and with -p)
    let run_json = run_cli(
        &[
            "run",
            "--split-input-file",
            "--json",
            "--inputs",
            "2.0,3.0",
            tmp_in_s,
        ],
        None,
    );
    assert!(
        run_json.status.success(),
        "run --split-input-file --json failed: {}",
        String::from_utf8_lossy(&run_json.stderr)
    );
    let parsed_json: serde_json::Value =
        serde_json::from_slice(&run_json.stdout).expect("valid JSON array");
    let arr = parsed_json.as_array().expect("JSON array for split run");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["outputs"], serde_json::json!([[4.0, 6.0]]));
    assert_eq!(arr[1]["outputs"], serde_json::json!([[4.0, 9.0]]));

    let run_json_pass = run_cli(
        &[
            "run",
            "--split-input-file",
            "--json",
            "-p",
            "canonicalize",
            "--inputs",
            "2.0,3.0",
            tmp_in_s,
        ],
        None,
    );
    assert!(
        run_json_pass.status.success(),
        "run --split-input-file --json -p failed: {}",
        String::from_utf8_lossy(&run_json_pass.stderr)
    );
    let parsed_pass: serde_json::Value =
        serde_json::from_slice(&run_json_pass.stdout).expect("valid JSON array with -p");
    let pass_arr = parsed_pass.as_array().expect("JSON array with -p");
    assert_eq!(pass_arr.len(), 2);
    assert_eq!(pass_arr[0]["passed"], serde_json::json!(true));
    assert_eq!(pass_arr[1]["passed"], serde_json::json!(true));

    let _ = fs::remove_file(&tmp_in);
}

#[test]
fn test_cli_split_input_file_error_diagnostics_and_flag_validation() {
    let bad_multi = concat!(
        "module @ok {\n",
        "  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    return %x : tensor<2xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @broken {\n",
        "  func.func @g(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %y = stablehlo.add %x, %x, bogus_kw : tensor<2xf32>\n",
        "    return %y : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let tmp_bad = unique_tmp_path("split_bad", "mlir");
    fs::write(&tmp_bad, bad_multi).expect("write bad split input");
    let tmp_bad_s = tmp_bad.to_str().expect("tmp_bad utf8");

    // Parse error in second chunk must report original-file line 9 (not chunk-local line 3)
    let err_out = run_cli(&["parse", "--split-input-file", tmp_bad_s], None);
    assert!(!err_out.status.success(), "expected parse error");
    let err_stderr = String::from_utf8_lossy(&err_out.stderr);
    assert!(
        err_stderr.contains(&format!("{tmp_bad_s}:9:")),
        "expected original-file line 9 in diagnostic, got:\n{err_stderr}"
    );
    assert!(
        err_stderr.contains("9 |"),
        "expected line 9 gutter in diagnostic, got:\n{err_stderr}"
    );

    // Empty marker must be rejected across opt, parse, and run
    for subcmd in ["opt", "parse", "run"] {
        let out = run_cli(&[subcmd, "--split-input-file=", tmp_bad_s], None);
        assert!(
            !out.status.success(),
            "{subcmd} with empty split marker must fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("must not be empty"),
            "{subcmd} empty marker error mismatch: {stderr}"
        );
    }

    // Incompatible single-file flags rejected when split mode has multiple chunks
    let valid_multi = concat!(
        "module @a {\n",
        "  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    return %x : tensor<2xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @b {\n",
        "  func.func @g(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    return %x : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let tmp_valid = unique_tmp_path("split_valid_flags", "mlir");
    fs::write(&tmp_valid, valid_multi).expect("write valid split input");
    let tmp_valid_s = tmp_valid.to_str().expect("tmp_valid utf8");
    let tmp_aux = unique_tmp_path("split_aux", "out");
    let tmp_aux_s = tmp_aux.to_str().expect("tmp_aux utf8");

    let save_w_out = run_cli(
        &[
            "opt",
            "--split-input-file",
            "--save-weights",
            tmp_aux_s,
            tmp_valid_s,
        ],
        None,
    );
    assert!(!save_w_out.status.success());
    assert!(
        String::from_utf8_lossy(&save_w_out.stderr).contains("--save-weights"),
        "expected --save-weights rejection"
    );

    let telem_out = run_cli(
        &[
            "opt",
            "--split-input-file",
            "--telemetry-json",
            tmp_aux_s,
            tmp_valid_s,
        ],
        None,
    );
    assert!(!telem_out.status.success());
    assert!(
        String::from_utf8_lossy(&telem_out.stderr).contains("--telemetry-json"),
        "expected --telemetry-json rejection"
    );

    let opt_bisect_out = run_cli(
        &["opt", "--split-input-file", "--bisect", tmp_valid_s],
        None,
    );
    assert!(!opt_bisect_out.status.success());
    assert!(
        String::from_utf8_lossy(&opt_bisect_out.stderr).contains("--bisect"),
        "expected opt --bisect rejection"
    );

    let run_bisect_out = run_cli(
        &[
            "run",
            "--split-input-file",
            "-p",
            "canonicalize",
            "--bisect",
            tmp_valid_s,
        ],
        None,
    );
    assert!(!run_bisect_out.status.success());
    assert!(
        String::from_utf8_lossy(&run_bisect_out.stderr).contains("--bisect"),
        "expected run --bisect rejection"
    );

    let _ = fs::remove_file(&tmp_bad);
    let _ = fs::remove_file(&tmp_valid);
    let _ = fs::remove_file(&tmp_aux);
}

#[test]
fn test_cli_inspect_single_file_safetensors_is_lazy() {
    use std::io::Write;

    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("castforge_cli_lazy_inspect_{pid}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");

    // Create a sparse single-file SafeTensors file whose payload (300 MiB) exceeds
    // DEFAULT_MAX_TENSOR_STORE_BYTES (256 MiB). Lazy header-only inspection succeeds
    // instantaneously, whereas reverting to eager load_safetensors_file fails the budget check.
    let payload_bytes: u64 = 300 * 1024 * 1024;
    let elems = payload_bytes / 4;
    let header_json = format!(
        r#"{{"big_weight":{{"dtype":"F32","shape":[{elems}],"data_offsets":[0,{payload_bytes}]}}}}"#
    );
    let header_bytes = header_json.as_bytes();
    let st_path = dir.join("oversized_sparse.safetensors");
    {
        let mut f = fs::File::create(&st_path).expect("create sparse safetensors");
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .expect("write header len");
        f.write_all(header_bytes).expect("write header");
        f.set_len(8 + header_bytes.len() as u64 + payload_bytes)
            .expect("set sparse file length");
    }

    // 1. Standalone `castforge inspect --json <file.safetensors>`
    let st_s = st_path.to_str().expect("utf8 path");
    let out = run_cli(&["inspect", st_s, "--json"], None);
    assert!(
        out.status.success(),
        "lazy single-file inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid inspect json");
    assert_eq!(report["total_parameters"].as_u64(), Some(elems));
    assert_eq!(report["total_weight_bytes"].as_u64(), Some(payload_bytes));

    // 2. `castforge inspect <model.mlir> --weights <file.safetensors> --json`
    let mlir_path = dir.join("model.mlir");
    fs::write(
        &mlir_path,
        format!(
            "module @m {{\n  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {{\n    \
             %c = stablehlo.constant dense_resource<big_weight> : tensor<{elems}xf32>\n    \
             func.return %x : tensor<4xf32>\n  }}\n}}\n"
        ),
    )
    .expect("write model.mlir");
    let mlir_s = mlir_path.to_str().expect("utf8 mlir path");
    let out_w = run_cli(&["inspect", mlir_s, "--weights", st_s, "--json"], None);
    assert!(
        out_w.status.success(),
        "lazy inspect --weights failed: {}",
        String::from_utf8_lossy(&out_w.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_bench_func_inputs_input_file_tolerances_and_mismatch_details() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let multi_func_mlir = r#"
module @bench_cli {
  func.func @first(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.negate %x : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
  func.func @div_fn(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %q = stablehlo.divide %a, %b : tensor<4xf32>
    func.return %q : tensor<4xf32>
  }
}
"#;

    // 1. --func + --inputs + --tolerance/--atol/--rtol + --json
    let ok_out = run_cli(
        &[
            "bench",
            "-",
            "--target",
            "rust",
            "--func",
            "div_fn",
            "--inputs",
            "1.0,-1.0,6.0,-8.0;0.0,0.0,2.0,4.0",
            "--tolerance",
            "1e-5",
            "--atol",
            "1e-6",
            "--rtol",
            "1e-5",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--json",
        ],
        Some(multi_func_mlir),
    );
    assert!(
        ok_out.status.success(),
        "bench --func --inputs failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_json: serde_json::Value =
        serde_json::from_slice(&ok_out.stdout).expect("parse bench json");
    assert_eq!(ok_json["numerics_verified"], true);
    assert!((ok_json["atol"].as_f64().expect("atol") - 1e-6).abs() < 1e-9);
    assert!((ok_json["rtol"].as_f64().expect("rtol") - 1e-5).abs() < 1e-9);
    assert_eq!(ok_json["outputs"][2], 3.0);
    assert_eq!(ok_json["outputs"][3], -2.0);

    // 2. --input-file using a safetensors file
    let inp_path = unique_tmp_path("bench_inputs", "safetensors");
    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "a",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![10.0, 20.0, 30.0, 40.0],
    ));
    store.insert(TensorEntry::from_f32(
        "b",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![2.0, 4.0, 5.0, 8.0],
    ));
    store
        .save_safetensors_file(&inp_path)
        .expect("save safetensors inputs");

    let file_out = run_cli(
        &[
            "bench",
            "-",
            "--target",
            "c",
            "--func",
            "div_fn",
            "--input-file",
            inp_path.to_str().expect("input path utf8"),
            "--warmup",
            "1",
            "--iters",
            "2",
            "--json",
        ],
        Some(multi_func_mlir),
    );
    let _ = fs::remove_file(&inp_path);
    assert!(
        file_out.status.success(),
        "bench --input-file failed: {}",
        String::from_utf8_lossy(&file_out.stderr)
    );
    let file_json: serde_json::Value =
        serde_json::from_slice(&file_out.stdout).expect("parse bench file json");
    assert_eq!(file_json["numerics_verified"], true);
    assert_eq!(
        file_json["outputs"],
        serde_json::json!([5.0, 5.0, 6.0, 5.0])
    );

    // 3. Failure diagnostic prints structured mismatch details (output/element/NaN)
    let fail_out = run_cli(
        &[
            "bench",
            "-",
            "--target",
            "rust",
            "--func",
            "div_fn",
            "--inputs",
            "1.0,-1.0,0.0,6.0;0.0,0.0,0.0,2.0",
            "--warmup",
            "1",
            "--iters",
            "2",
        ],
        Some(multi_func_mlir),
    );
    assert!(
        !fail_out.status.success(),
        "bench on 0.0/0.0 NaN should fail numeric verification"
    );
    let fail_stdout = String::from_utf8_lossy(&fail_out.stdout);
    let fail_stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(fail_stdout.contains("Mismatch Detail:"), "{fail_stdout}");
    assert!(fail_stdout.contains("output[0][2]"), "{fail_stdout}");
    assert!(fail_stdout.contains("NaN"), "{fail_stdout}");
    assert!(fail_stderr.contains("output[0][2]"), "{fail_stderr}");
    assert!(
        fail_stderr.contains("non-finite NaN mismatch"),
        "{fail_stderr}"
    );

    // 4. Multi-output function is rejected before compilation
    let multi_out_mlir = r#"
module @multi_out {
  func.func @forward(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
    %a = stablehlo.negate %x : tensor<2xf32>
    %b = stablehlo.abs %x : tensor<2xf32>
    func.return %a, %b : tensor<2xf32>, tensor<2xf32>
  }
}
"#;
    let multi_err = run_cli(&["bench", "-", "--target", "rust"], Some(multi_out_mlir));
    assert!(!multi_err.status.success());
    let multi_stderr = String::from_utf8_lossy(&multi_err.stderr);
    assert!(
        multi_stderr.contains("single-output functions only"),
        "{multi_stderr}"
    );
    assert!(
        multi_stderr.contains("returns 2 value(s)"),
        "{multi_stderr}"
    );
}

#[test]
fn test_cli_tuning_db_resume_and_downstream_consumption() {
    let mlir_path = unique_tmp_path("tuning_db_matmul", "mlir");
    let db_path = unique_tmp_path("tuning_db_records", "jsonl");
    let mlir_src = concat!(
        "module @tdb_e2e {\n",
        "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
        "    %c = stablehlo.dot_general %a, %b : ",
        "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    func.return %c : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );
    fs::write(&mlir_path, mlir_src).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");
    let db_s = db_path.to_str().expect("db path utf8");

    // 1. autotune --bench-jit --target c --tuning-db db.jsonl --top-k 2
    let run1 = run_cli(
        &[
            "autotune",
            mlir_s,
            "--bench-jit",
            "--target",
            "c",
            "--tuning-db",
            db_s,
            "--top-k",
            "2",
            "--json",
        ],
        None,
    );
    assert!(
        run1.status.success(),
        "autotune run1 failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    let rep1: serde_json::Value = serde_json::from_slice(&run1.stdout).expect("parse run1 json");
    let lines1 = fs::read_to_string(&db_path)
        .expect("read db after run1")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(lines1, 3, "expected baseline + 2 candidates in db.jsonl");

    // 2. Re-run with same --top-k 2: zero new records and identical ranked report.
    let run2 = run_cli(
        &[
            "autotune",
            mlir_s,
            "--bench-jit",
            "--target",
            "c",
            "--tuning-db",
            db_s,
            "--top-k",
            "2",
            "--json",
        ],
        None,
    );
    assert!(
        run2.status.success(),
        "autotune run2 failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let rep2: serde_json::Value = serde_json::from_slice(&run2.stdout).expect("parse run2 json");
    assert_eq!(rep1, rep2, "cached re-run must produce identical report");
    let lines2 = fs::read_to_string(&db_path)
        .expect("read db after run2")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(lines2, lines1, "re-run with same top-k must not append");

    // 3. Re-run with larger --top-k 3: appends only the 1 newly added candidate.
    let run3 = run_cli(
        &[
            "autotune",
            mlir_s,
            "--bench-jit",
            "--target",
            "c",
            "--tuning-db",
            db_s,
            "--top-k",
            "3",
            "--json",
        ],
        None,
    );
    assert!(
        run3.status.success(),
        "autotune run3 failed: {}",
        String::from_utf8_lossy(&run3.stderr)
    );
    let lines3 = fs::read_to_string(&db_path)
        .expect("read db after run3")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(lines3, 4, "top-k=3 must append only 1 new candidate");

    // 4. codegen --target c --tuning-records db.jsonl succeeds without mutating input MLIR.
    let cg_c = run_cli(
        &["codegen", mlir_s, "--target", "c", "--tuning-records", db_s],
        None,
    );
    assert!(
        cg_c.status.success(),
        "codegen --tuning-records failed: {}",
        String::from_utf8_lossy(&cg_c.stderr)
    );
    assert_eq!(
        fs::read_to_string(&mlir_path).expect("read mlir after codegen"),
        mlir_src,
        "input MLIR must not be mutated"
    );

    // 5. Cache miss without --autotune errors with workload hash and target; with --autotune falls
    //    back to analytical search.
    let miss = run_cli(
        &[
            "codegen",
            mlir_s,
            "--target",
            "rust",
            "--tuning-records",
            db_s,
        ],
        None,
    );
    assert!(
        !miss.status.success(),
        "cache miss without --autotune fails"
    );
    let miss_stderr = String::from_utf8_lossy(&miss.stderr);
    assert!(miss_stderr.contains("workload_hash="), "{miss_stderr}");
    assert!(miss_stderr.contains("target=rust"), "{miss_stderr}");

    let fallback = run_cli(
        &[
            "codegen",
            mlir_s,
            "--target",
            "rust",
            "--tuning-records",
            db_s,
            "--autotune",
        ],
        None,
    );
    assert!(
        fallback.status.success(),
        "cache miss with --autotune should fall back: {}",
        String::from_utf8_lossy(&fallback.stderr)
    );

    // 6. bench --target c --tuning-records db.jsonl succeeds and verifies numerics.
    let bench_c = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--tuning-records",
            db_s,
            "--warmup",
            "1",
            "--iters",
            "2",
            "--json",
        ],
        None,
    );
    assert!(
        bench_c.status.success(),
        "bench --tuning-records failed: {}",
        String::from_utf8_lossy(&bench_c.stderr)
    );
    let bench_json: serde_json::Value =
        serde_json::from_slice(&bench_c.stdout).expect("parse bench json");
    assert_eq!(bench_json["numerics_verified"], serde_json::json!(true));

    // 7. Manual schedule override precedence in codegen (--tuning-records + explicit flags) and
    //    chain autotune-schedule(tuning_records=...,target=rust).
    let custom_db = unique_tmp_path("tuning_db_custom", "jsonl");
    let custom_db_s = custom_db.to_str().expect("custom db utf8");
    let module = castforge::ir::parse_mlir(mlir_src).expect("parse mlir");
    let hash = castforge::codegen::compute_workload_hash(&module);
    let mkn_cfg = castforge::codegen::TargetConfig {
        loop_order: castforge::codegen::GemmLoopOrder::Mkn,
        vectorize: true,
        ..castforge::codegen::TargetConfig::default()
    };
    let rec = castforge::codegen::TuningRecord {
        schema_version: castforge::codegen::TUNING_RECORD_SCHEMA_VERSION,
        workload_hash: hash,
        target: castforge::codegen::CodegenTarget::Rust,
        roofline: castforge::codegen::HardwareRoofline::default(),
        config: mkn_cfg,
        min_latency_ns: Some(12.5),
        avg_latency_ns: Some(14.0),
        status: castforge::codegen::AutotuneCandidateStatus::JitVerified,
        recorded_at_unix_s: 1_700_000_000,
    };
    castforge::codegen::TuningDatabase::append_record_to_path(&custom_db, &rec)
        .expect("write custom db");

    // Without override: loop_order=mkn from custom_db (Broadcast-A MKN schedule).
    let cg_from_db = run_cli(
        &[
            "codegen",
            mlir_s,
            "--target",
            "rust",
            "--tuning-records",
            custom_db_s,
        ],
        None,
    );
    assert!(
        cg_from_db.status.success(),
        "codegen rust from custom db failed: {}",
        String::from_utf8_lossy(&cg_from_db.stderr)
    );
    let cg_db_code = String::from_utf8_lossy(&cg_from_db.stdout);

    // With explicit --loop-order nkm override: emitted Rust code differs from MKN schedule.
    let cg_override = run_cli(
        &[
            "codegen",
            mlir_s,
            "--target",
            "rust",
            "--tuning-records",
            custom_db_s,
            "--loop-order",
            "nkm",
        ],
        None,
    );
    assert!(
        cg_override.status.success(),
        "codegen rust with manual override failed: {}",
        String::from_utf8_lossy(&cg_override.stderr)
    );
    let cg_override_code = String::from_utf8_lossy(&cg_override.stdout);
    assert_ne!(
        cg_db_code, cg_override_code,
        "explicit --loop-order must override --tuning-records"
    );

    // Chain stage autotune-schedule(tuning_records=...,target=rust) stamps the DB schedule.
    let chain_spec =
        format!("autotune-schedule(tuning_records={custom_db_s},target=rust) | print-mlir");
    let chain_out = run_cli(&["chain", mlir_s, "-s", &chain_spec], None);
    assert!(
        chain_out.status.success(),
        "chain autotune-schedule failed: {}",
        String::from_utf8_lossy(&chain_out.stderr)
    );
    let chain_mlir = String::from_utf8_lossy(&chain_out.stdout);
    assert!(
        chain_mlir.contains("loop_order = \"mkn\""),
        "expected stamped loop_order=\"mkn\" from DB: {chain_mlir}"
    );

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&db_path);
    let _ = fs::remove_file(&custom_db);
}

#[test]
fn test_cli_tuning_db_roofline_fallback_warning_and_chain_inference() {
    let mlir_path = unique_tmp_path("tuning_rf_matmul", "mlir");
    let db_path = unique_tmp_path("tuning_rf_records", "jsonl");
    let mlir_src = concat!(
        "module @m {\n",
        "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
        "    %c = stablehlo.dot_general %a, %b : ",
        "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    func.return %c : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );
    fs::write(&mlir_path, mlir_src).expect("write mlir");

    let module = castforge::ir::parse_mlir(mlir_src).expect("parse mlir");
    let hash = castforge::codegen::compute_workload_hash(&module);
    let neon_rec = castforge::codegen::TuningRecord {
        schema_version: castforge::codegen::TUNING_RECORD_SCHEMA_VERSION,
        workload_hash: hash.clone(),
        target: castforge::codegen::CodegenTarget::C,
        roofline: castforge::codegen::HardwareRoofline::for_arch("aarch64-neon"),
        config: castforge::codegen::TargetConfig {
            loop_order: castforge::codegen::GemmLoopOrder::Nkm,
            ..castforge::codegen::TargetConfig::default()
        },
        min_latency_ns: Some(8.0),
        avg_latency_ns: Some(9.0),
        status: castforge::codegen::AutotuneCandidateStatus::JitVerified,
        recorded_at_unix_s: 1_700_000_000,
    };
    castforge::codegen::TuningDatabase::append_record_to_path(&db_path, &neon_rec)
        .expect("write neon record");

    let mlir_s = mlir_path.to_str().expect("mlir utf8");
    let db_s = db_path.to_str().expect("db utf8");

    // Cross-arch codegen with --autotune misses aarch64-neon record, warns on stderr, keeps stdout
    // clean.
    let fb = run_cli(
        &[
            "codegen",
            mlir_s,
            "--target",
            "c",
            "--arch",
            "x86_64-avx512",
            "--tuning-records",
            db_s,
            "--autotune",
        ],
        None,
    );
    assert!(
        fb.status.success(),
        "codegen fallback failed: {}",
        String::from_utf8_lossy(&fb.stderr)
    );
    let fb_stderr = String::from_utf8_lossy(&fb.stderr);
    let fb_stdout = String::from_utf8_lossy(&fb.stdout);
    assert!(fb_stderr.contains("[castforge:warn]"), "{fb_stderr}");
    assert!(fb_stderr.contains(&hash), "{fb_stderr}");
    assert!(fb_stderr.contains("target=c"), "{fb_stderr}");
    assert!(fb_stderr.contains("2048.0 GFLOP/s"), "{fb_stderr}");
    assert!(!fb_stdout.contains("[castforge:warn]"), "{fb_stdout}");
    assert!(fb_stdout.contains("void forward("), "{fb_stdout}");

    // Chain infers target=c from downstream codegen-c and honors arch=aarch64-neon roofline.
    let chain_spec =
        format!("autotune-schedule(arch=aarch64-neon,tuning_records={db_s}) | codegen-c");
    let chain_out = run_cli(&["chain", mlir_s, "-s", &chain_spec], None);
    assert!(
        chain_out.status.success(),
        "chain with inferred C target failed: {}",
        String::from_utf8_lossy(&chain_out.stderr)
    );
    let chain_code = String::from_utf8_lossy(&chain_out.stdout);
    assert!(chain_code.contains("void forward("), "{chain_code}");

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&db_path);
}

#[test]
fn test_cli_opt_failure_flushing_and_ir_print_diagnostics() {
    let sample_mlir = r#"
module @diag_test {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.add %x, %x : tensor<4xf32>
    return %a : tensor<4xf32>
  }
}
"#;
    let bad_call_mlir = r#"
module @bad_verify_flush {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = func.call @missing_callee(%x) : (tensor<4xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;

    // 1. verify_strict failure flushes failing IR dump, timing table, and telemetry JSON.
    let fail_tel = unique_tmp_path("fail_flush_tel", "json");
    let fail_tel_s = fail_tel.to_str().expect("fail_tel utf8");
    let fail_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce",
            "--print-ir-after-all",
            "--pass-timing",
            "--telemetry-json",
            fail_tel_s,
        ],
        Some(bad_call_mlir),
    );
    assert!(!fail_out.status.success());
    let fail_stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(
        fail_stderr.contains("// -----// IR Dump After dce Failed //----- //"),
        "expected failing IR dump banner, got:\n{fail_stderr}"
    );
    assert!(
        fail_stderr.contains("CastForge Pass Execution Timing"),
        "expected timing table on failure, got:\n{fail_stderr}"
    );
    assert!(
        fail_stderr.contains("FAILED"),
        "expected FAILED row in timing table, got:\n{fail_stderr}"
    );
    assert!(
        fail_stderr.contains("IR verification failed after pass `dce`"),
        "expected original verification error, got:\n{fail_stderr}"
    );
    let fail_tel_str = fs::read_to_string(&fail_tel).expect("read flushed telemetry json");
    let _ = fs::remove_file(&fail_tel);
    let fail_tel_val: serde_json::Value =
        serde_json::from_str(&fail_tel_str).expect("parse flushed telemetry json");
    let fail_tel_arr = fail_tel_val.as_array().expect("flushed telemetry array");
    assert_eq!(fail_tel_arr.len(), 1);
    assert_eq!(fail_tel_arr[0]["pass_name"], "dce");
    assert_eq!(fail_tel_arr[0]["failed"], true);

    // 2. Typo in --print-ir-before / --print-ir-after produces a Did you mean hint.
    let typo_after = run_cli(
        &["opt", "-", "--print-ir-after=canoncalize"],
        Some(sample_mlir),
    );
    assert!(!typo_after.status.success());
    let typo_after_err = String::from_utf8_lossy(&typo_after.stderr);
    assert!(
        typo_after_err.contains("Did you mean `canonicalize`?"),
        "expected fuzzy suggestion for --print-ir-after typo, got:\n{typo_after_err}"
    );

    let typo_before = run_cli(
        &["opt", "-", "--print-ir-before=canoncalize"],
        Some(sample_mlir),
    );
    assert!(!typo_before.status.success());
    let typo_before_err = String::from_utf8_lossy(&typo_before.stderr);
    assert!(
        typo_before_err.contains("Did you mean `canonicalize`?"),
        "expected fuzzy suggestion for --print-ir-before typo, got:\n{typo_before_err}"
    );

    // 3. Targeting a child pass (`dce`) under default `canonicalize` emits composite guidance.
    let child_warn = run_cli(&["opt", "-", "--print-ir-after=dce"], Some(sample_mlir));
    assert!(child_warn.status.success());
    let child_stderr = String::from_utf8_lossy(&child_warn.stderr);
    assert!(
        child_stderr.contains("runs inside scheduled composite pass `canonicalize`"),
        "expected composite enclosing diagnostic for dce, got:\n{child_stderr}"
    );
    assert!(
        child_stderr.contains("--print-ir-after=canonicalize"),
        "expected actionable flag alternative in diagnostic, got:\n{child_stderr}"
    );

    // 4. Transitive child pass (`dce`) under preset `O2` names `O2` as enclosing composite pass.
    let nested_warn = run_cli(
        &["opt", "-", "-p", "O2", "--print-ir-after=dce"],
        Some(sample_mlir),
    );
    assert!(nested_warn.status.success());
    let nested_stderr = String::from_utf8_lossy(&nested_warn.stderr);
    assert!(
        nested_stderr.contains("runs inside scheduled composite pass `O2`"),
        "expected composite enclosing diagnostic for O2, got:\n{nested_stderr}"
    );
}

#[test]
fn test_cli_bench_percentiles_controls_inputs_csv_and_verify_flags() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let multi_fn_mlir = concat!(
        "module @bench_multi {\n",
        "  func.func @add_fn(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
        "    func.return %c : tensor<4xf32>\n",
        "  }\n",
        "  func.func @mul_fn(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %c = stablehlo.multiply %a, %b : tensor<4xf32>\n",
        "    func.return %c : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let mlir_path = unique_tmp_path("bench_multi", "mlir");
    fs::write(&mlir_path, multi_fn_mlir).expect("write bench_multi.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    let npy_a_path = unique_tmp_path("bench_in_a", "npy");
    fs::write(
        &npy_a_path,
        make_npy_f32(&[4], &[2.0, 3.0, 4.0, 5.0], false),
    )
    .expect("write npy_a");
    let npy_a_s = npy_a_path.to_str().expect("npy_a utf8");

    let mut st_b = TensorStore::new();
    st_b.insert(TensorEntry::from_f32(
        "b",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![10.0, 20.0, 30.0, 40.0],
    ));
    let st_b_path = unique_tmp_path("bench_in_b", "safetensors");
    st_b.save_safetensors_file(&st_b_path)
        .expect("write safetensors b");
    let st_b_s = st_b_path.to_str().expect("st_b utf8");

    // 1. Rust & C99 targets with --func, repeatable --input-file (.npy + .safetensors),
    //    custom --atol/--rtol, --repetitions, and --json
    for target in ["rust", "c"] {
        let out = run_cli(
            &[
                "bench",
                mlir_s,
                "-t",
                target,
                "--func",
                "mul_fn",
                "--input-file",
                npy_a_s,
                "--input-file",
                st_b_s,
                "--warmup",
                "1",
                "--iters",
                "5",
                "--repetitions",
                "2",
                "--atol",
                "1e-5",
                "--rtol",
                "1e-4",
                "--json",
            ],
            None,
        );
        assert!(
            out.status.success(),
            "bench {target} --json failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("parse bench --json");
        assert_eq!(parsed["function_name"], serde_json::json!("mul_fn"));
        assert_eq!(parsed["numerics_verified"], serde_json::json!(true));
        assert_eq!(parsed["verification_skipped"], serde_json::json!(false));
        assert_eq!(parsed["iterations"], serde_json::json!(10));
        assert_eq!(
            parsed["outputs"],
            serde_json::json!([20.0, 60.0, 120.0, 200.0])
        );
        let min_ns = parsed["min_latency_ns"].as_f64().expect("min_latency_ns");
        let p50_ns = parsed["p50_latency_ns"].as_f64().expect("p50_latency_ns");
        let p90_ns = parsed["p90_latency_ns"].as_f64().expect("p90_latency_ns");
        let p95_ns = parsed["p95_latency_ns"].as_f64().expect("p95_latency_ns");
        let p99_ns = parsed["p99_latency_ns"].as_f64().expect("p99_latency_ns");
        let max_ns = parsed["max_latency_ns"].as_f64().expect("max_latency_ns");
        assert!(min_ns <= p50_ns && p50_ns <= p90_ns && p90_ns <= p95_ns);
        assert!(p95_ns <= p99_ns && p99_ns <= max_ns);
        assert!(parsed["stddev_ns"].as_f64().expect("stddev_ns") >= 0.0);
        assert!(parsed["throughput_ips"].as_f64().expect("throughput_ips") > 0.0);
        assert_eq!(
            parsed["repetition_results"]
                .as_array()
                .expect("repetition_results")
                .len(),
            2
        );
        assert_eq!(
            parsed["repetition_aggregates"]["repetitions"],
            serde_json::json!(2)
        );
    }

    // 2. --min-time, --repetitions, --inputs, and --csv formatting (both Rust & C99)
    for target in ["rust", "c"] {
        let csv_out = run_cli(
            &[
                "bench",
                mlir_s,
                "-t",
                target,
                "--func",
                "add_fn",
                "--inputs",
                "1,2,3,4;10,20,30,40",
                "--warmup",
                "1",
                "--iters",
                "2",
                "--min-time",
                "0.02",
                "--repetitions",
                "3",
                "--csv",
            ],
            None,
        );
        assert!(
            csv_out.status.success(),
            "bench {target} --csv failed: {}",
            String::from_utf8_lossy(&csv_out.stderr)
        );
        let csv_text = String::from_utf8_lossy(&csv_out.stdout);
        let lines: Vec<&str> = csv_text.lines().collect();
        // Header + 3 repetition rows + overall + aggregate_mean/median/stddev = 8 lines
        assert_eq!(lines.len(), 8, "unexpected CSV output:\n{csv_text}");
        assert!(lines[0].starts_with("kind,target,function,repetition,iterations,min_ns,max_ns"));
        assert!(lines[1].starts_with(&format!("repetition,{target},add_fn,0,")));
        assert!(lines[2].starts_with(&format!("repetition,{target},add_fn,1,")));
        assert!(lines[3].starts_with(&format!("repetition,{target},add_fn,2,")));
        assert!(lines[4].starts_with(&format!("overall,{target},add_fn,all,")));
        assert!(lines[5].starts_with(&format!("aggregate_mean,{target},add_fn,all,3,")));
        assert!(lines[6].starts_with(&format!("aggregate_median,{target},add_fn,all,3,")));
        assert!(lines[7].starts_with(&format!("aggregate_stddev,{target},add_fn,all,3,")));
        // --min-time 0.02 on a tiny add kernel must run well beyond --iters 2
        let rep0_iters: usize = lines[1]
            .split(',')
            .nth(4)
            .expect("rep0 iters col")
            .parse()
            .expect("parse rep0 iters");
        assert!(
            rep0_iters > 2,
            "expected --min-time to exceed --iters 2 for {target}, got {rep0_iters}"
        );
    }

    // 3. --skip-verify skips numeric verification and succeeds cleanly
    let skip_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--warmup",
            "1",
            "--iters",
            "3",
            "--skip-verify",
            "--json",
        ],
        None,
    );
    assert!(
        skip_out.status.success(),
        "bench --skip-verify failed: {}",
        String::from_utf8_lossy(&skip_out.stderr)
    );
    let skip_json: serde_json::Value =
        serde_json::from_slice(&skip_out.stdout).expect("parse skip-verify json");
    assert_eq!(skip_json["verification_skipped"], serde_json::json!(true));
    assert_eq!(skip_json["numerics_verified"], serde_json::json!(false));

    // 4. Human-readable output with --repetitions and --tolerance
    let human_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--warmup",
            "1",
            "--iters",
            "4",
            "--repetitions",
            "2",
            "--tolerance",
            "1e-4",
        ],
        None,
    );
    assert!(
        human_out.status.success(),
        "bench human output failed: {}",
        String::from_utf8_lossy(&human_out.stderr)
    );
    let human_text = String::from_utf8_lossy(&human_out.stdout);
    assert!(human_text.contains("p50="));
    assert!(human_text.contains("p90="));
    assert!(human_text.contains("p95="));
    assert!(human_text.contains("p99="));
    assert!(human_text.contains("stddev="));
    assert!(human_text.contains("Throughput:"));
    assert!(human_text.contains("Repetition Aggregates (N=2):"));

    // 5. Validation errors: conflicting --json & --csv, invalid --repetitions, invalid --min-time
    let conflict = run_cli(&["bench", mlir_s, "--json", "--csv"], None);
    assert!(!conflict.status.success());
    assert!(
        String::from_utf8_lossy(&conflict.stderr).contains("Conflicting flags"),
        "expected conflicting flags error: {}",
        String::from_utf8_lossy(&conflict.stderr)
    );

    let bad_reps = run_cli(&["bench", mlir_s, "--repetitions", "0"], None);
    assert!(!bad_reps.status.success());
    let bad_reps_stderr = String::from_utf8_lossy(&bad_reps.stderr);
    assert!(
        bad_reps_stderr.contains("--repetitions") && bad_reps_stderr.contains("1.."),
        "expected Clap range error for --repetitions 0, got: {bad_reps_stderr}"
    );

    let bad_time = run_cli(&["bench", mlir_s, "--min-time", "-1.0"], None);
    assert!(!bad_time.status.success());
    assert!(String::from_utf8_lossy(&bad_time.stderr).contains("Invalid --min-time"));

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&npy_a_path);
    let _ = fs::remove_file(&st_b_path);
}

fn validate_chrome_trace_file(path: &std::path::Path) -> Vec<serde_json::Value> {
    let raw = fs::read_to_string(path).expect("read chrome trace json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("parse chrome trace json");
    let events = doc
        .get("traceEvents")
        .and_then(|v| v.as_array())
        .expect("traceEvents array")
        .clone();
    assert!(!events.is_empty(), "expected non-empty traceEvents");
    for ev in &events {
        assert!(ev.get("name").and_then(|v| v.as_str()).is_some());
        assert!(ev.get("cat").and_then(|v| v.as_str()).is_some());
        assert_eq!(ev.get("ph").and_then(|v| v.as_str()), Some("X"));
        assert!(ev.get("ts").and_then(|v| v.as_f64()).is_some());
        assert!(ev.get("dur").and_then(|v| v.as_f64()).is_some());
        assert!(ev.get("pid").and_then(|v| v.as_i64()).is_some());
        assert!(ev.get("tid").and_then(|v| v.as_i64()).is_some());
        let args = ev.get("args").and_then(|v| v.as_object()).expect("args");
        assert!(args.contains_key("result"));
        assert!(args.contains_key("shape"));
        assert!(args.contains_key("dtype"));
        assert!(args.contains_key("calls"));
    }
    events
}

#[test]
fn test_cli_bench_profile_ops_rust_and_c_with_trace_and_json() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    for target in ["rust", "c"] {
        // 1. Text mode with --profile-ops and --trace-out
        let trace_path = unique_tmp_path(&format!("bench_{target}"), "json");
        let trace_s = trace_path.to_str().expect("trace path utf8");
        let out = run_cli(
            &[
                "bench",
                llama_s,
                "--target",
                target,
                "--iters",
                "4",
                "--warmup",
                "1",
                "--profile-ops",
                "--trace-out",
                trace_s,
            ],
            None,
        );
        assert!(
            out.status.success(),
            "bench {target} --profile-ops failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("Numerics Verified: PASSED"));
        assert!(stdout.contains("=== Per-Operator Runtime Profile ==="));
        assert!(stdout.contains("Whole Function (avg):"));
        assert!(stdout.contains("stablehlo.dot_general"));
        let events = validate_chrome_trace_file(&trace_path);
        assert!(events.len() >= 10);
        let _ = fs::remove_file(&trace_path);

        // 2. JSON mode with --trace-out alone (implicitly enables --profile-ops)
        let trace_json_path = unique_tmp_path(&format!("bench_{target}_implicit"), "json");
        let trace_json_s = trace_json_path.to_str().expect("trace json path utf8");
        let json_out = run_cli(
            &[
                "bench",
                llama_s,
                "--target",
                target,
                "--iters",
                "3",
                "--warmup",
                "1",
                "--json",
                "--trace-out",
                trace_json_s,
            ],
            None,
        );
        assert!(
            json_out.status.success(),
            "bench {target} --json --trace-out failed: {}",
            String::from_utf8_lossy(&json_out.stderr)
        );
        let parsed: serde_json::Value =
            serde_json::from_slice(&json_out.stdout).expect("parse bench json");
        assert_eq!(parsed["numerics_verified"], true);
        let op_profiles = parsed["op_profiles"]
            .as_array()
            .expect("op_profiles array in bench json");
        assert!(!op_profiles.is_empty());
        assert_eq!(op_profiles[0]["calls"], 3);
        let _ = validate_chrome_trace_file(&trace_json_path);
        let _ = fs::remove_file(&trace_json_path);
    }

    // 3. Default bench without --profile-ops omits op_profiles and profile table
    let default_json = run_cli(
        &[
            "bench", llama_s, "--target", "rust", "--iters", "2", "--warmup", "1", "--json",
        ],
        None,
    );
    assert!(default_json.status.success());
    let parsed_def: serde_json::Value =
        serde_json::from_slice(&default_json.stdout).expect("parse default bench json");
    assert!(parsed_def.get("op_profiles").is_none());
    assert!(parsed_def["config"].get("profile_ops").is_none());
}

#[test]
fn test_cli_run_profile_ops_straight_line_while_and_case() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    // 1. Straight-line model with --profile-ops, --trace-out, and --json
    let trace_path = unique_tmp_path("run_llama", "json");
    let trace_s = trace_path.to_str().expect("trace path utf8");
    let run_json = run_cli(
        &[
            "run",
            llama_s,
            "--profile-ops",
            "--trace-out",
            trace_s,
            "--json",
        ],
        None,
    );
    assert!(
        run_json.status.success(),
        "run --profile-ops --json failed: {}",
        String::from_utf8_lossy(&run_json.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&run_json.stdout).expect("parse run json");
    assert!(parsed.get("outputs").is_some());
    let ops = parsed["op_profiles"]
        .as_array()
        .expect("op_profiles array in run json");
    assert!(!ops.is_empty());
    let _ = validate_chrome_trace_file(&trace_path);
    let _ = fs::remove_file(&trace_path);

    // 2. Default run without --profile-ops omits op_profiles
    let def_run = run_cli(&["run", llama_s, "--json"], None);
    assert!(def_run.status.success());
    let def_parsed: serde_json::Value =
        serde_json::from_slice(&def_run.stdout).expect("parse default run json");
    assert!(def_parsed.get("op_profiles").is_none());

    // 3. Model with stablehlo.while loop: loop body ops aggregate across iterations
    let while_mlir = concat!(
        "module @while_prof {\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.while %x : (tensor<4xf32>) -> tensor<4xf32> {\n",
        "    ^bb0(%arg0: tensor<4xf32>):\n",
        "      %lim = stablehlo.constant dense<3.0> : tensor<4xf32>\n",
        "      %cond = stablehlo.compare %arg0, %lim, LT\n",
        "        : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>\n",
        "      stablehlo.return %cond : tensor<4xi1>\n",
        "    } {\n",
        "    ^bb0(%arg1: tensor<4xf32>):\n",
        "      %one = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
        "      %next = stablehlo.add %arg1, %one : tensor<4xf32>\n",
        "      stablehlo.return %next : tensor<4xf32>\n",
        "    }\n",
        "    func.return %w : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let while_trace = unique_tmp_path("run_while", "json");
    let while_trace_s = while_trace.to_str().expect("while trace path");
    let while_out = run_cli(
        &[
            "run",
            "--inputs",
            "0.0,0.0,0.0,0.0",
            "--profile-ops",
            "--trace-out",
            while_trace_s,
            "--json",
        ],
        Some(while_mlir),
    );
    assert!(
        while_out.status.success(),
        "run while --profile-ops failed: {}",
        String::from_utf8_lossy(&while_out.stderr)
    );
    let while_json: serde_json::Value =
        serde_json::from_slice(&while_out.stdout).expect("parse while json");
    let while_ops = while_json["op_profiles"]
        .as_array()
        .expect("while op_profiles");
    let add_rec = while_ops
        .iter()
        .find(|r| r["op_name"] == "stablehlo.add")
        .expect("stablehlo.add record inside while body");
    assert_eq!(add_rec["calls"], 3, "expected 3 while loop iterations");
    let while_events = validate_chrome_trace_file(&while_trace);
    assert!(while_events.len() >= 7);
    let _ = fs::remove_file(&while_trace);

    // 4. Model with stablehlo.case: taken branch ops are profiled
    let case_mlir = concat!(
        "module @case_prof {\n",
        "  func.func @main(%idx: tensor<1xf32>, %x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %c = stablehlo.case %idx : (tensor<1xf32>) -> tensor<4xf32> {\n",
        "      %a = stablehlo.add %x, %x : tensor<4xf32>\n",
        "      stablehlo.return %a : tensor<4xf32>\n",
        "    } {\n",
        "      %m = stablehlo.multiply %x, %x : tensor<4xf32>\n",
        "      stablehlo.return %m : tensor<4xf32>\n",
        "    }\n",
        "    func.return %c : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let case_out = run_cli(
        &["run", "--inputs", "1.0;2.0,3.0,4.0,5.0", "--profile-ops"],
        Some(case_mlir),
    );
    assert!(
        case_out.status.success(),
        "run case --profile-ops failed: {}",
        String::from_utf8_lossy(&case_out.stderr)
    );
    let case_stdout = String::from_utf8_lossy(&case_out.stdout);
    assert!(case_stdout.contains("=== Per-Operator Runtime Profile ==="));
    assert!(case_stdout.contains("stablehlo.multiply"));
    assert!(!case_stdout.contains("stablehlo.add"));
}

#[test]
fn test_cli_conflicting_profiling_flags_and_csv_trace_out() {
    let chunk_one = concat!(
        "module @chunk1 {\n",
        "  func.func @main() -> tensor<2xf32> {\n",
        "    %a = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>\n",
        "    %b = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>\n",
        "    %c = stablehlo.add %a, %b : tensor<2xf32>\n",
        "    func.return %c : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let chunk_two = concat!(
        "module @chunk2 {\n",
        "  func.func @main() -> tensor<2xf32> {\n",
        "    %a = stablehlo.constant dense<[2.0, 3.0]> : tensor<2xf32>\n",
        "    %b = stablehlo.constant dense<[4.0, 5.0]> : tensor<2xf32>\n",
        "    %c = stablehlo.multiply %a, %b : tensor<2xf32>\n",
        "    func.return %c : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );

    // 1. Multi-chunk `run --split-input-file --trace-out` fails up front without writing trace
    let two_chunk_mlir = format!("{chunk_one}// -----\n{chunk_two}");
    let multi_trace = unique_tmp_path("run_multi_split_trace", "json");
    let multi_trace_s = multi_trace.to_str().expect("multi trace path utf8");
    let multi_out = run_cli(
        &["run", "--split-input-file", "--trace-out", multi_trace_s],
        Some(&two_chunk_mlir),
    );
    assert!(
        !multi_out.status.success(),
        "expected multi-chunk run --split-input-file --trace-out to fail"
    );
    assert!(
        !multi_trace.exists(),
        "multi-chunk rejection must not create trace file"
    );
    let multi_err = String::from_utf8_lossy(&multi_out.stderr);
    assert!(
        multi_err.contains("--trace-out") && multi_err.contains("--split-input-file"),
        "expected conflicting flags in error, got: {multi_err}"
    );
    assert!(
        multi_err.contains("--profile-ops") && multi_err.contains("--json"),
        "expected recovery guidance in error, got: {multi_err}"
    );

    // 2. Single-chunk `run --split-input-file --trace-out` succeeds and writes Chrome Trace JSON
    let single_trace = unique_tmp_path("run_single_split_trace", "json");
    let single_trace_s = single_trace.to_str().expect("single trace path utf8");
    let single_out = run_cli(
        &["run", "--split-input-file", "--trace-out", single_trace_s],
        Some(chunk_one),
    );
    assert!(
        single_out.status.success(),
        "single-chunk run --split-input-file --trace-out failed: {}",
        String::from_utf8_lossy(&single_out.stderr)
    );
    let single_events = validate_chrome_trace_file(&single_trace);
    assert!(
        !single_events.is_empty(),
        "expected trace events in single-chunk Chrome Trace JSON"
    );
    let _ = fs::remove_file(&single_trace);

    // 3. `bench --csv --profile-ops` fails up front before loading inputs or JIT compiling
    let missing_path = unique_tmp_path("nonexistent_bench_conflict", "mlir");
    let missing_s = missing_path.to_str().expect("missing path utf8");
    let bench_conflict = run_cli(&["bench", missing_s, "--csv", "--profile-ops"], None);
    assert!(
        !bench_conflict.status.success(),
        "expected bench --csv --profile-ops to fail"
    );
    let conflict_err = String::from_utf8_lossy(&bench_conflict.stderr);
    assert!(
        conflict_err.contains("--profile-ops") && conflict_err.contains("--csv"),
        "expected conflicting flags in error, got: {conflict_err}"
    );
    assert!(
        conflict_err.contains("--json")
            && conflict_err.contains("default text")
            && conflict_err.contains("--trace-out"),
        "expected recovery guidance in error, got: {conflict_err}"
    );

    // 4. `bench --csv --trace-out` (without `--profile-ops`) writes trace, emits clean CSV on
    //    stdout, and prints the trace notice to stderr
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");
    let csv_trace = unique_tmp_path("bench_csv_trace", "json");
    let csv_trace_s = csv_trace.to_str().expect("csv trace path utf8");
    let csv_out = run_cli(
        &[
            "bench",
            llama_s,
            "--target",
            "rust",
            "--iters",
            "2",
            "--warmup",
            "1",
            "--csv",
            "--trace-out",
            csv_trace_s,
        ],
        None,
    );
    assert!(
        csv_out.status.success(),
        "bench --csv --trace-out failed: {}",
        String::from_utf8_lossy(&csv_out.stderr)
    );
    let csv_stdout = String::from_utf8_lossy(&csv_out.stdout);
    let csv_stderr = String::from_utf8_lossy(&csv_out.stderr);
    assert!(
        csv_stdout.starts_with("kind,target,function,repetition,iterations,"),
        "expected valid CSV header on stdout, got: {csv_stdout}"
    );
    assert!(
        csv_stdout.contains("\nrepetition,rust,"),
        "expected CSV repetition row on stdout, got: {csv_stdout}"
    );
    assert!(
        !csv_stdout.contains("Chrome Trace written to:"),
        "trace notice must not pollute CSV stdout: {csv_stdout}"
    );
    assert!(
        csv_stderr.contains("Chrome Trace written to:") && csv_stderr.contains(csv_trace_s),
        "expected Chrome Trace notice on stderr, got: {csv_stderr}"
    );
    let csv_events = validate_chrome_trace_file(&csv_trace);
    assert!(csv_events.len() >= 10);
    let _ = fs::remove_file(&csv_trace);
}

#[test]
fn test_cli_codegen_loop_ir_and_chain_surface_weight_errors() {
    use castforge::ir::{
        DType, Dim, GgmlBlockStorage, GgmlType, Module, TensorBacking, TensorEntry, TensorStore,
        TensorType, export_gguf_bytes,
    };

    // 1. `castforge codegen -t loop-ir` on a truncated SafeTensors file surfaces path + I/O error
    //    and never emits a 0.0 splat.
    let st_path = unique_tmp_path("trunc_loop_ir", "safetensors");
    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "w",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    let mut st_bytes = store.to_safetensors_bytes().expect("serialize safetensors");
    // Keep header intact so lazy indexing succeeds, but truncate the tensor payload.
    st_bytes.truncate(st_bytes.len() - 8);
    fs::write(&st_path, &st_bytes).expect("write truncated safetensors");

    let mlir = concat!(
        "module @trunc_loop_ir {\n",
        "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.constant dense_resource<w> : tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let st_s = st_path.to_str().expect("st path utf8");
    let out = run_cli(&["codegen", "-t", "loop-ir", "--weights", st_s], Some(mlir));
    let _ = fs::remove_file(&st_path);

    assert!(
        !out.status.success(),
        "codegen -t loop-ir must fail on truncated external weight file"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stderr.contains(st_s),
        "stderr missing path {st_s}: {stderr}"
    );
    assert!(
        !stdout.contains("splat(0.0"),
        "stdout must not emit 0.0 splat: {stdout}"
    );

    // 2. `castforge chain -s "import-gguf | lower-to-loops"` now lowers valid IQ4_XS cleanly.
    let gguf_path = unique_tmp_path("iq4_xs_loop_ir", "gguf");
    let mut module = Module::new(Some("iq4_xs_cli".to_string()));
    module.tensor_store.insert(TensorEntry {
        name: "w_iq4".to_string(),
        ty: TensorType::new(vec![Dim::Static(256)], DType::F32),
        backing: TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::IQ4_XS,
            storage: GgmlBlockStorage::InMemory(vec![0u8; 136]),
        },
    });
    let bytes = export_gguf_bytes(&module).expect("export IQ4_XS pass-through GGUF");
    fs::write(&gguf_path, bytes).expect("write IQ4_XS GGUF");

    let gguf_s = gguf_path.to_str().expect("gguf path utf8");
    let chain_out = run_cli(
        &["chain", gguf_s, "-s", "import-gguf | lower-to-loops"],
        None,
    );
    let _ = fs::remove_file(&gguf_path);

    assert!(
        chain_out.status.success(),
        "chain import-gguf | lower-to-loops must succeed on valid IQ4_XS tensor: {}",
        String::from_utf8_lossy(&chain_out.stderr)
    );
}

fn run_cli_bytes(args: &[&str], stdin_data: Option<&[u8]>) -> Output {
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
            .write_all(input)
            .expect("write binary stdin to castforge");
    }
    child.wait_with_output().expect("wait for castforge")
}

#[test]
fn test_cli_chain_file_backed_external_onnx_and_stdin_rejection() {
    fn pb_varint(buf: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut b = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                b |= 0x80;
            }
            buf.push(b);
            if val == 0 {
                break;
            }
        }
    }
    fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_varint(buf, u64::from((field << 3) | 2));
        pb_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }
    fn pb_i64(buf: &mut Vec<u8>, field: u32, v: i64) {
        pb_varint(buf, u64::from(field << 3));
        pb_varint(buf, v as u64);
    }

    let dir = std::env::temp_dir().join(format!(
        "castforge_cli_chain_ext_onnx_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");

    let mut raw = Vec::new();
    for v in [10.0_f32, 20.0, 30.0, 40.0] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(dir.join("model.onnx_data"), &raw).expect("write sidecar");

    let enc_vi = |name: &str| {
        let mut shape = Vec::new();
        for d in [2_i64, 2_i64] {
            let mut dim = Vec::new();
            pb_i64(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tty = Vec::new();
        pb_i64(&mut tty, 1, 1);
        pb_bytes(&mut tty, 2, &shape);
        let mut ty = Vec::new();
        pb_bytes(&mut ty, 1, &tty);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, name.as_bytes());
        pb_bytes(&mut vi, 2, &ty);
        vi
    };

    let mut init = Vec::new();
    pb_i64(&mut init, 1, 2);
    pb_i64(&mut init, 1, 2);
    pb_i64(&mut init, 2, 1);
    pb_bytes(&mut init, 8, b"ext_weight");
    let mut kv_loc = Vec::new();
    pb_bytes(&mut kv_loc, 1, b"location");
    pb_bytes(&mut kv_loc, 2, b"model.onnx_data");
    pb_bytes(&mut init, 13, &kv_loc);
    pb_i64(&mut init, 14, 1);

    let mut node = Vec::new();
    pb_bytes(&mut node, 1, b"x");
    pb_bytes(&mut node, 1, b"ext_weight");
    pb_bytes(&mut node, 2, b"y");
    pb_bytes(&mut node, 3, b"mm0");
    pb_bytes(&mut node, 4, b"MatMul");

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_bytes(&mut graph, 2, b"cli_ext_onnx");
    pb_bytes(&mut graph, 5, &init);
    pb_bytes(&mut graph, 11, &enc_vi("x"));
    pb_bytes(&mut graph, 12, &enc_vi("y"));

    let mut model_bytes = Vec::new();
    pb_i64(&mut model_bytes, 1, 9);
    pb_bytes(&mut model_bytes, 7, &graph);

    let model_path = dir.join("model.onnx");
    fs::write(&model_path, &model_bytes).expect("write model.onnx");
    let model_s = model_path.to_str().expect("utf8 path");

    // 1. Disk path succeeds via file-backed import_onnx_file
    let ok_out = run_cli(
        &["chain", model_s, "-s", "import-onnx-bytes | print-mlir"],
        None,
    );
    assert!(
        ok_out.status.success(),
        "chain external ONNX from disk failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let mlir = String::from_utf8_lossy(&ok_out.stdout);
    assert!(
        mlir.contains("ext_weight") && mlir.contains("stablehlo.dot_general"),
        "expected external weight and MatMul in MLIR: {mlir}"
    );

    // 2. Stdin ("-") rejects external data with plain CLI guidance (no internal Rust API name)
    let err_out = run_cli_bytes(
        &["chain", "-", "-s", "import-onnx-bytes | print-mlir"],
        Some(&model_bytes),
    );
    assert!(
        !err_out.status.success(),
        "expected external-data ONNX over stdin to fail"
    );
    let stderr = String::from_utf8_lossy(&err_out.stderr);
    assert!(stderr.contains("ext_weight"), "unexpected stderr: {stderr}");
    assert!(stderr.contains("EXTERNAL"), "unexpected stderr: {stderr}");
    assert!(
        stderr.contains("on-disk file path"),
        "expected plain CLI guidance in stderr: {stderr}"
    );
    assert!(
        !stderr.contains("import_onnx_file"),
        "stderr must not expose internal Rust function name: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_chain_file_backed_split_gguf_large_gguf_and_stdin_fallback() {
    use castforge::ir::{GgmlType, GgufMetadataValue, MAX_INLINE_DENSE_ELEMENTS};

    fn build_gguf_header(
        metadata: &[(&str, GgufMetadataValue)],
        tensors: &[(&str, &[u64], GgmlType, u64)],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (k, v) in metadata {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            match v {
                GgufMetadataValue::UInt16(n) => out.extend_from_slice(&n.to_le_bytes()),
                GgufMetadataValue::Int32(n) => out.extend_from_slice(&n.to_le_bytes()),
                GgufMetadataValue::String(s) => {
                    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
                _ => panic!("unsupported test metadata type"),
            }
        }
        for (name, dims, ty, offset) in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        let rem = out.len() % 32;
        if rem != 0 {
            out.resize(out.len() + (32 - rem), 0);
        }
        out
    }

    let dir = std::env::temp_dir().join(format!("castforge_cli_chain_gguf_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create gguf test dir");

    // 1. Split GGUF checkpoint (2 shards)
    let mut f32_payload = Vec::new();
    for v in [1.0_f32, 2.0, 3.0, 4.0] {
        f32_payload.extend_from_slice(&v.to_le_bytes());
    }
    let mut shard1_bytes = build_gguf_header(
        &[
            (
                "general.name",
                GgufMetadataValue::String("ChainSplit".to_string()),
            ),
            ("split.no", GgufMetadataValue::UInt16(0)),
            ("split.count", GgufMetadataValue::UInt16(2)),
            ("split.tensors.count", GgufMetadataValue::Int32(2)),
        ],
        &[("blk.0.attn_q.weight", &[4], GgmlType::F32, 0)],
    );
    shard1_bytes.extend_from_slice(&f32_payload);

    let mut shard2_bytes = build_gguf_header(
        &[
            ("split.no", GgufMetadataValue::UInt16(1)),
            ("split.count", GgufMetadataValue::UInt16(2)),
            ("split.tensors.count", GgufMetadataValue::Int32(2)),
        ],
        &[("blk.1.ffn_norm.weight", &[4], GgmlType::F32, 0)],
    );
    shard2_bytes.extend_from_slice(&f32_payload);

    let shard1_path = dir.join("model-00001-of-00002.gguf");
    let shard2_path = dir.join("model-00002-of-00002.gguf");
    fs::write(&shard1_path, &shard1_bytes).expect("write shard1");
    fs::write(&shard2_path, &shard2_bytes).expect("write shard2");

    let shard1_s = shard1_path.to_str().expect("shard1 utf8");
    let split_out = run_cli(&["chain", shard1_s, "-s", "import-gguf | print-mlir"], None);
    assert!(
        split_out.status.success(),
        "chain split GGUF failed: {}",
        String::from_utf8_lossy(&split_out.stderr)
    );
    let split_mlir = String::from_utf8_lossy(&split_out.stdout);
    assert!(
        split_mlir.contains("blk.0.attn_q.weight") && split_mlir.contains("blk.1.ffn_norm.weight"),
        "expected tensors from both shards in MLIR: {split_mlir}"
    );

    // 2. Large (>16M-element) sparse Q4_K GGUF file
    let elems_per_tensor = ((MAX_INLINE_DENSE_ELEMENTS / 2) + 256) as u64;
    let bytes_per_tensor = GgmlType::Q4_K
        .tensor_byte_size(elems_per_tensor as usize)
        .expect("Q4_K byte size") as u64;
    let large_header = build_gguf_header(
        &[],
        &[
            (
                "blk.0.attn_q.weight",
                &[elems_per_tensor],
                GgmlType::Q4_K,
                0,
            ),
            (
                "blk.0.attn_k.weight",
                &[elems_per_tensor],
                GgmlType::Q4_K,
                bytes_per_tensor,
            ),
        ],
    );
    let large_path = dir.join("large_sparse.gguf");
    {
        let mut f = fs::File::create(&large_path).expect("create large gguf");
        f.write_all(&large_header).expect("write large header");
        f.set_len(large_header.len() as u64 + bytes_per_tensor * 2)
            .expect("extend sparse large gguf");
    }
    let large_s = large_path.to_str().expect("large utf8");
    let large_out = run_cli(&["chain", large_s, "-s", "import-gguf | print-mlir"], None);
    assert!(
        large_out.status.success(),
        "chain >16M GGUF failed: {}",
        String::from_utf8_lossy(&large_out.stderr)
    );
    let large_mlir = String::from_utf8_lossy(&large_out.stdout);
    assert!(
        large_mlir.contains("blk.0.attn_q.weight") && large_mlir.contains("blk.0.attn_k.weight"),
        "expected large GGUF tensors in MLIR: {large_mlir}"
    );

    // 3. Stdin fallback for a single-file GGUF buffer
    let mut single_bytes = build_gguf_header(&[], &[("stdin.weight", &[4], GgmlType::F32, 0)]);
    single_bytes.extend_from_slice(&f32_payload);
    let stdin_out = run_cli_bytes(
        &["chain", "-", "-s", "import-gguf | print-mlir"],
        Some(&single_bytes),
    );
    assert!(
        stdin_out.status.success(),
        "chain GGUF from stdin failed: {}",
        String::from_utf8_lossy(&stdin_out.stderr)
    );
    let stdin_mlir = String::from_utf8_lossy(&stdin_out.stdout);
    assert!(
        stdin_mlir.contains("stdin.weight"),
        "expected stdin GGUF tensor in MLIR: {stdin_mlir}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_chain_file_backed_sharded_safetensors_index() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let dir = std::env::temp_dir().join(format!(
        "castforge_cli_chain_sharded_st_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create sharded st dir");

    let mut shard1 = TensorStore::new();
    shard1.insert(TensorEntry::from_f32(
        "layer0.weight".to_string(),
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    shard1
        .save_safetensors_file(dir.join("model-00001-of-00002.safetensors"))
        .expect("write shard1");

    let mut shard2 = TensorStore::new();
    shard2.insert(TensorEntry::from_f32(
        "layer1.weight".to_string(),
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        vec![5.0, 6.0, 7.0, 8.0],
    ));
    shard2
        .save_safetensors_file(dir.join("model-00002-of-00002.safetensors"))
        .expect("write shard2");

    let index_path = dir.join("model.safetensors.index.json");
    let index_json = r#"{
        "weight_map": {
            "layer0.weight": "model-00001-of-00002.safetensors",
            "layer1.weight": "model-00002-of-00002.safetensors"
        }
    }"#;
    fs::write(&index_path, index_json).expect("write index.json");

    let idx_s = index_path.to_str().expect("index utf8");
    let out = run_cli(
        &["chain", idx_s, "-s", "import-safetensors | print-mlir"],
        None,
    );
    assert!(
        out.status.success(),
        "chain sharded safetensors failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mlir = String::from_utf8_lossy(&out.stdout);
    assert!(
        mlir.contains("layer0.weight") && mlir.contains("layer1.weight"),
        "expected tensors from both safetensors shards in MLIR: {mlir}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_unified_arch_loop_order_and_simd_isa_aliases() {
    let mlir = concat!(
        "module @parity {\n",
        "  func.func @main(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
        "    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]\n",
        "      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    func.return %c : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );

    // 1. CLI accepts opencl, webgpu, and wgsl arch profiles
    for arch in ["opencl", "webgpu", "wgsl"] {
        let out = run_cli(&["codegen", "-", "-t", "wgsl", "--arch", arch], Some(mlir));
        assert!(
            out.status.success(),
            "CLI rejected --arch {arch}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. CLI accepts broadcast-a / broadcast_a loop orders and unified FFI SIMD ISA aliases
    for order in ["broadcast-a", "broadcast_a"] {
        let out = run_cli(
            &["codegen", "-", "-t", "c", "--loop-order", order],
            Some(mlir),
        );
        assert!(
            out.status.success(),
            "CLI rejected --loop-order {order}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for isa in [
        "fma",
        "avx512f",
        "armv9",
        "riscv",
        "wasm32",
        "wasm_simd128",
        "wasmsimd128",
    ] {
        let out = run_cli(&["codegen", "-", "-t", "c", "--simd-isa", isa], Some(mlir));
        assert!(
            out.status.success(),
            "CLI rejected --simd-isa {isa}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 3. CLI rejects invalid arch/loop-order/simd-isa with hints and list-targets guidance
    let bad_arch = run_cli(&["codegen", "-", "-t", "c", "--arch", "webgp"], Some(mlir));
    assert!(!bad_arch.status.success());
    let bad_arch_err = String::from_utf8_lossy(&bad_arch.stderr);
    assert!(bad_arch_err.contains("Unknown hardware architecture profile `webgp`"));
    assert!(bad_arch_err.contains("Did you mean `webgpu`?"));
    assert!(bad_arch_err.contains("castforge list-targets"));

    let bad_isa = run_cli(
        &["codegen", "-", "-t", "c", "--simd-isa", "avx22"],
        Some(mlir),
    );
    assert!(!bad_isa.status.success());
    let bad_isa_err = String::from_utf8_lossy(&bad_isa.stderr);
    assert!(bad_isa_err.contains("Unknown SIMD ISA `avx22`"));
    assert!(bad_isa_err.contains("Did you mean `avx2`?"));
}

#[test]
fn test_cli_declarative_constraints_and_pre_dispatch_validation() {
    let missing_path = "/tmp/castforge_must_not_be_read_before_validation.mlir";

    // 1. codegen with non-library target (-t c) rejects native library flags before I/O
    for (flag, extra) in [
        ("--emit-format", vec!["--emit-format", "static"]),
        ("--cc", vec!["--cc", "clang"]),
        ("--ar", vec!["--ar", "llvm-ar"]),
        (
            "--target-triple",
            vec!["--target-triple", "aarch64-linux-gnu"],
        ),
        ("--target-cpu", vec!["--target-cpu", "skylake"]),
        ("--target-features", vec!["--target-features", "+avx2"]),
        ("--sysroot", vec!["--sysroot", "/opt/arm64-sysroot"]),
        ("--linker", vec!["--linker", "lld"]),
        ("--cflag", vec!["--cflag", "--gcc-toolchain=/opt/gcc-arm"]),
        ("--ldflag", vec!["--ldflag", "-Wl,-rpath,$ORIGIN"]),
    ] {
        let mut args = vec!["codegen", "-t", "c", missing_path];
        args.extend(extra);
        let out = run_cli(&args, None);
        assert!(!out.status.success(), "codegen -t c with {flag} must fail");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(flag) && stderr.contains("-t lib"),
            "expected {flag} and `-t lib` in error, got: {stderr}"
        );
    }

    // 2. codegen -t lib rejects --ar with --emit-format shared (explicit/default) or object
    for extra in [
        vec!["--emit-format", "shared", "--ar", "llvm-ar"],
        vec!["--ar", "llvm-ar"],
        vec!["--emit-format", "object", "--ar", "llvm-ar"],
    ] {
        let mut args = vec!["codegen", "-t", "lib", missing_path];
        args.extend(extra.clone());
        let out = run_cli(&args, None);
        assert!(
            !out.status.success(),
            "codegen -t lib with {extra:?} must fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--ar") && stderr.contains("--emit-format static"),
            "expected --ar / --emit-format static error, got: {stderr}"
        );
    }

    // 2b. codegen -t lib rejects --linker and --ldflag with --emit-format object or static
    for (flag, extra) in [
        (
            "--linker",
            vec!["--emit-format", "object", "--linker", "lld"],
        ),
        (
            "--linker",
            vec!["--emit-format", "static", "--linker", "lld"],
        ),
        (
            "--ldflag",
            vec!["--emit-format", "object", "--ldflag", "-L/opt/libs"],
        ),
        (
            "--ldflag",
            vec!["--emit-format", "static", "--ldflag", "-L/opt/libs"],
        ),
    ] {
        let mut args = vec!["codegen", "-t", "lib", missing_path];
        args.extend(extra.clone());
        let out = run_cli(&args, None);
        assert!(
            !out.status.success(),
            "codegen -t lib with {extra:?} must fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(flag) && stderr.contains("--emit-format shared"),
            "expected {flag} / --emit-format shared error, got: {stderr}"
        );
    }

    // 2c. codegen -t lib rejects empty/whitespace-only --sysroot and --linker before I/O
    for (flag, val) in [
        ("--sysroot", ""),
        ("--sysroot", "   "),
        ("--linker", ""),
        ("--linker", "   "),
    ] {
        let out = run_cli(&["codegen", "-t", "lib", missing_path, flag, val], None);
        assert!(
            !out.status.success(),
            "codegen -t lib with {flag} {val:?} must fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(flag) && stderr.contains("empty"),
            "expected empty {flag} error, got: {stderr}"
        );
    }

    // 3. autotune without --bench-jit rejects --tuning-db, --allow-analytical-fallback, -t wgsl
    for extra in [
        vec!["--tuning-db", "tuning.jsonl"],
        vec!["--allow-analytical-fallback"],
        vec!["-t", "wgsl"],
    ] {
        let mut args = vec!["autotune", missing_path];
        args.extend(extra.clone());
        let out = run_cli(&args, None);
        assert!(
            !out.status.success(),
            "autotune without --bench-jit ({extra:?}) must fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--bench-jit"),
            "expected --bench-jit in Clap error for {extra:?}, got: {stderr}"
        );
    }

    // 4. opt, run, parse reject standalone --output-split-marker and empty --output-split-marker
    for subcmd in ["opt", "run", "parse"] {
        let standalone = run_cli(
            &[subcmd, "--output-split-marker", "###", missing_path],
            None,
        );
        assert!(
            !standalone.status.success(),
            "{subcmd} with standalone --output-split-marker must fail"
        );
        let standalone_err = String::from_utf8_lossy(&standalone.stderr);
        assert!(
            standalone_err.contains("--split-input-file"),
            "{subcmd} standalone --output-split-marker error mismatch: {standalone_err}"
        );

        let empty = run_cli(
            &[
                subcmd,
                "--split-input-file",
                "--output-split-marker",
                "",
                missing_path,
            ],
            None,
        );
        assert!(
            !empty.status.success(),
            "{subcmd} with empty --output-split-marker must fail"
        );
        let empty_err = String::from_utf8_lossy(&empty.stderr);
        assert!(
            empty_err.contains("must not be empty"),
            "{subcmd} empty --output-split-marker error mismatch: {empty_err}"
        );
    }

    // 5. bench --iters 0 and --repetitions 0 fail at parse time before I/O
    for flag in ["--iters", "--repetitions"] {
        let out = run_cli(&["bench", missing_path, flag, "0"], None);
        assert!(!out.status.success(), "bench {flag} 0 must fail");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(flag) && stderr.contains("1.."),
            "expected Clap range error for bench {flag} 0, got: {stderr}"
        );
    }

    // 6. profile, autotune, and chain reject 0, -1, NaN, inf for peak-gflops and peak-bw-gbps
    for subcmd in ["profile", "autotune"] {
        for flag in ["--peak-gflops", "--peak-bw-gbps"] {
            for bad in ["0", "-1", "NaN", "inf"] {
                let out = run_cli(&[subcmd, missing_path, flag, bad], None);
                assert!(!out.status.success(), "{subcmd} {flag} {bad} must fail");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    stderr.contains(flag) && stderr.contains("must be finite and > 0"),
                    "unexpected error for {subcmd} {flag} {bad}: {stderr}"
                );
            }
        }
    }

    for stage in ["roofline-report", "autotune-schedule"] {
        for key in ["peak_gflops", "peak_bw_gbps"] {
            for bad in ["0", "-1", "NaN", "inf"] {
                let spec = format!("{stage}({key}={bad})");
                let out = run_cli(&["chain", missing_path, "-s", &spec], None);
                assert!(!out.status.success(), "chain -s {spec} must fail");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    stderr.contains(key) && stderr.contains("finite"),
                    "unexpected error for chain -s {spec}: {stderr}"
                );
            }
        }
    }
}

#[test]
fn test_cli_gpu_workgroup_size_propagation_and_validation() {
    let multi_mlir = concat!(
        "module @cli_wg {\n",
        "  func.func @forward(%x: tensor<2x4xf32>, %w: tensor<4x4xf32>) -> tensor<2x4xf32> {\n",
        "    %t1 = stablehlo.tanh %x : tensor<2x4xf32>\n",
        "    %t2 = stablehlo.dot_general %t1, %w : ",
        "(tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>\n",
        "    %t3 = stablehlo.exponential %t2 : tensor<2x4xf32>\n",
        "    func.return %t3 : tensor<2x4xf32>\n",
        "  }\n",
        "}\n",
    );

    // 1. --workgroup-size 32 propagates into all five GPU targets without silent clamping.
    for (target, expected) in [
        ("wgsl", "@compute @workgroup_size(32)"),
        ("cuda", "const unsigned int threads = 32u;"),
        ("hip", "const unsigned int threads = 32u;"),
        ("msl", "[[max_total_threads_per_threadgroup(32)]]"),
        ("opencl", "__attribute__((work_group_size_hint(32, 1, 1)))"),
    ] {
        let out = run_cli(
            &["codegen", "-t", target, "--workgroup-size", "32"],
            Some(multi_mlir),
        );
        assert!(
            out.status.success(),
            "codegen -t {target} --workgroup-size 32 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(expected),
            "target {target} missing `{expected}`:\n{stdout}"
        );
    }

    // 2. Invalid --workgroup-size values return clear errors in codegen and chain.
    for bad in ["0", "2048"] {
        let out = run_cli(
            &["codegen", "-t", "wgsl", "--workgroup-size", bad],
            Some(multi_mlir),
        );
        assert!(!out.status.success(), "--workgroup-size {bad} must fail");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("Invalid workgroup size"),
            "unexpected stderr for --workgroup-size {bad}: {stderr}"
        );

        let chain_spec = format!("codegen(target=wgsl,workgroup_size={bad})");
        let chain_out = run_cli(&["chain", "--stages", &chain_spec], Some(multi_mlir));
        assert!(
            !chain_out.status.success(),
            "chain workgroup_size={bad} must fail"
        );
        let chain_stderr = String::from_utf8_lossy(&chain_out.stderr);
        assert!(
            chain_stderr.contains("Invalid workgroup size"),
            "unexpected chain stderr for workgroup_size={bad}: {chain_stderr}"
        );
    }
}

#[test]
fn test_cli_dialect_resources_roundtrip_opt_parse_reduce_warnings_and_save_weights() {
    // Build an inline model with >64 constant elements (8x16 = 128 elements) so fold-weights and
    // fuse-gemm promote weights to dense_resource<...> in TensorStore.
    let mut w_vals = Vec::with_capacity(128);
    for i in 0..128 {
        w_vals.push(((i % 7) as f32 - 3.0) * 0.25);
    }
    let w_rows: Vec<String> = w_vals
        .chunks(16)
        .map(|row| {
            let elems: Vec<String> = row.iter().map(|v| format!("{v:.2}")).collect();
            format!("[{}]", elems.join(", "))
        })
        .collect();
    let w_lit = format!("[{}]", w_rows.join(", "));
    let scale_lit = (0..16)
        .map(|i| format!("{:.2}", 0.5 + (i as f32) * 0.1))
        .collect::<Vec<_>>()
        .join(", ");
    let inline_model = format!(
        concat!(
            "module @promoted_weights {{\n",
            "  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x16xf32> {{\n",
            "    %w = stablehlo.constant dense<{w}> : tensor<8x16xf32>\n",
            "    %s = stablehlo.constant dense<[{s}]> : tensor<16xf32>\n",
            "    %mm = stablehlo.dot_general %x, %w : ",
            "(tensor<2x8xf32>, tensor<8x16xf32>) -> tensor<2x16xf32>\n",
            "    %sb = stablehlo.broadcast_in_dim %s, dims = [1] : ",
            "(tensor<16xf32>) -> tensor<2x16xf32>\n",
            "    %y = stablehlo.multiply %mm, %sb : tensor<2x16xf32>\n",
            "    return %y : tensor<2x16xf32>\n",
            "  }}\n",
            "}}\n",
        ),
        w = w_lit,
        s = scale_lit,
    );

    // Baseline execution on original inline model.
    let base_run = run_cli(&["run", "--json"], Some(&inline_model));
    assert!(
        base_run.status.success(),
        "baseline run failed: {}",
        String::from_utf8_lossy(&base_run.stderr)
    );
    let base_json: serde_json::Value =
        serde_json::from_slice(&base_run.stdout).expect("parse baseline json");

    let assert_outputs_close = |a: &serde_json::Value, b: &serde_json::Value, tol: f64| {
        let a_arr = a.as_array().expect("outputs array a");
        let b_arr = b.as_array().expect("outputs array b");
        assert_eq!(a_arr.len(), b_arr.len());
        for (ta, tb) in a_arr.iter().zip(b_arr.iter()) {
            let va = ta.as_array().expect("tensor a");
            let vb = tb.as_array().expect("tensor b");
            assert_eq!(va.len(), vb.len());
            for (xa, xb) in va.iter().zip(vb.iter()) {
                let da = xa.as_f64().expect("f64 a");
                let db = xb.as_f64().expect("f64 b");
                assert!(
                    (da - db).abs() <= tol,
                    "output mismatch: {da} vs {db} (tol {tol})"
                );
            }
        }
    };

    // 1. opt -p fold-weights promotes >64-element weight to dense_resource + dialect_resources,
    //    and piped `run` executes cleanly without --save-weights with matching outputs.
    let opt_fold = run_cli(&["opt", "-p", "fold-weights"], Some(&inline_model));
    assert!(
        opt_fold.status.success(),
        "opt fold-weights failed: {}",
        String::from_utf8_lossy(&opt_fold.stderr)
    );
    let fold_mlir = String::from_utf8_lossy(&opt_fold.stdout);
    assert!(
        fold_mlir.contains("dense_resource<"),
        "expected promoted dense_resource:\n{fold_mlir}"
    );
    assert!(
        fold_mlir.contains("dialect_resources"),
        "expected trailing dialect_resources block:\n{fold_mlir}"
    );
    let fold_run = run_cli(&["run", "--json"], Some(&fold_mlir));
    assert!(
        fold_run.status.success(),
        "run on fold-weights output failed: {}",
        String::from_utf8_lossy(&fold_run.stderr)
    );
    let fold_json: serde_json::Value =
        serde_json::from_slice(&fold_run.stdout).expect("parse fold run json");
    assert_outputs_close(&base_json["outputs"], &fold_json["outputs"], 1e-5);

    // 2. opt -p fuse-gemm horizontally fuses two 8x8 matmuls (128 > 64 fused elements) into a
    //    promoted dense_resource<fused_horiz_w> + dialect_resources that executes cleanly in `run`.
    let w8_rows: Vec<String> = (0..8)
        .map(|r| {
            let elems: Vec<String> = (0..8)
                .map(|c| format!("{:.2}", ((r * 8 + c) % 5) as f32 * 0.25))
                .collect();
            format!("[{}]", elems.join(", "))
        })
        .collect();
    let w8_lit = format!("[{}]", w8_rows.join(", "));
    let gemm_model = format!(
        concat!(
            "module @gemm_promoted {{\n",
            "  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x8xf32> {{\n",
            "    %w1 = stablehlo.constant dense<{w}> : tensor<8x8xf32>\n",
            "    %w2 = stablehlo.constant dense<{w}> : tensor<8x8xf32>\n",
            "    %a = stablehlo.dot_general %x, %w1 : ",
            "(tensor<2x8xf32>, tensor<8x8xf32>) -> tensor<2x8xf32>\n",
            "    %b = stablehlo.dot_general %x, %w2 : ",
            "(tensor<2x8xf32>, tensor<8x8xf32>) -> tensor<2x8xf32>\n",
            "    %y = stablehlo.add %a, %b : tensor<2x8xf32>\n",
            "    return %y : tensor<2x8xf32>\n",
            "  }}\n",
            "}}\n",
        ),
        w = w8_lit,
    );
    let gemm_base = run_cli(&["run", "--json"], Some(&gemm_model));
    assert!(
        gemm_base.status.success(),
        "gemm baseline run failed: {}",
        String::from_utf8_lossy(&gemm_base.stderr)
    );
    let gemm_base_json: serde_json::Value =
        serde_json::from_slice(&gemm_base.stdout).expect("parse gemm base json");
    let opt_gemm = run_cli(&["opt", "-p", "fuse-gemm"], Some(&gemm_model));
    assert!(
        opt_gemm.status.success(),
        "opt fuse-gemm failed: {}",
        String::from_utf8_lossy(&opt_gemm.stderr)
    );
    let gemm_mlir = String::from_utf8_lossy(&opt_gemm.stdout);
    assert!(
        gemm_mlir.contains("dense_resource<fused_horiz_w>"),
        "expected fuse-gemm promoted dense_resource:\n{gemm_mlir}"
    );
    assert!(
        gemm_mlir.contains("dialect_resources"),
        "expected fuse-gemm dialect_resources block:\n{gemm_mlir}"
    );
    let gemm_run = run_cli(&["run", "--json"], Some(&gemm_mlir));
    assert!(
        gemm_run.status.success(),
        "run on fuse-gemm output failed: {}",
        String::from_utf8_lossy(&gemm_run.stderr)
    );
    let gemm_run_json: serde_json::Value =
        serde_json::from_slice(&gemm_run.stdout).expect("parse gemm run json");
    assert_eq!(gemm_base_json["outputs"], gemm_run_json["outputs"]);

    // 3. `parse` preserves dialect_resources verbatim and executes cleanly via `run`.
    let parsed_out = run_cli(&["parse"], Some(&fold_mlir));
    assert!(
        parsed_out.status.success(),
        "parse failed: {}",
        String::from_utf8_lossy(&parsed_out.stderr)
    );
    let parsed_mlir = String::from_utf8_lossy(&parsed_out.stdout);
    assert!(parsed_mlir.contains("dialect_resources"));
    let parsed_run = run_cli(&["run", "--json"], Some(&parsed_mlir));
    assert!(
        parsed_run.status.success(),
        "run after parse failed: {}",
        String::from_utf8_lossy(&parsed_run.stderr)
    );
    let parsed_json: serde_json::Value =
        serde_json::from_slice(&parsed_run.stdout).expect("parse parsed_run json");
    assert_eq!(fold_json["outputs"], parsed_json["outputs"]);

    // 4. `reduce` preserves referenced dialect_resources in candidate temp files & final output.
    let bin = env!("CARGO_BIN_EXE_castforge");
    let reduce_src = concat!(
        "module @reduce_res {\n",
        "  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %w = stablehlo.constant dense_resource<w_live> : tensor<2xf32>\n",
        "    %dead = stablehlo.constant dense_resource<w_dead> : tensor<2xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<2xf32>\n",
        "    return %y : tensor<2xf32>\n",
        "  }\n",
        "}\n",
        "{-#\n",
        "  dialect_resources: {\n",
        "    builtin: {\n",
        "      w_live: \"0x0000803f00000040\",\n",
        "      w_dead: \"0x0000404000008040\"\n",
        "    }\n",
        "  }\n",
        "#-}\n",
    );
    let reduce_cmd = format!("{bin} run {{}} --inputs \"1.0,2.0\"");
    let reduced_out = run_cli(&["reduce", "--test", &reduce_cmd], Some(reduce_src));
    assert!(
        reduced_out.status.success(),
        "reduce with dialect_resources failed: {}",
        String::from_utf8_lossy(&reduced_out.stderr)
    );
    let reduced_mlir = String::from_utf8_lossy(&reduced_out.stdout);
    assert!(
        reduced_mlir.contains("dialect_resources"),
        "reduced MLIR must retain referenced dialect_resources:\n{reduced_mlir}"
    );
    assert!(
        reduced_mlir.contains("w_live"),
        "reduced MLIR must retain w_live:\n{reduced_mlir}"
    );
    assert!(
        !reduced_mlir.contains("w_dead"),
        "reduced MLIR must drop unreferenced w_dead:\n{reduced_mlir}"
    );

    // 5. Over-budget omission emits an actionable stderr warning naming count and remediation.
    let cap_out = run_cli(
        &[
            "opt",
            "-p",
            "fold-weights",
            "--max-inline-resource-bytes",
            "16",
        ],
        Some(&inline_model),
    );
    assert!(cap_out.status.success());
    let cap_stdout = String::from_utf8_lossy(&cap_out.stdout);
    let cap_stderr = String::from_utf8_lossy(&cap_out.stderr);
    assert!(
        !cap_stdout.contains("dialect_resources"),
        "over-budget weight must be omitted under auto cap"
    );
    assert!(
        cap_stderr.contains("omitted 1 referenced weight resource(s)"),
        "expected omission count warning, got:\n{cap_stderr}"
    );
    assert!(
        cap_stderr.contains("--save-weights") && cap_stderr.contains("--emit-resources=always"),
        "expected remediation flags in warning, got:\n{cap_stderr}"
    );

    // --emit-resources=always overrides the byte cap and eliminates the omission warning.
    let always_out = run_cli(
        &[
            "opt",
            "-p",
            "fold-weights",
            "--max-inline-resource-bytes",
            "16",
            "--emit-resources=always",
        ],
        Some(&inline_model),
    );
    assert!(always_out.status.success());
    assert!(String::from_utf8_lossy(&always_out.stdout).contains("dialect_resources"));
    assert!(!String::from_utf8_lossy(&always_out.stderr).contains("omitted"));

    // 6. Passing --save-weights under default Auto mode writes .safetensors and skips duplicate
    //    dialect_resources in MLIR without emitting an omission warning.
    let sw_path = unique_tmp_path("opt_save_weights_auto", "safetensors");
    let sw_str = sw_path.to_str().expect("sw_path utf8");
    let sw_out = run_cli(
        &["opt", "-p", "fold-weights", "--save-weights", sw_str],
        Some(&inline_model),
    );
    assert!(
        sw_out.status.success(),
        "opt --save-weights failed: {}",
        String::from_utf8_lossy(&sw_out.stderr)
    );
    let sw_mlir = String::from_utf8_lossy(&sw_out.stdout);
    let sw_stderr = String::from_utf8_lossy(&sw_out.stderr);
    assert!(
        !sw_mlir.contains("dialect_resources"),
        "Auto mode must skip duplicate dialect_resources when --save-weights is set:\n{sw_mlir}"
    );
    assert!(
        !sw_stderr.contains("omitted"),
        "No omission warning expected when --save-weights is set:\n{sw_stderr}"
    );
    assert!(sw_path.exists());
    // Executing the saved MLIR with -w <saved.safetensors> succeeds with matching outputs.
    let sw_run = run_cli(&["run", "-w", sw_str, "--json"], Some(&sw_mlir));
    assert!(
        sw_run.status.success(),
        "run with saved weights failed: {}",
        String::from_utf8_lossy(&sw_run.stderr)
    );
    let sw_run_json: serde_json::Value =
        serde_json::from_slice(&sw_run.stdout).expect("parse sw_run json");
    assert_eq!(fold_json["outputs"], sw_run_json["outputs"]);
    let _ = fs::remove_file(&sw_path);

    // 7. Direct-pass supports --emit-resources=never and prints omission warning.
    let dp_out = run_cli(
        &["fold-weights", "--emit-resources=never"],
        Some(&inline_model),
    );
    assert!(dp_out.status.success());
    assert!(!String::from_utf8_lossy(&dp_out.stdout).contains("dialect_resources"));
    let dp_stderr = String::from_utf8_lossy(&dp_out.stderr);
    assert!(
        dp_stderr.contains("[castforge:direct-pass] warning: omitted 1"),
        "expected direct-pass omission warning, got:\n{dp_stderr}"
    );
}

#[test]
fn test_cli_opt_ir_dumps_reproducers_and_dump_pass_pipeline() {
    let valid_mlir = r#"
module @debug_flags {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %dead = stablehlo.add %x, %x : tensor<4xf32>
    %y = stablehlo.negate %x : tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;
    let bad_verify_mlir = r#"
module @bad_verify_repro {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = func.call @missing_callee(%x) : (tensor<4xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;

    // 1. --print-ir-after-failure is silent on passing pipeline, prints once on failure.
    let quiet_pass = run_cli(
        &["opt", "-", "-p", "dce,cse", "--print-ir-after-failure"],
        Some(valid_mlir),
    );
    assert!(
        quiet_pass.status.success(),
        "quiet passing opt failed: {}",
        String::from_utf8_lossy(&quiet_pass.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&quiet_pass.stderr).contains("IR Dump"),
        "passing run must not emit IR dump"
    );

    let quiet_fail = run_cli(
        &["opt", "-", "-p", "dce", "--print-ir-after-failure"],
        Some(bad_verify_mlir),
    );
    assert!(!quiet_fail.status.success());
    let quiet_fail_err = String::from_utf8_lossy(&quiet_fail.stderr);
    assert_eq!(
        quiet_fail_err
            .matches("// -----// IR Dump After dce Failed //----- //")
            .count(),
        1,
        "expected exactly one failure IR dump, got:\n{quiet_fail_err}"
    );
    assert!(quiet_fail_err.contains("module @bad_verify_repro"));

    // 2. --print-ir-tree-dir writes numbered per-pass .mlir files without duplicating to stderr.
    let tree_dir = unique_tmp_path("ir_tree_dumps", "dir");
    let tree_dir_s = tree_dir.to_str().expect("tree_dir utf8");
    let tree_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "fold-views,cse,dce",
            "--print-ir-tree-dir",
            tree_dir_s,
            "--print-ir-after-all",
        ],
        Some(valid_mlir),
    );
    assert!(
        tree_out.status.success(),
        "tree dir opt failed: {}",
        String::from_utf8_lossy(&tree_out.stderr)
    );
    let tree_stderr = String::from_utf8_lossy(&tree_out.stderr);
    assert!(
        !tree_stderr.contains("IR Dump"),
        "tree dir mode must not duplicate IR dumps to stderr:\n{tree_stderr}"
    );
    let mut tree_files: Vec<String> = fs::read_dir(&tree_dir)
        .expect("read tree_dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    tree_files.sort();
    assert_eq!(
        tree_files,
        vec![
            "000_after_fold-views.mlir",
            "001_after_cse.mlir",
            "002_after_dce.mlir",
        ]
    );
    for fname in &tree_files {
        let content = fs::read_to_string(tree_dir.join(fname)).expect("read tree file");
        castforge::ir::parse_mlir(&content).expect("tree dump file must be parseable MLIR");
    }
    let _ = fs::remove_dir_all(&tree_dir);

    // 2b. --print-ir-tree-dir without explicit before/after flags defaults to after-all,
    //     or after-failure when --print-ir-after-failure is also set.
    let default_dir = unique_tmp_path("ir_tree_default", "dir");
    let default_dir_s = default_dir.to_str().expect("default_dir utf8");
    let default_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce,cse",
            "--print-ir-tree-dir",
            default_dir_s,
        ],
        Some(valid_mlir),
    );
    assert!(default_out.status.success());
    let mut default_files: Vec<String> = fs::read_dir(&default_dir)
        .expect("read default_dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    default_files.sort();
    assert_eq!(
        default_files,
        vec!["000_after_dce.mlir", "001_after_cse.mlir"]
    );
    let _ = fs::remove_dir_all(&default_dir);

    let fail_only_dir = unique_tmp_path("ir_tree_fail_only", "dir");
    let fail_only_dir_s = fail_only_dir.to_str().expect("fail_only_dir utf8");
    let fail_only_pass = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce,cse",
            "--print-ir-tree-dir",
            fail_only_dir_s,
            "--print-ir-after-failure",
        ],
        Some(valid_mlir),
    );
    assert!(fail_only_pass.status.success());
    assert_eq!(
        fs::read_dir(&fail_only_dir)
            .expect("read fail_only_dir")
            .count(),
        0,
        "tree dir with --print-ir-after-failure only must write 0 files on pass"
    );
    let _ = fs::remove_dir_all(&fail_only_dir);

    // 3. --crash-reproducer writes a parseable .mlir reproducer on pass & verifier failures.
    let verify_repro = unique_tmp_path("verify_repro", "mlir");
    let verify_repro_s = verify_repro.to_str().expect("verify_repro utf8");
    let verify_tel = unique_tmp_path("verify_repro_tel", "json");
    let verify_tel_s = verify_tel.to_str().expect("verify_tel utf8");
    let verify_fail = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce",
            "--crash-reproducer",
            verify_repro_s,
            "--telemetry-json",
            verify_tel_s,
        ],
        Some(bad_verify_mlir),
    );
    assert!(!verify_fail.status.success());
    let verify_fail_stderr = String::from_utf8_lossy(&verify_fail.stderr);
    assert!(
        verify_fail_stderr.contains(&format!(
            "[castforge:reproducer] Saved crash reproducer to {verify_repro_s}"
        )),
        "expected reproducer notice on stderr, got:\n{verify_fail_stderr}"
    );
    assert!(
        verify_tel.exists(),
        "telemetry json must still be flushed on error"
    );
    let verify_repro_text = fs::read_to_string(&verify_repro).expect("read verify_repro");
    assert!(verify_repro_text.contains("// Mode: global"));
    assert!(verify_repro_text.contains("// Failing pass: dce"));
    assert!(verify_repro_text.contains("// Pass pipeline: dce"));
    castforge::ir::parse_mlir(&verify_repro_text).expect("verify reproducer must be parseable");
    let _ = fs::remove_file(&verify_repro);
    let _ = fs::remove_file(&verify_tel);

    // 4. Global vs --local-reproducer on a multi-pass failure where pass 1 modifies IR and
    //    pass 2 fails (compose-functions with missing target function).
    let global_repro = unique_tmp_path("global_repro", "mlir");
    let global_repro_s = global_repro.to_str().expect("global_repro utf8");
    let global_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce,compose-functions(first=missing_fn)",
            "--crash-reproducer",
            global_repro_s,
        ],
        Some(valid_mlir),
    );
    assert!(!global_out.status.success());
    let global_text = fs::read_to_string(&global_repro).expect("read global_repro");
    assert!(global_text.contains("// Mode: global"));
    assert!(global_text.contains("// Failing pass: compose-functions"));
    assert!(global_text.contains("// Pass pipeline: dce,compose-functions(first=missing_fn)"));
    assert!(
        global_text.contains("stablehlo.add"),
        "global reproducer must capture initial pre-pipeline IR"
    );
    castforge::ir::parse_mlir(&global_text).expect("global reproducer must be parseable");
    let _ = fs::remove_file(&global_repro);

    let local_repro = unique_tmp_path("local_repro", "mlir");
    let local_repro_s = local_repro.to_str().expect("local_repro utf8");
    let local_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce,compose-functions(first=missing_fn)",
            "--crash-reproducer",
            local_repro_s,
            "--local-reproducer",
        ],
        Some(valid_mlir),
    );
    assert!(!local_out.status.success());
    let local_text = fs::read_to_string(&local_repro).expect("read local_repro");
    assert!(local_text.contains("// Mode: local"));
    assert!(local_text.contains("// Failing pass: compose-functions"));
    assert!(local_text.contains("// Pass pipeline: compose-functions(first=missing_fn)"));
    assert!(
        !local_text.contains("stablehlo.add"),
        "local reproducer must capture post-dce pre-pass IR"
    );
    castforge::ir::parse_mlir(&local_text).expect("local reproducer must be parseable");

    // Replaying the local reproducer with its single-pass pipeline reproduces the same failure.
    let replay_out = run_cli(
        &[
            "opt",
            local_repro_s,
            "-p",
            "compose-functions(first=missing_fn)",
        ],
        None,
    );
    assert!(!replay_out.status.success());
    assert!(
        String::from_utf8_lossy(&replay_out.stderr).contains("missing_fn"),
        "replaying local reproducer must reproduce the failure"
    );
    let _ = fs::remove_file(&local_repro);

    // 5. --local-reproducer without --crash-reproducer is rejected at CLI parse time.
    let bad_local = run_cli(
        &["opt", "-", "-p", "dce", "--local-reproducer"],
        Some(valid_mlir),
    );
    assert!(!bad_local.status.success());
    let bad_local_err = String::from_utf8_lossy(&bad_local.stderr);
    assert!(
        bad_local_err.contains("--crash-reproducer"),
        "expected clap requires error mentioning --crash-reproducer, got:\n{bad_local_err}"
    );

    // 6. --crash-reproducer is rejected with multi-chunk --split-input-file.
    let split_input = format!("{valid_mlir}\n// -----\n{valid_mlir}");
    let split_repro = unique_tmp_path("split_repro", "mlir");
    let split_repro_s = split_repro.to_str().expect("split_repro utf8");
    let split_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce",
            "--split-input-file",
            "--crash-reproducer",
            split_repro_s,
        ],
        Some(&split_input),
    );
    assert!(!split_out.status.success());
    assert!(
        String::from_utf8_lossy(&split_out.stderr)
            .contains("--crash-reproducer is not supported with --split-input-file")
    );

    // 7. --dump-pass-pipeline prints canonical options and expanded composite child passes.
    let dump_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "O1 | quantize(bits=8)",
            "--dump-pass-pipeline",
        ],
        Some(valid_mlir),
    );
    assert!(
        dump_out.status.success(),
        "--dump-pass-pipeline failed: {}",
        String::from_utf8_lossy(&dump_out.stderr)
    );
    let dump_stderr = String::from_utf8_lossy(&dump_out.stderr);
    assert!(dump_stderr.contains("// Pass pipeline: O1,quantize(bits=8)"));
    assert!(dump_stderr.contains("//   1. O1"));
    assert!(dump_stderr.contains("-> inline-calls"));
    assert!(dump_stderr.contains("-> canonicalize"));
    assert!(dump_stderr.contains("//   2. quantize(bits=8)"));
    assert!(!String::from_utf8_lossy(&dump_out.stdout).contains("// Pass pipeline:"));
}

#[test]
fn test_cli_codegen_parallel_false_conflicts_with_threads() {
    let mlir = r#"
module @thr_conflict {
  func.func @main(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %z = stablehlo.add %x, %y : tensor<4x4xf32>
    func.return %z : tensor<4x4xf32>
  }
}
"#;
    let out = run_cli(
        &[
            "codegen",
            "-",
            "-t",
            "c",
            "--parallel=false",
            "--threads",
            "4",
        ],
        Some(mlir),
    );
    assert!(
        !out.status.success(),
        "codegen --parallel=false --threads 4 must fail"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Conflicting flags"),
        "expected conflicting flags diagnostic, got: {stderr}"
    );
}

#[test]
fn test_cli_autotune_parallel_jit_arch_simd_and_search_space_flags() {
    let mlir_path = unique_tmp_path("autotune_par_simd", "mlir");
    let stamped_path = unique_tmp_path("autotune_par_simd_out", "mlir");
    let db_path = unique_tmp_path("autotune_par_simd_db", "jsonl");
    let mlir_src = concat!(
        "module @par_simd_gemm {\n",
        "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
        "    %c = stablehlo.dot_general %a, %b : ",
        "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    func.return %c : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );
    fs::write(&mlir_path, mlir_src).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");
    let stamped_s = stamped_path.to_str().expect("stamped path utf8");
    let db_s = db_path.to_str().expect("db path utf8");

    // 1. --arch x86_64-avx2 stamps simd_isa and simd_width onto compute ops in -o out.mlir.
    let arch_out = run_cli(
        &[
            "autotune",
            mlir_s,
            "--arch",
            "x86_64-avx2",
            "-o",
            stamped_s,
            "--json",
        ],
        None,
    );
    assert!(
        arch_out.status.success(),
        "autotune --arch x86_64-avx2 failed: {}",
        String::from_utf8_lossy(&arch_out.stderr)
    );
    let arch_json: serde_json::Value =
        serde_json::from_slice(&arch_out.stdout).expect("parse arch json");
    assert_eq!(arch_json["best"]["config"]["simd_isa"], "Avx2");
    assert_eq!(arch_json["best"]["config"]["simd_width"], 8);
    let stamped_mlir = fs::read_to_string(&stamped_path).expect("read stamped mlir");
    assert!(
        stamped_mlir.contains("simd_isa = \"avx2\""),
        "expected simd_isa = \"avx2\" in stamped MLIR:\n{stamped_mlir}"
    );
    assert!(
        stamped_mlir.contains("simd_width = 8"),
        "expected simd_width = 8 in stamped MLIR:\n{stamped_mlir}"
    );

    // 2. --tile-sizes 16,64 --max-candidates 25 evaluates only L1 tiles 16 and 64.
    let tile_out = run_cli(
        &[
            "autotune",
            mlir_s,
            "--tile-sizes",
            "16,64",
            "--max-candidates",
            "25",
            "--json",
        ],
        None,
    );
    assert!(
        tile_out.status.success(),
        "autotune --tile-sizes failed: {}",
        String::from_utf8_lossy(&tile_out.stderr)
    );
    let tile_json: serde_json::Value =
        serde_json::from_slice(&tile_out.stdout).expect("parse tile json");
    let tile_cands = tile_json["candidates"]
        .as_array()
        .expect("candidates array");
    assert!(!tile_cands.is_empty());
    assert!(tile_cands.len() <= 25);
    for cand in tile_cands {
        let tm = cand["config"]["tile_m"].as_u64().expect("tile_m u64");
        assert!(tm == 16 || tm == 64, "unexpected tile_m={tm}");
    }

    // 3. --max-candidates 25 without narrowing retains 25 candidates (> default 15 cap).
    let cap_out = run_cli(
        &["autotune", mlir_s, "--max-candidates", "25", "--json"],
        None,
    );
    assert!(
        cap_out.status.success(),
        "autotune --max-candidates 25 failed: {}",
        String::from_utf8_lossy(&cap_out.stderr)
    );
    let cap_json: serde_json::Value =
        serde_json::from_slice(&cap_out.stdout).expect("parse cap json");
    assert_eq!(
        cap_json["candidates"].as_array().expect("candidates").len(),
        25
    );

    // 4. --bench-jit --jobs 2 compiles in parallel, caches in --tuning-db, and isolates simd_isa.
    let par_run = run_cli(
        &[
            "autotune",
            mlir_s,
            "--bench-jit",
            "--target",
            "c",
            "--jobs",
            "2",
            "--top-k",
            "2",
            "--tuning-db",
            db_s,
            "--json",
        ],
        None,
    );
    assert!(
        par_run.status.success(),
        "parallel jit autotune failed: {}",
        String::from_utf8_lossy(&par_run.stderr)
    );
    let db_lines_1 = fs::read_to_string(&db_path)
        .expect("read db after run1")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(db_lines_1, 3);

    // Re-running with --jobs 2 hits cache and appends zero records.
    let cached_run = run_cli(
        &[
            "autotune",
            mlir_s,
            "--bench-jit",
            "--target",
            "c",
            "--jobs",
            "2",
            "--top-k",
            "2",
            "--tuning-db",
            db_s,
            "--json",
        ],
        None,
    );
    assert!(cached_run.status.success());
    let db_lines_2 = fs::read_to_string(&db_path)
        .expect("read db after run2")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(db_lines_2, db_lines_1);

    // 5. Invalid flags (--jobs 0, unknown --simd-isa, empty lists, 0 bounds) exit non-zero.
    let bad_cases: &[(&[&str], &str)] = &[
        (
            &["autotune", mlir_s, "--bench-jit", "--jobs", "0"],
            "--jobs",
        ),
        (&["autotune", mlir_s, "--jobs", "0"], "--jobs"),
        (&["autotune", mlir_s, "--simd-isa", "bogus_isa"], "SIMD ISA"),
        (&["autotune", mlir_s, "--tile-sizes", ""], "--tile-sizes"),
        (
            &["autotune", mlir_s, "--tile-sizes", "16,,64"],
            "--tile-sizes",
        ),
        (&["autotune", mlir_s, "--unrolls", "0"], "--unrolls"),
        (
            &["autotune", mlir_s, "--split-k-values", "0"],
            "--split-k-values",
        ),
        (
            &["autotune", mlir_s, "--max-candidates", "0"],
            "--max-candidates",
        ),
        (
            &[
                "autotune",
                mlir_s,
                "--tile-sizes",
                "0",
                "--l2-tile-sizes",
                "64",
            ],
            "no valid schedule combination",
        ),
        (
            &["autotune", mlir_s, "--tile-sizes", "16", "--unrolls", "2"],
            "no valid schedule combination",
        ),
    ];
    for (args, expected_needle) in bad_cases {
        let out = run_cli(args, None);
        assert!(!out.status.success(), "expected failure for args {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_needle),
            "expected stderr for {args:?} to contain `{expected_needle}`, got:\n{stderr}"
        );
    }

    // 6. Positive CLI tests for --l2-tile-sizes, --unrolls, --split-k-values, and --simd-isa.
    let pos_l2 = run_cli(
        &[
            "autotune",
            mlir_s,
            "--tile-sizes",
            "16",
            "--l2-tile-sizes",
            "64",
            "--unrolls",
            "1",
            "--split-k-values",
            "1",
            "--arch",
            "x86_64-avx512",
            "--simd-isa",
            "avx2",
            "--json",
        ],
        None,
    );
    assert!(
        pos_l2.status.success(),
        "l2/arch/simd-isa autotune failed: {}",
        String::from_utf8_lossy(&pos_l2.stderr)
    );
    let pos_l2_json = String::from_utf8_lossy(&pos_l2.stdout);
    assert!(pos_l2_json.contains("\"l2_tile_size\": 64"));
    assert!(pos_l2_json.contains("\"simd_isa\": \"Avx2\""));

    let pos_unroll_sk = run_cli(
        &[
            "autotune",
            mlir_s,
            "--tile-sizes",
            "0",
            "--l2-tile-sizes",
            "0",
            "--unrolls",
            "1,2",
            "--split-k-values",
            "1,2",
            "--max-candidates",
            "64",
            "--json",
        ],
        None,
    );
    assert!(
        pos_unroll_sk.status.success(),
        "unrolls/split-k autotune failed: {}",
        String::from_utf8_lossy(&pos_unroll_sk.stderr)
    );
    let pos_usk_json = String::from_utf8_lossy(&pos_unroll_sk.stdout);
    assert!(pos_usk_json.contains("\"unroll_factor\": 2"));
    assert!(pos_usk_json.contains("\"split_k\": 2"));

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&stamped_path);
    let _ = fs::remove_file(&db_path);
}

#[test]
fn test_cli_export_gguf_quant_targets_and_format_mismatch() {
    use castforge::ir::{DType, GgmlType, TensorBacking, import_gguf_bytes};

    let mlir = r#"module @gguf_quant_cli {
  func.func @main(%x: tensor<1x256xf32>) -> tensor<1x256xf32> {
    %w = stablehlo.constant dense<1.25> : tensor<1x256xf32>
    %s = stablehlo.constant dense<0.5> : tensor<f32>
    %b = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> tensor<1x256xf32>
    %p = stablehlo.multiply %w, %b : tensor<1x256xf32>
    %y = stablehlo.add %x, %p : tensor<1x256xf32>
    return %y : tensor<1x256xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("gguf_quant_input", "mlir");
    fs::write(&mlir_path, mlir).expect("write input mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");

    // 1. Quantized block targets (including K-quants: q4_k, q5_k, q6_k).
    let quant_cases = [
        ("q4_k", GgmlType::Q4_K),
        ("q5_k", GgmlType::Q5_K),
        ("q6_k", GgmlType::Q6_K),
        ("q4_0", GgmlType::Q4_0),
        ("q8_0", GgmlType::Q8_0),
        ("q8_k", GgmlType::Q8_K),
    ];
    for (flag_val, expected_ggml) in quant_cases {
        let out_gguf = unique_tmp_path(&format!("gguf_quant_{flag_val}"), "gguf");
        let out_s = out_gguf.to_str().expect("out gguf path utf8");
        let res = run_cli(
            &["export", mlir_s, "-o", out_s, "--gguf-quant", flag_val],
            None,
        );
        assert!(
            res.status.success(),
            "export --gguf-quant {flag_val} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let bytes = fs::read(&out_gguf).expect("read exported gguf");
        let _ = fs::remove_file(&out_gguf);
        assert!(bytes.starts_with(b"GGUF"));

        let imported = import_gguf_bytes(&bytes).expect("import exported quantized gguf");
        assert!(
            !imported.tensor_store.is_empty(),
            "exported GGUF should contain tensors for {flag_val}"
        );
        // Safe defaults (pure = false): 2D aligned `w` is quantized; 0D scalar `s` stays F32.
        let w = imported.tensor_store.get("w").expect("w tensor");
        assert!(
            matches!(
                w.backing,
                TensorBacking::QuantizedBlocks { ggml_type, .. }
                    if ggml_type == expected_ggml
            ),
            "expected tensor `w` to use {expected_ggml:?} for --gguf-quant {flag_val}"
        );
        let s = imported.tensor_store.get("s").expect("s tensor");
        assert_eq!(
            s.ty.dtype,
            DType::F32,
            "expected 0D scalar `s` to remain F32 for --gguf-quant {flag_val}"
        );
        assert!(!matches!(s.backing, TensorBacking::QuantizedBlocks { .. }));
    }

    // 2. Float targets (f32, f16, bf16).
    let float_cases = [
        ("f32", DType::F32),
        ("f16", DType::F16),
        ("bf16", DType::BF16),
    ];
    for (flag_val, expected_dtype) in float_cases {
        let out_gguf = unique_tmp_path(&format!("gguf_quant_{flag_val}"), "gguf");
        let out_s = out_gguf.to_str().expect("out gguf path utf8");
        let res = run_cli(
            &["export", mlir_s, "-o", out_s, "--gguf-quant", flag_val],
            None,
        );
        assert!(
            res.status.success(),
            "export --gguf-quant {flag_val} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let bytes = fs::read(&out_gguf).expect("read exported gguf");
        let _ = fs::remove_file(&out_gguf);
        let imported = import_gguf_bytes(&bytes).expect("import exported float gguf");
        assert!(!imported.tensor_store.is_empty());
        for (name, entry) in imported.tensor_store.iter() {
            assert_eq!(
                entry.ty.dtype, expected_dtype,
                "expected tensor `{name}` dtype {expected_dtype:?} for --gguf-quant {flag_val}"
            );
        }
    }

    // 3. Reject --gguf-quant when resolved export format is not gguf.
    let out_onnx = unique_tmp_path("gguf_quant_mismatch", "onnx");
    let out_st = unique_tmp_path("gguf_quant_mismatch", "safetensors");
    let out_explicit_onnx = unique_tmp_path("gguf_quant_explicit_mismatch", "gguf");
    let mismatch_cases: Vec<(Vec<&str>, &PathBuf)> = vec![
        (
            vec![
                "export",
                mlir_s,
                "-o",
                out_onnx.to_str().expect("onnx path utf8"),
                "--gguf-quant",
                "q4_k",
            ],
            &out_onnx,
        ),
        (
            vec![
                "export",
                mlir_s,
                "-o",
                out_st.to_str().expect("safetensors path utf8"),
                "--gguf-quant",
                "q5_k",
            ],
            &out_st,
        ),
        (
            vec![
                "export",
                mlir_s,
                "--format",
                "onnx",
                "-o",
                out_explicit_onnx.to_str().expect("explicit path utf8"),
                "--gguf-quant",
                "q6_k",
            ],
            &out_explicit_onnx,
        ),
    ];
    for (args, out_path) in mismatch_cases {
        let res = run_cli(&args, None);
        assert!(
            !res.status.success(),
            "expected failure for non-gguf export with --gguf-quant: {args:?}"
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains("--gguf-type") && stderr.contains("gguf"),
            "expected clear --gguf-type error message, got:\n{stderr}"
        );
        assert!(
            !out_path.exists(),
            "output file {} should not be created on format mismatch",
            out_path.display()
        );
    }

    let _ = fs::remove_file(&mlir_path);
}

#[test]
fn test_cli_viz_html_expands_o2_preset_and_pins_baseline_controls() {
    let out_html = unique_tmp_path("llama_o2_viz", "html");
    let out_html_s = out_html.to_str().expect("out_html utf8");

    let out = run_cli(
        &[
            "viz",
            "examples/llama_block.mlir",
            "-f",
            "html",
            "-p",
            "O2",
            "-o",
            out_html_s,
        ],
        None,
    );
    assert!(
        out.status.success(),
        "viz -f html -p O2 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let html = fs::read_to_string(&out_html).expect("read generated O2 HTML");
    let marker = "const TIMELINE_DATA = ";
    let start = html.find(marker).expect("TIMELINE_DATA marker") + marker.len();
    let end = html[start..].find(";\n").expect("TIMELINE_DATA terminator") + start;
    let payload: serde_json::Value =
        serde_json::from_str(&html[start..end]).expect("valid TIMELINE_DATA JSON");
    let frames = payload["frames"].as_array().expect("frames array");

    assert_eq!(frames.len(), 13, "expected Initial IR + 12 O2 child passes");
    assert_eq!(frames[0]["pass_name"], "Initial IR");
    assert!(frames[0].get("preset").is_none());

    let names: Vec<&str> = frames[1..]
        .iter()
        .map(|f| f["pass_name"].as_str().expect("pass_name str"))
        .collect();
    assert!(
        !names.contains(&"O2"),
        "O2 must expand into child passes rather than emitting a single O2 frame"
    );
    assert!(names.contains(&"inline-calls"));
    assert!(names.contains(&"canonicalize"));
    assert!(names.contains(&"fuse-norm"));
    assert!(names.contains(&"fuse-attention"));
    assert!(names.contains(&"fuse-gemm"));
    assert!(
        frames[1..]
            .iter()
            .all(|f| f["preset"].as_str() == Some("O2")),
        "every expanded O2 child frame must carry preset: \"O2\""
    );

    let _ = fs::remove_file(&out_html);
}

#[test]
fn test_cli_crash_reproducer_weights_replay_and_post_pass_capture() {
    // 1. Weighted runs with --save-weights and --crash-reproducer:
    //    (a) In-memory weights within --max-inline-resource-bytes: preserved inline despite
    //        --save-weights, with no omitted-resource warning.
    //    (b) In-memory weights exceeding --max-inline-resource-bytes: warns with -w remediation.
    //    (c) External -w weights: warns with -w <path> remediation and includes -w in Replay.
    let weights_path = unique_tmp_path("repro_weights", "safetensors");
    let save_weights_path = unique_tmp_path("repro_save_weights", "safetensors");
    let mut store = castforge::ir::TensorStore::new();
    store.insert(castforge::ir::TensorEntry::from_f32(
        "w_bias",
        castforge::ir::TensorType::new(
            vec![castforge::ir::Dim::Static(4)],
            castforge::ir::DType::F32,
        ),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    store
        .save_safetensors_file(&weights_path)
        .expect("save safetensors weights");
    let weights_s = weights_path.to_str().expect("weights path utf8");
    let save_weights_s = save_weights_path.to_str().expect("save_weights path utf8");

    let inline_weight_mlir = concat!(
        "module @inline_weighted_repro {\n",
        "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );

    let inlined_repro = unique_tmp_path("repro_weighted_inline", "mlir");
    let inlined_repro_s = inlined_repro.to_str().expect("inlined_repro utf8");
    let inlined_out = run_cli(
        &[
            "opt",
            "-",
            "--save-weights",
            save_weights_s,
            "-p",
            "fold-weights(mode=externalize),compose-functions(first=missing_fn)",
            "--crash-reproducer",
            inlined_repro_s,
            "--local-reproducer",
        ],
        Some(inline_weight_mlir),
    );
    assert!(!inlined_out.status.success());
    let inlined_stderr = String::from_utf8_lossy(&inlined_out.stderr);
    assert!(
        !inlined_stderr.contains("[castforge:reproducer] warning: omitted"),
        "unexpected omitted-resource warning when within inline budget:\n{inlined_stderr}"
    );
    let inlined_text = fs::read_to_string(&inlined_repro).expect("read inlined_repro");
    assert!(
        inlined_text.contains("dialect_resources"),
        "expected inline dialect_resources despite --save-weights:\n{inlined_text}"
    );
    assert!(
        inlined_text.contains("inlined 1 resource(s)"),
        "expected inlined weights header:\n{inlined_text}"
    );
    let inlined_mod = castforge::ir::parse_mlir(&inlined_text).expect("parse inlined repro");
    assert!(
        !inlined_mod.tensor_store.is_empty(),
        "parsed reproducer must preserve externalized inline tensor payload"
    );
    let _ = fs::remove_file(&inlined_repro);

    let capped_repro = unique_tmp_path("repro_weighted_capped", "mlir");
    let capped_repro_s = capped_repro.to_str().expect("capped_repro utf8");
    let capped_out = run_cli(
        &[
            "opt",
            "-",
            "--save-weights",
            save_weights_s,
            "--max-inline-resource-bytes",
            "4",
            "-p",
            "fold-weights(mode=externalize),compose-functions(first=missing_fn)",
            "--crash-reproducer",
            capped_repro_s,
            "--local-reproducer",
        ],
        Some(inline_weight_mlir),
    );
    assert!(!capped_out.status.success());
    let capped_stderr = String::from_utf8_lossy(&capped_out.stderr);
    assert!(
        capped_stderr.contains("[castforge:reproducer] warning: omitted 1 referenced weight"),
        "expected omitted-resource warning when exceeding byte cap:\n{capped_stderr}"
    );
    assert!(
        capped_stderr.contains("-w "),
        "expected -w remediation in stderr warning:\n{capped_stderr}"
    );
    let capped_text = fs::read_to_string(&capped_repro).expect("read capped_repro");
    castforge::ir::parse_mlir(&capped_text).expect("parse capped repro");
    let _ = fs::remove_file(&capped_repro);

    let weighted_mlir = concat!(
        "module @weighted_repro {\n",
        "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.constant dense_resource<w_bias> : tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let omitted_repro = unique_tmp_path("repro_weighted_omitted", "mlir");
    let omitted_repro_s = omitted_repro.to_str().expect("omitted_repro utf8");
    let omitted_out = run_cli(
        &[
            "opt",
            "-",
            "-w",
            weights_s,
            "--save-weights",
            save_weights_s,
            "-p",
            "compose-functions(first=missing_fn)",
            "--crash-reproducer",
            omitted_repro_s,
        ],
        Some(weighted_mlir),
    );
    assert!(!omitted_out.status.success());
    let omitted_stderr = String::from_utf8_lossy(&omitted_out.stderr);
    assert!(
        omitted_stderr.contains("[castforge:reproducer] warning: omitted 1 referenced weight"),
        "expected omitted-resource warning on stderr:\n{omitted_stderr}"
    );
    assert!(
        omitted_stderr.contains(&format!("-w \"{weights_s}\"")),
        "expected -w remediation in stderr warning:\n{omitted_stderr}"
    );
    let omitted_text = fs::read_to_string(&omitted_repro).expect("read omitted_repro");
    assert!(
        omitted_text.contains(&format!("-w \"{weights_s}\"")),
        "expected -w in Replay header:\n{omitted_text}"
    );
    castforge::ir::parse_mlir(&omitted_text).expect("parse omitted repro");
    let _ = fs::remove_file(&omitted_repro);
    let _ = fs::remove_file(&weights_path);
    let _ = fs::remove_file(&save_weights_path);

    // 2. --verify-each=false and --config with max_iterations > 1 preserve replay settings.
    let bad_verify_mlir = concat!(
        "module @bad_verify_repro {\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %bad = stablehlo.add %x : tensor<4xf32>\n",
        "    func.return %bad : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let no_verify_repro = unique_tmp_path("repro_no_verify_each", "mlir");
    let no_verify_repro_s = no_verify_repro.to_str().expect("no_verify_repro utf8");
    let no_verify_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce,compose-functions(first=missing_fn)",
            "--verify-each=false",
            "--crash-reproducer",
            no_verify_repro_s,
        ],
        Some(bad_verify_mlir),
    );
    assert!(!no_verify_out.status.success());
    let no_verify_text = fs::read_to_string(&no_verify_repro).expect("read no_verify_repro");
    assert!(no_verify_text.contains("// Failing pass: compose-functions"));
    assert!(no_verify_text.contains("// Verify each pass: false"));
    assert!(no_verify_text.contains("--verify-each=false"));
    let replay_no_verify = run_cli(
        &[
            "opt",
            no_verify_repro_s,
            "-p",
            "dce,compose-functions(first=missing_fn)",
            "--verify-each=false",
        ],
        None,
    );
    assert!(!replay_no_verify.status.success());
    assert!(
        String::from_utf8_lossy(&replay_no_verify.stderr).contains("missing_fn"),
        "replaying with --verify-each=false must reproduce compose-functions failure"
    );
    let _ = fs::remove_file(&no_verify_repro);

    let cfg_path = unique_tmp_path("repro_cfg", "toml");
    let cfg_s = cfg_path.to_str().expect("cfg_path utf8");
    fs::write(
        &cfg_path,
        concat!(
            "[settings]\n",
            "verify_after_each_pass = true\n",
            "max_iterations = 2\n",
            "\n",
            "[[pipeline]]\n",
            "pass = \"compose-functions\"\n",
            "[pipeline.options]\n",
            "first = \"missing_cfg_fn\"\n",
        ),
    )
    .expect("write config toml");
    let cfg_repro = unique_tmp_path("repro_cfg_out", "mlir");
    let cfg_repro_s = cfg_repro.to_str().expect("cfg_repro utf8");
    let cfg_out = run_cli(
        &[
            "opt",
            "-",
            "--config",
            cfg_s,
            "--crash-reproducer",
            cfg_repro_s,
        ],
        Some(bad_verify_mlir),
    );
    assert!(!cfg_out.status.success());
    let cfg_repro_text = fs::read_to_string(&cfg_repro).expect("read cfg_repro");
    assert!(cfg_repro_text.contains("// Iteration: 0 (max_iterations=2)"));
    assert!(cfg_repro_text.contains(&format!("--config \"{cfg_s}\"")));
    let replay_cfg = run_cli(&["opt", cfg_repro_s, "--config", cfg_s], None);
    assert!(!replay_cfg.status.success());
    assert!(String::from_utf8_lossy(&replay_cfg.stderr).contains("missing_cfg_fn"));
    let _ = fs::remove_file(&cfg_repro);
    let _ = fs::remove_file(&cfg_path);

    // 3. Post-pass --verify-numerics and --verify-shapes failures write valid reproducers.
    let quant_mlir = concat!(
        "module @quant_repro {\n",
        "  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
        "    %w = stablehlo.constant dense<[[0.13, -0.77], [0.41, 0.92]]> : tensor<2x2xf32>\n",
        "    %y = stablehlo.dot_general %x, %w : ",
        "(tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    func.return %y : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let num_repro = unique_tmp_path("repro_numerics", "mlir");
    let num_repro_s = num_repro.to_str().expect("num_repro utf8");
    let num_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "quantize(bits=4)",
            "--verify-numerics",
            "--tolerance",
            "1e-6",
            "--inputs",
            "1,2,3,4",
            "--crash-reproducer",
            num_repro_s,
        ],
        Some(quant_mlir),
    );
    assert!(!num_out.status.success());
    let num_stderr = String::from_utf8_lossy(&num_out.stderr);
    assert!(
        num_stderr.contains(&format!(
            "[castforge:reproducer] Saved crash reproducer to {num_repro_s}"
        )),
        "expected reproducer saved message for --verify-numerics:\n{num_stderr}"
    );
    let num_text = fs::read_to_string(&num_repro).expect("read num_repro");
    assert!(num_text.contains("// Failing pass: verify-numerics"));
    assert!(num_text.contains("--verify-numerics"));
    assert!(num_text.contains("--atol "));
    assert!(num_text.contains("--inputs \"1,2,3,4\""));
    castforge::ir::parse_mlir(&num_text).expect("parse numeric reproducer");
    let _ = fs::remove_file(&num_repro);

    let bad_shape_mlir = concat!(
        "module @shape_repro {\n",
        "  func.func @forward(%a: tensor<2xf32>, %b: tensor<3xf32>) -> tensor<2xf32> {\n",
        "    %c = stablehlo.add %a, %b : (tensor<2xf32>, tensor<3xf32>) -> tensor<2xf32>\n",
        "    func.return %c : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let shape_repro = unique_tmp_path("repro_shapes", "mlir");
    let shape_repro_s = shape_repro.to_str().expect("shape_repro utf8");
    let shape_out = run_cli(
        &[
            "opt",
            "-",
            "-p",
            "dce",
            "--verify-each=false",
            "--verify-shapes",
            "--crash-reproducer",
            shape_repro_s,
        ],
        Some(bad_shape_mlir),
    );
    assert!(!shape_out.status.success());
    let shape_stderr = String::from_utf8_lossy(&shape_out.stderr);
    assert!(
        shape_stderr.contains(&format!(
            "[castforge:reproducer] Saved crash reproducer to {shape_repro_s}"
        )),
        "expected reproducer saved message for --verify-shapes:\n{shape_stderr}"
    );
    let shape_text = fs::read_to_string(&shape_repro).expect("read shape_repro");
    assert!(shape_text.contains("// Failing pass: verify-shapes"));
    assert!(shape_text.contains("--verify-each=false"));
    assert!(shape_text.contains("--verify-shapes"));
    castforge::ir::parse_mlir(&shape_text).expect("parse shape reproducer");
    let _ = fs::remove_file(&shape_repro);

    // 4. Pre-pipeline parse and config errors print a clear notice and write no reproducer.
    let parse_repro = unique_tmp_path("repro_parse_err", "mlir");
    let parse_repro_s = parse_repro.to_str().expect("parse_repro utf8");
    let parse_err_out = run_cli(
        &["opt", "-", "-p", "dce", "--crash-reproducer", parse_repro_s],
        Some("module @broken { func.func @f( "),
    );
    assert!(!parse_err_out.status.success());
    let parse_err_stderr = String::from_utf8_lossy(&parse_err_out.stderr);
    assert!(
        parse_err_stderr.contains("No crash reproducer written")
            && parse_err_stderr.contains("no pass or post-pass verification failure was captured"),
        "expected pre-pipeline reproducer notice on parse error:\n{parse_err_stderr}"
    );
    assert!(
        !parse_repro.exists(),
        "no reproducer file should be created on parse error"
    );

    let bad_cfg_repro = unique_tmp_path("repro_cfg_err", "mlir");
    let bad_cfg_repro_s = bad_cfg_repro.to_str().expect("bad_cfg_repro utf8");
    let bad_cfg_out = run_cli(
        &[
            "opt",
            "-",
            "--config",
            "/nonexistent/castforge_repro_missing.toml",
            "--crash-reproducer",
            bad_cfg_repro_s,
        ],
        Some(bad_verify_mlir),
    );
    assert!(!bad_cfg_out.status.success());
    let bad_cfg_stderr = String::from_utf8_lossy(&bad_cfg_out.stderr);
    assert!(
        bad_cfg_stderr.contains("No crash reproducer written")
            && bad_cfg_stderr.contains("no pass or post-pass verification failure was captured"),
        "expected pre-pipeline reproducer notice on config error:\n{bad_cfg_stderr}"
    );
    assert!(
        !bad_cfg_repro.exists(),
        "no reproducer file should be created on config error"
    );
}

#[test]
fn test_cli_doctor_text_json_output_and_strict_exit_codes() {
    let isolated_xdg = unique_tmp_path("doctor_xdg_cache", "dir");
    fs::create_dir_all(&isolated_xdg).expect("create isolated xdg dir");
    // 1. Human-readable output with CASTFORGE_CACHE_DIR unset succeeds and prints summary table.
    let text_out = Command::new(bin_path())
        .args(["doctor"])
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &isolated_xdg)
        .output()
        .expect("run castforge doctor");
    assert!(
        text_out.status.success(),
        "castforge doctor should exit 0 without --strict: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(
        stdout.contains("CastForge Host Environment Doctor"),
        "{stdout}"
    );
    assert!(stdout.contains("Host Triple:"), "{stdout}");
    assert!(stdout.contains("Features:"), "{stdout}");
    for check_name in [
        "rustc",
        "cc",
        "ar",
        "openmp",
        "vulkan",
        "serving",
        "cache-dir",
    ] {
        assert!(
            stdout.contains(check_name),
            "missing {check_name} in:\n{stdout}"
        );
    }
    assert!(stdout.contains("Summary:"), "{stdout}");

    // 2. JSON output via -o writes valid JSON with expected fields.
    let json_path = unique_tmp_path("doctor_report", "json");
    let json_path_s = json_path.to_str().expect("json path utf8");
    let json_out = Command::new(bin_path())
        .args(["doctor", "--json", "-o", json_path_s])
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &isolated_xdg)
        .output()
        .expect("run castforge doctor --json -o");
    assert!(
        json_out.status.success(),
        "castforge doctor --json -o failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_text = fs::read_to_string(&json_path).expect("read doctor JSON file");
    let _ = fs::remove_file(&json_path);
    let parsed: serde_json::Value =
        serde_json::from_str(&json_text).expect("parse doctor JSON output");
    assert!(
        parsed["host_triple"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );
    assert_eq!(parsed["features"]["cli"], true);
    assert!(parsed["features"]["serving"].is_boolean());
    assert!(parsed["features"]["gpu-wgpu"].is_boolean());
    assert!(parsed["summary"]["ok"].is_u64());
    assert!(parsed["summary"]["warn"].is_u64());
    assert!(parsed["summary"]["missing"].is_u64());
    let checks = parsed["checks"].as_array().expect("checks array");
    let serving_check = checks
        .iter()
        .find(|c| c["name"] == "serving")
        .expect("serving check");
    if cfg!(feature = "serving") {
        assert_eq!(serving_check["status"], "ok");
        assert!(serving_check["hint"].is_null());
    } else {
        assert_eq!(serving_check["status"], "warn");
        let hint = serving_check["hint"]
            .as_str()
            .expect("serving disabled hint");
        assert!(
            hint.contains("--features serving"),
            "expected `--features serving` hint, got: {hint}"
        );
    }
    let cache_check = checks
        .iter()
        .find(|c| c["name"] == "cache-dir")
        .expect("cache-dir check");
    assert_eq!(cache_check["status"], "ok");
    assert!(cache_check["hint"].is_null());

    // 3. Missing custom --cc/--ar binaries: exit 0 without --strict, non-zero with --strict.
    let missing_non_strict = Command::new(bin_path())
        .args([
            "doctor",
            "--json",
            "--cc",
            "/nonexistent/castforge-cc-missing",
            "--ar",
            "/nonexistent/castforge-ar-missing",
        ])
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &isolated_xdg)
        .output()
        .expect("run doctor with missing --cc/--ar");
    assert!(
        missing_non_strict.status.success(),
        "doctor without --strict must exit 0 even with missing tools"
    );
    let missing_json: serde_json::Value =
        serde_json::from_slice(&missing_non_strict.stdout).expect("parse non-strict JSON");
    let missing_checks = missing_json["checks"].as_array().expect("checks array");
    for tool in ["cc", "ar"] {
        let entry = missing_checks
            .iter()
            .find(|c| c["name"] == tool)
            .expect("tool check present");
        assert_eq!(entry["status"], "missing", "expected missing for {tool}");
        assert!(entry["hint"].as_str().is_some(), "expected hint for {tool}");
    }

    let missing_strict = Command::new(bin_path())
        .args([
            "doctor",
            "--json",
            "--strict",
            "--cc",
            "/nonexistent/castforge-cc-missing",
        ])
        .env_remove("CASTFORGE_CACHE_DIR")
        .output()
        .expect("run doctor --strict with missing --cc");
    assert!(
        !missing_strict.status.success(),
        "doctor --strict must exit non-zero when a probe reports missing"
    );
    let strict_json: serde_json::Value =
        serde_json::from_slice(&missing_strict.stdout).expect("strict still emits JSON");
    assert!(strict_json["summary"]["missing"].as_u64().unwrap_or(0) >= 1);
}

#[test]
fn test_cli_doctor_cache_dir_is_strictly_readonly() {
    let base = unique_tmp_path("doctor_cache_base", "dir");
    fs::create_dir_all(&base).expect("create temp base dir");
    let missing_cache = base.join("never_created_cache");

    // 1. Non-existent CASTFORGE_CACHE_DIR must not be created on disk.
    let out = Command::new(bin_path())
        .args(["doctor", "--json"])
        .env("CASTFORGE_CACHE_DIR", &missing_cache)
        .output()
        .expect("run doctor with nonexistent CASTFORGE_CACHE_DIR");
    assert!(out.status.success());
    assert!(
        !missing_cache.exists(),
        "castforge doctor must never create CASTFORGE_CACHE_DIR"
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse doctor JSON");
    let cache_entry = parsed["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|c| c["name"] == "cache-dir")
        .expect("cache-dir check");
    assert_eq!(cache_entry["status"], "ok");
    assert!(cache_entry["hint"].is_null());

    // 2. Read-only CASTFORGE_CACHE_DIR reports missing and fails --strict.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let ro_dir = base.join("readonly_cache");
        fs::create_dir_all(&ro_dir).expect("create readonly cache dir");
        fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555)).expect("chmod 0555");

        let ro_strict = Command::new(bin_path())
            .args(["doctor", "--json", "--strict"])
            .env("CASTFORGE_CACHE_DIR", &ro_dir)
            .output()
            .expect("run doctor --strict on readonly CASTFORGE_CACHE_DIR");
        let _ = fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o755));

        assert!(
            !ro_strict.status.success(),
            "doctor --strict must fail on read-only CASTFORGE_CACHE_DIR"
        );
        let ro_parsed: serde_json::Value =
            serde_json::from_slice(&ro_strict.stdout).expect("parse readonly doctor JSON");
        let ro_entry = ro_parsed["checks"]
            .as_array()
            .expect("checks array")
            .iter()
            .find(|c| c["name"] == "cache-dir")
            .expect("cache-dir check");
        assert_eq!(ro_entry["status"], "missing");
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_cli_generate_shell_completion_all_shells_and_alias() {
    let shells = [
        ("bash", "_castforge()"),
        ("zsh", "#compdef castforge"),
        ("fish", "__fish_castforge"),
        ("elvish", "edit:completion:arg-completer[castforge]"),
        ("powershell", "Register-ArgumentCompleter"),
    ];

    for (shell, expected_marker) in shells {
        let primary = run_cli(&["generate-shell-completion", shell], None);
        assert!(
            primary.status.success(),
            "generate-shell-completion {shell} failed: {}",
            String::from_utf8_lossy(&primary.stderr)
        );
        let script = String::from_utf8_lossy(&primary.stdout);
        assert!(
            script.contains(expected_marker),
            "expected `{expected_marker}` in {shell} completion output"
        );
        assert!(
            script.contains("opt")
                && script.contains("codegen")
                && script.contains("list-passes")
                && script.contains("serve"),
            "expected built-in subcommands in {shell} completion output"
        );

        let alias = run_cli(&["completions", shell], None);
        assert!(
            alias.status.success(),
            "completions {shell} alias failed: {}",
            String::from_utf8_lossy(&alias.stderr)
        );
        assert_eq!(
            primary.stdout, alias.stdout,
            "completions alias must match generate-shell-completion for {shell}"
        );
    }

    let invalid = run_cli(&["generate-shell-completion", "invalid-shell"], None);
    assert!(
        !invalid.status.success(),
        "invalid shell must exit non-zero"
    );
    let invalid_stderr = String::from_utf8_lossy(&invalid.stderr);
    assert!(
        invalid_stderr.contains("bash")
            && invalid_stderr.contains("zsh")
            && invalid_stderr.contains("fish"),
        "expected valid shells in error output, got:\n{invalid_stderr}"
    );

    let missing = run_cli(&["generate-shell-completion"], None);
    assert!(
        !missing.status.success(),
        "missing shell argument must exit non-zero"
    );
}

#[test]
fn test_cli_generate_shell_completion_broken_pipe_clean_exit() {
    let mut child = Command::new(bin_path())
        .args(["generate-shell-completion", "bash"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge generate-shell-completion bash");
    // Drop stdout immediately to trigger BrokenPipe when the child writes the script.
    drop(child.stdout.take());
    let output = child.wait_with_output().expect("wait for castforge");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "broken pipe must exit cleanly, status={}, stderr:\n{stderr}",
        output.status
    );
    assert!(
        !stderr.contains("panicked"),
        "broken pipe must not panic, stderr:\n{stderr}"
    );
}

#[test]
fn test_cli_serve_registered_in_help_and_reports_rebuild_hint_when_disabled() {
    let help = run_cli(&["--help"], None);
    assert!(help.status.success(), "castforge --help failed");
    let help_stdout = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_stdout.contains("serve"),
        "castforge --help must list `serve` subcommand:\n{help_stdout}"
    );

    let serve_help = run_cli(&["serve", "--help"], None);
    assert!(
        serve_help.status.success(),
        "castforge serve --help failed: {}",
        String::from_utf8_lossy(&serve_help.stderr)
    );
    let serve_help_stdout = String::from_utf8_lossy(&serve_help.stdout);
    for flag in [
        "--model",
        "--metadata",
        "--host",
        "--port",
        "--workers",
        "--max-body-bytes",
        "--api-key",
        "--api-key-file",
    ] {
        assert!(
            serve_help_stdout.contains(flag),
            "castforge serve --help missing `{flag}`:\n{serve_help_stdout}"
        );
    }

    #[cfg(not(feature = "serving"))]
    {
        let out = run_cli(&["serve", "--model", "model.so"], None);
        assert!(
            !out.status.success(),
            "castforge serve must exit non-zero without `serving` feature"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--features serving"),
            "expected `--features serving` rebuild hint in stderr:\n{stderr}"
        );
        assert!(
            !stderr.contains("Unknown subcommand or pass"),
            "serve must not fall through to DirectPass:\n{stderr}"
        );
    }
}

#[test]
fn test_cli_diff_numeric_mode_and_multi_format_loading() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let mlir_a = r#"
module @diff_a {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
    %y = stablehlo.add %x, %c : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let mlir_b_close = r#"
module @diff_b {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.constant dense<[1.0, 2.5, 3.0, 4.0]> : tensor<4xf32>
    %y = stablehlo.add %x, %c : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let mlir_redundant = r#"
module @diff_pass {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<4xf32>
    %y = stablehlo.add %x, %z : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;

    let path_a = unique_tmp_path("diff_num_a", "mlir");
    let path_b = unique_tmp_path("diff_num_b", "mlir");
    let path_pass = unique_tmp_path("diff_num_pass", "mlir");
    fs::write(&path_a, mlir_a).expect("write mlir_a");
    fs::write(&path_b, mlir_b_close).expect("write mlir_b");
    fs::write(&path_pass, mlir_redundant).expect("write mlir_pass");
    let a_s = path_a.to_str().expect("a path utf8");
    let b_s = path_b.to_str().expect("b path utf8");
    let pass_s = path_pass.to_str().expect("pass path utf8");

    // 1. Default text diff without --numeric preserves unified MLIR diff output.
    let text_diff = run_cli(&["diff", a_s, b_s], None);
    assert!(
        text_diff.status.success(),
        "default diff failed: {}",
        String::from_utf8_lossy(&text_diff.stderr)
    );
    let text_diff_out = String::from_utf8_lossy(&text_diff.stdout);
    assert!(
        text_diff_out.contains("2.0") && text_diff_out.contains("2.5"),
        "expected textual diff lines, got:\n{text_diff_out}"
    );
    assert!(
        !text_diff_out.contains("Numeric diff:"),
        "default diff should not emit numeric summary:\n{text_diff_out}"
    );

    // 2. --numeric pass case with explicit --inputs, --func, and JSON output.
    let pass_json = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--func",
            "forward",
            "--inputs",
            "0.0,0.0,0.0,0.0",
            "--atol",
            "0.6",
            "--rtol",
            "0.0",
            "--min-cosine",
            "0.99",
            "--max-rmse",
            "0.3",
            "--json",
        ],
        None,
    );
    assert!(
        pass_json.status.success(),
        "numeric diff --json should pass: {}",
        String::from_utf8_lossy(&pass_json.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&pass_json.stdout).expect("parse numeric diff json");
    assert_eq!(parsed["passed"], serde_json::json!(true));
    assert_eq!(parsed["tolerance_passed"], serde_json::json!(true));
    assert_eq!(parsed["rmse_passed"], serde_json::json!(true));
    assert_eq!(parsed["cosine_passed"], serde_json::json!(true));
    assert_eq!(parsed["num_outputs_checked"], serde_json::json!(4));
    let rmse = parsed["rmse"].as_f64().expect("rmse f64");
    assert!((rmse - 0.25).abs() < 1e-6, "expected rmse=0.25, got {rmse}");
    let cos = parsed["cosine_similarity"]
        .as_f64()
        .expect("cosine_similarity f64");
    assert!(cos > 0.99 && cos <= 1.0, "unexpected cosine: {cos}");

    // 3. --numeric fail cases: tight atol, tight max_rmse, and tight min_cosine.
    let fail_tol = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--inputs",
            "0.0,0.0,0.0,0.0",
            "--atol",
            "0.1",
        ],
        None,
    );
    assert!(!fail_tol.status.success(), "tight atol must fail");
    let fail_tol_out = String::from_utf8_lossy(&fail_tol.stdout);
    assert!(
        fail_tol_out.contains("Numeric diff: FAILED"),
        "expected FAILED text summary:\n{fail_tol_out}"
    );

    let fail_rmse = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--inputs",
            "0.0,0.0,0.0,0.0",
            "--atol",
            "1.0",
            "--max-rmse",
            "0.1",
            "--json",
        ],
        None,
    );
    assert!(!fail_rmse.status.success(), "tight max-rmse must fail");
    let fail_rmse_json: serde_json::Value =
        serde_json::from_slice(&fail_rmse.stdout).expect("parse fail rmse json");
    assert_eq!(fail_rmse_json["passed"], serde_json::json!(false));
    assert_eq!(fail_rmse_json["tolerance_passed"], serde_json::json!(true));
    assert_eq!(fail_rmse_json["rmse_passed"], serde_json::json!(false));
    assert!(
        String::from_utf8_lossy(&fail_rmse.stderr).contains("RMSE"),
        "expected RMSE failure on stderr"
    );

    let fail_cos = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--inputs",
            "0.0,0.0,0.0,0.0",
            "--atol",
            "1.0",
            "--min-cosine",
            "0.999999",
        ],
        None,
    );
    assert!(!fail_cos.status.success(), "tight min-cosine must fail");
    assert!(
        String::from_utf8_lossy(&fail_cos.stderr).contains("cosine_similarity"),
        "expected cosine_similarity failure on stderr"
    );

    // 4. --numeric with -p/--passes compares before vs. after pass pipeline.
    let pass_diff = run_cli(
        &[
            "diff",
            pass_s,
            "-p",
            "canonicalize",
            "--numeric",
            "--min-cosine",
            "1.0",
            "--max-rmse",
            "0.0",
            "--json",
        ],
        None,
    );
    assert!(
        pass_diff.status.success(),
        "diff -p canonicalize --numeric failed: {}",
        String::from_utf8_lossy(&pass_diff.stderr)
    );
    let pass_diff_json: serde_json::Value =
        serde_json::from_slice(&pass_diff.stdout).expect("parse pass diff json");
    assert_eq!(pass_diff_json["passed"], serde_json::json!(true));
    assert_eq!(pass_diff_json["rmse"], serde_json::json!(0.0));
    assert_eq!(pass_diff_json["cosine_similarity"], serde_json::json!(1.0));

    // 5. --weights and --weights-second load distinct external tensors for each module.
    let mlir_ext = r#"
module @diff_ext {
  func.func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {
    %w = stablehlo.constant dense_resource<bias> : tensor<2xf32>
    %y = stablehlo.add %x, %w : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
    let ext_path = unique_tmp_path("diff_ext", "mlir");
    fs::write(&ext_path, mlir_ext).expect("write ext mlir");
    let ext_s = ext_path.to_str().expect("ext path utf8");

    let mut store_a = TensorStore::new();
    store_a.insert(TensorEntry::from_f32(
        "bias",
        TensorType::new(vec![Dim::Static(2)], DType::F32),
        vec![1.0, 2.0],
    ));
    let w_a = unique_tmp_path("diff_w_a", "safetensors");
    store_a.save_safetensors_file(&w_a).expect("save weights a");

    let mut store_b = TensorStore::new();
    store_b.insert(TensorEntry::from_f32(
        "bias",
        TensorType::new(vec![Dim::Static(2)], DType::F32),
        vec![1.0, 3.0],
    ));
    let w_b = unique_tmp_path("diff_w_b", "safetensors");
    store_b.save_safetensors_file(&w_b).expect("save weights b");

    let w_diff = run_cli(
        &[
            "diff",
            ext_s,
            ext_s,
            "-w",
            w_a.to_str().expect("w_a utf8"),
            "--weights-second",
            w_b.to_str().expect("w_b utf8"),
            "--numeric",
            "--inputs",
            "0.0,0.0",
            "--atol",
            "0.1",
            "--json",
        ],
        None,
    );
    assert!(
        !w_diff.status.success(),
        "distinct --weights-second must trigger mismatch"
    );
    let w_json: serde_json::Value =
        serde_json::from_slice(&w_diff.stdout).expect("parse weights diff json");
    assert_eq!(w_json["passed"], serde_json::json!(false));
    let w_max_abs = w_json["max_abs_diff"].as_f64().expect("max_abs_diff f64");
    assert!(
        (w_max_abs - 1.0).abs() < 1e-6,
        "expected max_abs_diff=1.0, got {w_max_abs}"
    );

    // 6. Multi-format loading: export MLIR to .onnx and diff .mlir against .onnx.
    let onnx_path = unique_tmp_path("diff_multi", "onnx");
    let onnx_s = onnx_path.to_str().expect("onnx path utf8");
    let exp = run_cli(&["export", a_s, "-o", onnx_s], None);
    assert!(
        exp.status.success(),
        "export to onnx failed: {}",
        String::from_utf8_lossy(&exp.stderr)
    );

    let multi_num = run_cli(
        &[
            "diff",
            a_s,
            onnx_s,
            "--numeric",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--min-cosine",
            "0.9999",
            "--max-rmse",
            "1e-5",
            "--json",
        ],
        None,
    );
    assert!(
        multi_num.status.success(),
        "multi-format numeric diff (.mlir vs .onnx) failed: {}",
        String::from_utf8_lossy(&multi_num.stderr)
    );
    let multi_json: serde_json::Value =
        serde_json::from_slice(&multi_num.stdout).expect("parse multi-format json");
    assert_eq!(multi_json["passed"], serde_json::json!(true));
    assert_eq!(multi_json["rmse"], serde_json::json!(0.0));
    assert_eq!(multi_json["cosine_similarity"], serde_json::json!(1.0));

    let multi_text = run_cli(&["diff", a_s, onnx_s], None);
    assert!(
        multi_text.status.success(),
        "multi-format text diff (.mlir vs .onnx) failed: {}",
        String::from_utf8_lossy(&multi_text.stderr)
    );

    let _ = fs::remove_file(&path_a);
    let _ = fs::remove_file(&path_b);
    let _ = fs::remove_file(&path_pass);
    let _ = fs::remove_file(&ext_path);
    let _ = fs::remove_file(&w_a);
    let _ = fs::remove_file(&w_b);
    let _ = fs::remove_file(&onnx_path);
}

#[test]
fn test_cli_diff_numeric_all_tensors_and_stop_on_first_mismatch() {
    let mlir_a = r#"
module @all_tensors_a {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c1 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %h1 = stablehlo.add %x, %c1 : tensor<4xf32>
    %c2 = stablehlo.constant dense<2.0> : tensor<4xf32>
    %h2 = stablehlo.multiply %h1, %c2 : tensor<4xf32>
    %y = stablehlo.add %h2, %c1 : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let mlir_b = r#"
module @all_tensors_b {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c1 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %h1 = stablehlo.add %x, %c1 : tensor<4xf32>
    %c2 = stablehlo.constant dense<2.5> : tensor<4xf32>
    %h2 = stablehlo.multiply %h1, %c2 : tensor<4xf32>
    %y = stablehlo.add %h2, %c1 : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    // Same graph with renamed SSA values to exercise topological op fallback alignment.
    let mlir_b_renamed = r#"
module @all_tensors_renamed {
  func.func @forward(%in0: tensor<4xf32>) -> tensor<4xf32> {
    %v0 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %v1 = stablehlo.add %in0, %v0 : tensor<4xf32>
    %v2 = stablehlo.constant dense<2.5> : tensor<4xf32>
    %v3 = stablehlo.multiply %v1, %v2 : tensor<4xf32>
    %v4 = stablehlo.add %v3, %v0 : tensor<4xf32>
    func.return %v4 : tensor<4xf32>
  }
}
"#;
    // Graph with redundant ops eliminated by canonicalize to test unmatched_tensors reporting.
    let mlir_redundant = r#"
module @all_tensors_pass {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<4xf32>
    %h1 = stablehlo.add %x, %zero : tensor<4xf32>
    %one = stablehlo.constant dense<1.0> : tensor<4xf32>
    %y = stablehlo.add %h1, %one : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    // Graph where an intermediate op produces NaN (divide by zero) in candidate.
    let mlir_finite = r#"
module @all_tensors_fin {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %d = stablehlo.constant dense<1.0> : tensor<4xf32>
    %q = stablehlo.divide %x, %d : tensor<4xf32>
    func.return %q : tensor<4xf32>
  }
}
"#;
    let mlir_nan = r#"
module @all_tensors_nan {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %d = stablehlo.constant dense<[1.0, 0.0, 1.0, 1.0]> : tensor<4xf32>
    %q = stablehlo.divide %x, %d : tensor<4xf32>
    func.return %q : tensor<4xf32>
  }
}
"#;

    let path_a = unique_tmp_path("diff_all_a", "mlir");
    let path_b = unique_tmp_path("diff_all_b", "mlir");
    let path_ren = unique_tmp_path("diff_all_ren", "mlir");
    let path_red = unique_tmp_path("diff_all_red", "mlir");
    let path_fin = unique_tmp_path("diff_all_fin", "mlir");
    let path_nan = unique_tmp_path("diff_all_nan", "mlir");
    fs::write(&path_a, mlir_a).expect("write a");
    fs::write(&path_b, mlir_b).expect("write b");
    fs::write(&path_ren, mlir_b_renamed).expect("write renamed");
    fs::write(&path_red, mlir_redundant).expect("write redundant");
    fs::write(&path_fin, mlir_finite).expect("write fin");
    fs::write(&path_nan, mlir_nan).expect("write nan");
    let a_s = path_a.to_str().expect("a utf8");
    let b_s = path_b.to_str().expect("b utf8");
    let ren_s = path_ren.to_str().expect("ren utf8");
    let red_s = path_red.to_str().expect("red utf8");
    let fin_s = path_fin.to_str().expect("fin utf8");
    let nan_s = path_nan.to_str().expect("nan utf8");

    // 1. CLI flag requirement validation.
    let missing_numeric = run_cli(&["diff", a_s, b_s, "--all-tensors"], None);
    assert!(
        !missing_numeric.status.success(),
        "--all-tensors without --numeric must fail"
    );
    let missing_all = run_cli(
        &["diff", a_s, b_s, "--numeric", "--stop-on-first-mismatch"],
        None,
    );
    assert!(
        !missing_all.status.success(),
        "--stop-on-first-mismatch without --all-tensors must fail"
    );

    // 2. Default --numeric --json output without --all-tensors stays unchanged.
    let default_json_out = run_cli(
        &[
            "diff",
            a_s,
            a_s,
            "--numeric",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--json",
        ],
        None,
    );
    assert!(default_json_out.status.success());
    let default_json: serde_json::Value =
        serde_json::from_slice(&default_json_out.stdout).expect("parse default json");
    assert_eq!(default_json["passed"], serde_json::json!(true));
    assert!(
        default_json.get("tensors").is_none()
            && default_json.get("first_mismatch").is_none()
            && default_json.get("unmatched_tensors").is_none(),
        "default --numeric JSON schema must remain unchanged: {default_json}"
    );

    // 3. --numeric --all-tensors (text + JSON) reports all 5 tensors in topological order.
    let all_text = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--all-tensors",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--atol",
            "1e-4",
        ],
        None,
    );
    assert!(
        !all_text.status.success(),
        "diverging intermediate tensor must exit non-zero"
    );
    let all_stdout = String::from_utf8_lossy(&all_text.stdout);
    assert!(
        all_stdout.contains("Intermediate tensors (5 checked, 0 unmatched):"),
        "expected intermediate tensor summary:\n{all_stdout}"
    );
    assert!(
        all_stdout.contains("[PASS] %h1") && all_stdout.contains("First mismatch:"),
        "expected per-tensor status and first mismatch:\n{all_stdout}"
    );
    assert!(
        all_stdout.contains("%c2") && all_stdout.contains("stablehlo.constant"),
        "expected first mismatch SSA name and op:\n{all_stdout}"
    );

    let all_json_out = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--all-tensors",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--atol",
            "1e-4",
            "--json",
        ],
        None,
    );
    assert!(!all_json_out.status.success());
    let all_json: serde_json::Value =
        serde_json::from_slice(&all_json_out.stdout).expect("parse all-tensors json");
    assert_eq!(all_json["passed"], serde_json::json!(false));
    assert_eq!(all_json["stopped_early"], serde_json::json!(false));
    let tensors = all_json["tensors"].as_array().expect("tensors array");
    assert_eq!(tensors.len(), 5);
    assert_eq!(tensors[0]["ssa_name"], serde_json::json!("%c1"));
    assert_eq!(tensors[1]["ssa_name"], serde_json::json!("%h1"));
    assert_eq!(tensors[2]["ssa_name"], serde_json::json!("%c2"));
    assert_eq!(tensors[2]["passed"], serde_json::json!(false));
    assert_eq!(
        all_json["first_mismatch"]["ssa_name"],
        serde_json::json!("%c2")
    );
    assert_eq!(
        all_json["first_mismatch"]["op_name"],
        serde_json::json!("stablehlo.constant")
    );

    // 4. --stop-on-first-mismatch halts at %c2 (3 tensors checked instead of 5).
    let stop_json_out = run_cli(
        &[
            "diff",
            a_s,
            b_s,
            "--numeric",
            "--all-tensors",
            "--stop-on-first-mismatch",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--atol",
            "1e-4",
            "--json",
        ],
        None,
    );
    assert!(!stop_json_out.status.success());
    let stop_json: serde_json::Value =
        serde_json::from_slice(&stop_json_out.stdout).expect("parse stop json");
    assert_eq!(stop_json["stopped_early"], serde_json::json!(true));
    assert_eq!(stop_json["tensors_checked"], serde_json::json!(3));
    assert_eq!(
        stop_json["first_mismatch"]["ssa_name"],
        serde_json::json!("%c2")
    );
    assert!(
        String::from_utf8_lossy(&stop_json_out.stderr).contains("%c2"),
        "stderr must identify failing tensor %c2"
    );

    // 5. Cross-format / renamed SSA fallback alignment matches by topological op.
    let ren_json_out = run_cli(
        &[
            "diff",
            a_s,
            ren_s,
            "--numeric",
            "--all-tensors",
            "--stop-on-first-mismatch",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--atol",
            "1e-4",
            "--json",
        ],
        None,
    );
    assert!(!ren_json_out.status.success());
    let ren_json: serde_json::Value =
        serde_json::from_slice(&ren_json_out.stdout).expect("parse renamed json");
    let ren_tensors = ren_json["tensors"].as_array().expect("ren tensors");
    assert_eq!(ren_tensors.len(), 3);
    assert_eq!(
        ren_tensors[0]["match_kind"],
        serde_json::json!("topological_op")
    );
    assert_eq!(ren_tensors[2]["ssa_name"], serde_json::json!("%c2"));
    assert_eq!(
        ren_tensors[2]["candidate_ssa_name"],
        serde_json::json!("%v2")
    );

    // 6. Pass pipeline (-p canonicalize) reports unmatched eliminated ops while passing.
    let pass_all_out = run_cli(
        &[
            "diff",
            red_s,
            "-p",
            "canonicalize",
            "--numeric",
            "--all-tensors",
            "--inputs",
            "1.0,2.0,3.0,4.0",
            "--json",
        ],
        None,
    );
    assert!(
        pass_all_out.status.success(),
        "canonicalize --all-tensors should pass: {}",
        String::from_utf8_lossy(&pass_all_out.stderr)
    );
    let pass_json: serde_json::Value =
        serde_json::from_slice(&pass_all_out.stdout).expect("parse pass all json");
    assert_eq!(pass_json["passed"], serde_json::json!(true));
    assert!(
        !pass_json["unmatched_tensors"]
            .as_array()
            .expect("unmatched array")
            .is_empty(),
        "eliminated redundant ops must appear in unmatched_tensors"
    );

    // 7. Non-finite intermediate value fails immediately with op name and element index.
    let nan_out = run_cli(
        &[
            "diff",
            fin_s,
            nan_s,
            "--numeric",
            "--all-tensors",
            "--inputs",
            "1.0,0.0,3.0,4.0",
            "--atol",
            "1e6",
            "--json",
        ],
        None,
    );
    assert!(!nan_out.status.success(), "NaN intermediate must fail");
    let nan_json: serde_json::Value =
        serde_json::from_slice(&nan_out.stdout).expect("parse nan json");
    assert_eq!(nan_json["passed"], serde_json::json!(false));
    assert_eq!(
        nan_json["first_mismatch"]["op_name"],
        serde_json::json!("stablehlo.divide")
    );
    assert_eq!(
        nan_json["first_mismatch"]["worst_mismatch"]["element_index"],
        serde_json::json!(1)
    );
    assert_eq!(
        nan_json["first_mismatch"]["worst_mismatch"]["non_finite_kind"],
        serde_json::json!("Nan")
    );
    let nan_stderr = String::from_utf8_lossy(&nan_out.stderr);
    assert!(
        nan_stderr.contains("stablehlo.divide") && nan_stderr.contains("element[1]"),
        "expected op and element index on stderr:\n{nan_stderr}"
    );

    let _ = fs::remove_file(&path_a);
    let _ = fs::remove_file(&path_b);
    let _ = fs::remove_file(&path_ren);
    let _ = fs::remove_file(&path_red);
    let _ = fs::remove_file(&path_fin);
    let _ = fs::remove_file(&path_nan);
}

#[test]
fn test_cli_diff_numeric_all_tensors_type_checked_omitted_and_bounded() {
    let mlir_2x4 = r#"
module @shape_2x4 {
  func.func @forward(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<2x4xf32>
    %y = stablehlo.add %x, %c : tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let mlir_4x2 = r#"
module @shape_4x2 {
  func.func @forward(%x: tensor<4x2xf32>) -> tensor<4x2xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<4x2xf32>
    %y = stablehlo.add %x, %c : tensor<4x2xf32>
    func.return %y : tensor<4x2xf32>
  }
}
"#;
    let mlir_f32 = r#"
module @dtype_f32 {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<4xf32>
    %y = stablehlo.add %x, %c : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let mlir_bf16 = r#"
module @dtype_bf16 {
  func.func @forward(%x: tensor<4xbf16>) -> tensor<4xbf16> {
    %c = stablehlo.constant dense<1.0> : tensor<4xbf16>
    %y = stablehlo.add %x, %c : tensor<4xbf16>
    func.return %y : tensor<4xbf16>
  }
}
"#;
    let mlir_i32 = r#"
module @dtype_i32 {
  func.func @forward(%x: tensor<4xi32>) -> tensor<4xi32> {
    %c = stablehlo.constant dense<1> : tensor<4xi32>
    %y = stablehlo.add %x, %c : tensor<4xi32>
    func.return %y : tensor<4xi32>
  }
}
"#;
    // Disjoint SSA names and op names so zero tensors align while unmatched tensors exist.
    let mlir_disjoint_a = r#"
module @disjoint_a {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a0 = stablehlo.negate %x : tensor<4xf32>
    func.return %a0 : tensor<4xf32>
  }
}
"#;
    let mlir_disjoint_b = r#"
module @disjoint_b {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %b0 = stablehlo.abs %x : tensor<4xf32>
    func.return %b0 : tensor<4xf32>
  }
}
"#;
    // Nested while, case, and func.call for omitted subgraph coverage reporting.
    let mlir_nested = r#"
module @nested_cli {
  func.func @helper(%v: tensor<1xf32>) -> tensor<1xf32> {
    %one = stablehlo.constant dense<1.0> : tensor<1xf32>
    %out = stablehlo.add %v, %one : tensor<1xf32>
    func.return %out : tensor<1xf32>
  }
  func.func @main(%x: tensor<1xf32>) -> tensor<1xf32> {
    %c0 = stablehlo.constant dense<0.0> : tensor<1xf32>
    %lim = stablehlo.constant dense<2.0> : tensor<1xf32>
    %step = stablehlo.constant dense<1.0> : tensor<1xf32>
    %loop = "stablehlo.while"(%c0) ({
    ^bb0(%i: tensor<1xf32>):
      %cmp = stablehlo.compare LT, %i, %lim : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
      "stablehlo.return"(%cmp) : (tensor<1xi1>) -> ()
    }, {
    ^bb0(%i: tensor<1xf32>):
      %next = stablehlo.add %i, %step : tensor<1xf32>
      "stablehlo.return"(%next) : (tensor<1xf32>) -> ()
    }) : (tensor<1xf32>) -> tensor<1xf32>
    %idx = stablehlo.constant dense<0> : tensor<i32>
    %br = "stablehlo.case"(%idx) ({
      %b0 = stablehlo.add %loop, %x : tensor<1xf32>
      "stablehlo.return"(%b0) : (tensor<1xf32>) -> ()
    }, {
      %b1 = stablehlo.subtract %loop, %x : tensor<1xf32>
      "stablehlo.return"(%b1) : (tensor<1xf32>) -> ()
    }) : (tensor<i32>) -> tensor<1xf32>
    %res = func.call @helper(%br) : (tensor<1xf32>) -> tensor<1xf32>
    func.return %res : tensor<1xf32>
  }
}
"#;
    // Larger graph with 8 matched ops (first 2 pass, next 6 fail) + 6 unmatched ops.
    let mlir_large_a = r#"
module @large_a {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %p0 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %p1 = stablehlo.add %x, %p0 : tensor<4xf32>
    %f0 = stablehlo.constant dense<2.0> : tensor<4xf32>
    %f1 = stablehlo.add %p1, %f0 : tensor<4xf32>
    %f2 = stablehlo.add %f1, %f0 : tensor<4xf32>
    %f3 = stablehlo.add %f2, %f0 : tensor<4xf32>
    %f4 = stablehlo.add %f3, %f0 : tensor<4xf32>
    %f5 = stablehlo.add %f4, %f0 : tensor<4xf32>
    %u0 = stablehlo.negate %f5 : tensor<4xf32>
    %u1 = stablehlo.negate %u0 : tensor<4xf32>
    %u2 = stablehlo.negate %u1 : tensor<4xf32>
    %u3 = stablehlo.negate %u2 : tensor<4xf32>
    %u4 = stablehlo.negate %u3 : tensor<4xf32>
    %u5 = stablehlo.negate %u4 : tensor<4xf32>
    func.return %u5 : tensor<4xf32>
  }
}
"#;
    let mlir_large_b = r#"
module @large_b {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %p0 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %p1 = stablehlo.add %x, %p0 : tensor<4xf32>
    %f0 = stablehlo.constant dense<2.5> : tensor<4xf32>
    %f1 = stablehlo.add %p1, %f0 : tensor<4xf32>
    %f2 = stablehlo.add %f1, %f0 : tensor<4xf32>
    %f3 = stablehlo.add %f2, %f0 : tensor<4xf32>
    %f4 = stablehlo.add %f3, %f0 : tensor<4xf32>
    %f5 = stablehlo.add %f4, %f0 : tensor<4xf32>
    func.return %f5 : tensor<4xf32>
  }
}
"#;

    let p_2x4 = unique_tmp_path("diff_shape_2x4", "mlir");
    let p_4x2 = unique_tmp_path("diff_shape_4x2", "mlir");
    let p_f32 = unique_tmp_path("diff_dtype_f32", "mlir");
    let p_bf16 = unique_tmp_path("diff_dtype_bf16", "mlir");
    let p_i32 = unique_tmp_path("diff_dtype_i32", "mlir");
    let p_dis_a = unique_tmp_path("diff_disjoint_a", "mlir");
    let p_dis_b = unique_tmp_path("diff_disjoint_b", "mlir");
    let p_nested = unique_tmp_path("diff_nested", "mlir");
    let p_large_a = unique_tmp_path("diff_large_a", "mlir");
    let p_large_b = unique_tmp_path("diff_large_b", "mlir");
    for (p, s) in [
        (&p_2x4, mlir_2x4),
        (&p_4x2, mlir_4x2),
        (&p_f32, mlir_f32),
        (&p_bf16, mlir_bf16),
        (&p_i32, mlir_i32),
        (&p_dis_a, mlir_disjoint_a),
        (&p_dis_b, mlir_disjoint_b),
        (&p_nested, mlir_nested),
        (&p_large_a, mlir_large_a),
        (&p_large_b, mlir_large_b),
    ] {
        fs::write(p, s).expect("write mlir fixture");
    }
    let s_2x4 = p_2x4.to_str().expect("utf8");
    let s_4x2 = p_4x2.to_str().expect("utf8");
    let s_f32 = p_f32.to_str().expect("utf8");
    let s_bf16 = p_bf16.to_str().expect("utf8");
    let s_i32 = p_i32.to_str().expect("utf8");
    let s_dis_a = p_dis_a.to_str().expect("utf8");
    let s_dis_b = p_dis_b.to_str().expect("utf8");
    let s_nested = p_nested.to_str().expect("utf8");
    let s_large_a = p_large_a.to_str().expect("utf8");
    let s_large_b = p_large_b.to_str().expect("utf8");

    // 1. Flag gating for --mismatches-only and --max-tensors.
    assert!(
        !run_cli(
            &["diff", s_f32, s_f32, "--numeric", "--mismatches-only"],
            None
        )
        .status
        .success(),
        "--mismatches-only without --all-tensors must fail"
    );
    assert!(
        !run_cli(
            &["diff", s_f32, s_f32, "--numeric", "--max-tensors", "5"],
            None
        )
        .status
        .success(),
        "--max-tensors without --all-tensors must fail"
    );

    // 2. Shape mismatch (tensor<2x4xf32> vs tensor<4x2xf32>) with identical flat values fails.
    let shape_out = run_cli(
        &[
            "diff",
            s_2x4,
            s_4x2,
            "--numeric",
            "--all-tensors",
            "--inputs",
            "1,2,3,4,5,6,7,8",
            "--json",
        ],
        None,
    );
    assert!(
        !shape_out.status.success(),
        "shape mismatch 2x4 vs 4x2 must exit non-zero"
    );
    let shape_json: serde_json::Value =
        serde_json::from_slice(&shape_out.stdout).expect("parse shape json");
    assert_eq!(shape_json["passed"], serde_json::json!(false));
    assert_eq!(shape_json["tensors"][0]["shape"], serde_json::json!([2, 4]));
    assert_eq!(
        shape_json["tensors"][0]["candidate_shape"],
        serde_json::json!([4, 2])
    );
    let shape_reason = shape_json["first_mismatch"]["type_mismatch"]
        .as_str()
        .expect("type_mismatch string");
    assert!(
        shape_reason.contains("shape mismatch")
            && shape_reason.contains("tensor<2x4xf32>")
            && shape_reason.contains("tensor<4x2xf32>"),
        "unexpected shape mismatch diagnostic: {shape_reason}"
    );

    // 3. Dtype mismatches (f32 vs bf16 and f32 vs i32) fail and report dtype mismatch.
    for (cand_path, expected_dtype) in [(s_bf16, "tensor<4xbf16>"), (s_i32, "tensor<4xi32>")] {
        let dtype_out = run_cli(
            &[
                "diff",
                s_f32,
                cand_path,
                "--numeric",
                "--all-tensors",
                "--inputs",
                "1,2,3,4",
            ],
            None,
        );
        assert!(
            !dtype_out.status.success(),
            "dtype mismatch f32 vs {expected_dtype} must exit non-zero"
        );
        let stdout = String::from_utf8_lossy(&dtype_out.stdout);
        assert!(
            stdout.contains("dtype mismatch")
                && stdout.contains("tensor<4xf32>")
                && stdout.contains(expected_dtype),
            "expected dtype mismatch diagnostic for {expected_dtype}:\n{stdout}"
        );
    }

    // 4. Zero aligned tensors with non-empty unmatched tensors fails non-zero.
    let zero_out = run_cli(
        &[
            "diff",
            s_dis_a,
            s_dis_b,
            "--numeric",
            "--all-tensors",
            "--inputs",
            "0,0,0,0",
            "--json",
        ],
        None,
    );
    assert!(
        !zero_out.status.success(),
        "zero aligned tensors with unmatched tensors must exit non-zero"
    );
    let zero_json: serde_json::Value =
        serde_json::from_slice(&zero_out.stdout).expect("parse zero json");
    assert_eq!(zero_json["passed"], serde_json::json!(false));
    assert_eq!(zero_json["tensors_checked"], serde_json::json!(0));
    assert!(
        zero_json["alignment_failure"]
            .as_str()
            .is_some_and(|s| s.contains("Zero intermediate tensors aligned")),
        "expected alignment_failure in JSON: {zero_json}"
    );

    // 5. Nested while, case, and func.call report non-zero omitted subgraph counts in text & JSON.
    let nested_text = run_cli(
        &[
            "diff",
            s_nested,
            s_nested,
            "--numeric",
            "--all-tensors",
            "--func",
            "main",
            "--inputs",
            "3.0",
        ],
        None,
    );
    assert!(
        nested_text.status.success(),
        "identical nested module should pass: {}",
        String::from_utf8_lossy(&nested_text.stderr)
    );
    let nested_stdout = String::from_utf8_lossy(&nested_text.stdout);
    assert!(
        nested_stdout.contains("Coverage notice: skipped nested subgraphs")
            && nested_stdout.contains("while=5, case=1, call=1"),
        "expected coverage notice in text output:\n{nested_stdout}"
    );

    let nested_json_out = run_cli(
        &[
            "diff",
            s_nested,
            s_nested,
            "--numeric",
            "--all-tensors",
            "--func",
            "main",
            "--inputs",
            "3.0",
            "--json",
        ],
        None,
    );
    assert!(nested_json_out.status.success());
    let nested_json: serde_json::Value =
        serde_json::from_slice(&nested_json_out.stdout).expect("parse nested json");
    assert_eq!(
        nested_json["omitted_subgraphs"]["baseline"]["while_regions"],
        serde_json::json!(5)
    );
    assert_eq!(
        nested_json["omitted_subgraphs"]["baseline"]["case_branches"],
        serde_json::json!(1)
    );
    assert_eq!(
        nested_json["omitted_subgraphs"]["baseline"]["func_calls"],
        serde_json::json!(1)
    );
    assert_eq!(
        nested_json["omitted_subgraphs"]["total"],
        serde_json::json!(14)
    );

    // 6. --mismatches-only hides passing rows, prints hidden summary, and First mismatch comes
    // before the tensor listing.
    let mm_out = run_cli(
        &[
            "diff",
            s_large_a,
            s_large_b,
            "--numeric",
            "--all-tensors",
            "--mismatches-only",
            "--inputs",
            "1,2,3,4",
        ],
        None,
    );
    assert!(!mm_out.status.success());
    let mm_stdout = String::from_utf8_lossy(&mm_out.stdout);
    let first_pos = mm_stdout
        .find("First mismatch:")
        .expect("First mismatch line");
    let list_pos = mm_stdout
        .find("Intermediate tensors (")
        .expect("Intermediate tensors header");
    assert!(
        first_pos < list_pos,
        "First mismatch must be printed before tensor listing:\n{mm_stdout}"
    );
    assert!(
        !mm_stdout.contains("[PASS]"),
        "--mismatches-only must not print passing rows:\n{mm_stdout}"
    );
    assert!(
        mm_stdout.contains("2 passing tensor(s) hidden (--mismatches-only)"),
        "expected hidden passing count summary:\n{mm_stdout}"
    );

    // 7. --max-tensors 5 caps matched and unmatched rows and reports omitted counts.
    let max_out = run_cli(
        &[
            "diff",
            s_large_a,
            s_large_b,
            "--numeric",
            "--all-tensors",
            "--max-tensors",
            "5",
            "--inputs",
            "1,2,3,4",
        ],
        None,
    );
    assert!(!max_out.status.success());
    let max_stdout = String::from_utf8_lossy(&max_out.stdout);
    assert!(
        max_stdout.contains("3 more matched tensor(s) omitted (--max-tensors 5)"),
        "expected matched omission summary:\n{max_stdout}"
    );
    assert!(
        max_stdout.contains("1 more unmatched tensor(s) omitted (--max-tensors 5)"),
        "expected unmatched omission summary:\n{max_stdout}"
    );

    for p in [
        &p_2x4, &p_4x2, &p_f32, &p_bf16, &p_i32, &p_dis_a, &p_dis_b, &p_nested, &p_large_a,
        &p_large_b,
    ] {
        let _ = fs::remove_file(p);
    }
}

#[test]
fn test_cli_export_gguf_type_fallbacks_pure_and_chain_parity() {
    use castforge::ir::{DType, GgmlType, TensorBacking, import_gguf_bytes};

    let mlir = r#"
module @gguf_type_e2e {
  func.func @forward(%x: tensor<2x256xf32>) -> tensor<2x256xf32> {
    %w = stablehlo.constant dense<1.25> : tensor<2x256xf32>
    %norm = stablehlo.constant dense<1.0> : tensor<256xf32>
    %unaligned = stablehlo.constant dense<0.75> : tensor<2x100xf32>
    %y = stablehlo.add %x, %w : tensor<2x256xf32>
    return %y : tensor<2x256xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("gguf_type_input", "mlir");
    fs::write(&mlir_path, mlir).expect("write input mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");

    // 1. All 9 supported types via --gguf-type (including mixed case) round-trip cleanly.
    let quant_cases = [
        ("q4_0", GgmlType::Q4_0),
        ("Q8_0", GgmlType::Q8_0),
        ("q4_k", GgmlType::Q4_K),
        ("Q5_K", GgmlType::Q5_K),
        ("q6_k", GgmlType::Q6_K),
        ("q8_k", GgmlType::Q8_K),
    ];
    for (flag_val, expected_ggml) in quant_cases {
        let out_gguf = unique_tmp_path(&format!("gguf_type_{flag_val}"), "gguf");
        let out_s = out_gguf.to_str().expect("out gguf path utf8");
        let res = run_cli(
            &["export", mlir_s, "-o", out_s, "--gguf-type", flag_val],
            None,
        );
        assert!(
            res.status.success(),
            "export --gguf-type {flag_val} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let bytes = fs::read(&out_gguf).expect("read exported gguf");
        let _ = fs::remove_file(&out_gguf);
        let imported = import_gguf_bytes(&bytes).expect("import exported gguf");

        // 2D aligned weight `w` is quantized to expected_ggml.
        let w = imported.tensor_store.get("w").expect("w tensor");
        assert!(
            matches!(
                w.backing,
                TensorBacking::QuantizedBlocks { ggml_type, .. } if ggml_type == expected_ggml
            ),
            "expected `w` to use {expected_ggml:?} for --gguf-type {flag_val}"
        );
        // 1D norm tensor stays F32 by default.
        let norm = imported.tensor_store.get("norm").expect("norm tensor");
        assert_eq!(norm.ty.dtype, DType::F32);
        assert!(!matches!(
            norm.backing,
            TensorBacking::QuantizedBlocks { .. }
        ));
        // 2D unaligned tensor (inner dim 100) falls back to F16 by default.
        let unaligned = imported
            .tensor_store
            .get("unaligned")
            .expect("unaligned tensor");
        assert_eq!(unaligned.ty.dtype, DType::F16);
        assert!(!matches!(
            unaligned.backing,
            TensorBacking::QuantizedBlocks { .. }
        ));
    }

    for (flag_val, expected_dtype) in [
        ("f32", DType::F32),
        ("F16", DType::F16),
        ("bf16", DType::BF16),
    ] {
        let out_gguf = unique_tmp_path(&format!("gguf_type_float_{flag_val}"), "gguf");
        let out_s = out_gguf.to_str().expect("out gguf path utf8");
        let res = run_cli(
            &["export", mlir_s, "-o", out_s, "--gguf-type", flag_val],
            None,
        );
        assert!(
            res.status.success(),
            "export --gguf-type {flag_val} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let bytes = fs::read(&out_gguf).expect("read exported gguf");
        let _ = fs::remove_file(&out_gguf);
        let imported = import_gguf_bytes(&bytes).expect("import float gguf");
        for (name, entry) in imported.tensor_store.iter() {
            assert_eq!(
                entry.ty.dtype, expected_dtype,
                "expected `{name}` dtype {expected_dtype:?} for --gguf-type {flag_val}"
            );
        }
    }

    // 2. --gguf-quant is a hidden compatibility alias producing byte-identical output to
    //    --gguf-type on models with 1D, unaligned, and aligned tensors.
    let out_alias_quant = unique_tmp_path("gguf_alias_quant", "gguf");
    let out_alias_type = unique_tmp_path("gguf_alias_type", "gguf");
    let res_alias_quant = run_cli(
        &[
            "export",
            mlir_s,
            "-o",
            out_alias_quant.to_str().expect("alias quant path utf8"),
            "--gguf-quant",
            "q4_k",
        ],
        None,
    );
    assert!(
        res_alias_quant.status.success(),
        "export --gguf-quant q4_k failed: {}",
        String::from_utf8_lossy(&res_alias_quant.stderr)
    );
    let res_alias_type = run_cli(
        &[
            "export",
            mlir_s,
            "-o",
            out_alias_type.to_str().expect("alias type path utf8"),
            "--gguf-type",
            "q4_k",
        ],
        None,
    );
    assert!(res_alias_type.status.success());
    let alias_quant_bytes = fs::read(&out_alias_quant).expect("read alias quant gguf");
    let alias_type_bytes = fs::read(&out_alias_type).expect("read alias type gguf");
    let _ = fs::remove_file(&out_alias_quant);
    let _ = fs::remove_file(&out_alias_type);
    assert_eq!(alias_quant_bytes, alias_type_bytes);

    // 3. --gguf-pure rejects unaligned tensors with an actionable error naming tensor and block
    //    size, and quantizes aligned tensors (including 1D aligned) uniformly.
    let out_pure_fail = unique_tmp_path("gguf_type_pure_fail", "gguf");
    let res_pure_fail = run_cli(
        &[
            "export",
            mlir_s,
            "-o",
            out_pure_fail.to_str().expect("pure fail path utf8"),
            "--gguf-type",
            "q4_k",
            "--gguf-pure",
        ],
        None,
    );
    assert!(
        !res_pure_fail.status.success(),
        "expected --gguf-type q4_k --gguf-pure to fail on unaligned tensor"
    );
    let stderr_pure = String::from_utf8_lossy(&res_pure_fail.stderr);
    assert!(
        stderr_pure.contains("unaligned") && stderr_pure.contains("256"),
        "expected unaligned tensor name and block size 256 in stderr, got:\n{stderr_pure}"
    );
    assert!(!out_pure_fail.exists());

    let aligned_mlir = r#"
module @gguf_pure_aligned {
  func.func @forward(%x: tensor<2x256xf32>) -> tensor<2x256xf32> {
    %w = stablehlo.constant dense<1.25> : tensor<2x256xf32>
    %norm = stablehlo.constant dense<1.0> : tensor<256xf32>
    %y = stablehlo.add %x, %w : tensor<2x256xf32>
    return %y : tensor<2x256xf32>
  }
}
"#;
    let aligned_mlir_path = unique_tmp_path("gguf_pure_aligned_input", "mlir");
    fs::write(&aligned_mlir_path, aligned_mlir).expect("write aligned mlir");
    let aligned_mlir_s = aligned_mlir_path.to_str().expect("aligned mlir path utf8");
    let out_pure = unique_tmp_path("gguf_type_pure", "gguf");
    let res_pure = run_cli(
        &[
            "export",
            aligned_mlir_s,
            "-o",
            out_pure.to_str().expect("pure path utf8"),
            "--gguf-type",
            "q4_k",
            "--gguf-pure",
        ],
        None,
    );
    assert!(
        res_pure.status.success(),
        "export --gguf-type q4_k --gguf-pure on aligned model failed: {}",
        String::from_utf8_lossy(&res_pure.stderr)
    );
    let pure_bytes = fs::read(&out_pure).expect("read pure gguf");
    let _ = fs::remove_file(&out_pure);
    let _ = fs::remove_file(&aligned_mlir_path);
    let pure_imported = import_gguf_bytes(&pure_bytes).expect("import pure gguf");
    for (name, entry) in pure_imported.tensor_store.iter() {
        assert!(
            matches!(
                entry.backing,
                TensorBacking::QuantizedBlocks {
                    ggml_type: GgmlType::Q4_K,
                    ..
                }
            ),
            "expected `{name}` to be Q4_K with --gguf-pure"
        );
    }

    // 4. Re-quantizing an imported Q8_0 GGUF model to Q4_K re-encodes eligible weights and
    //    re-exporting Q4_K with `--gguf-type q4_k` or no target flag copies Q4_K verbatim.
    let q8_gguf = unique_tmp_path("gguf_requant_src_q8", "gguf");
    let q8_gguf_s = q8_gguf.to_str().expect("q8 gguf path utf8");
    let res_mk_q8 = run_cli(
        &["export", mlir_s, "-o", q8_gguf_s, "--gguf-type", "q8_0"],
        None,
    );
    assert!(res_mk_q8.status.success());

    let q4k_from_q8 = unique_tmp_path("gguf_requant_dst_q4k", "gguf");
    let q4k_from_q8_s = q4k_from_q8.to_str().expect("q4k dst path utf8");
    let res_requant = run_cli(
        &[
            "export",
            q8_gguf_s,
            "-o",
            q4k_from_q8_s,
            "--gguf-type",
            "q4_k",
        ],
        None,
    );
    assert!(
        res_requant.status.success(),
        "re-quantizing Q8_0 GGUF to Q4_K failed: {}",
        String::from_utf8_lossy(&res_requant.stderr)
    );
    let q4k_bytes = fs::read(&q4k_from_q8).expect("read requantized q4k gguf");
    let q4k_imported = import_gguf_bytes(&q4k_bytes).expect("import requantized q4k gguf");
    let w_q4k_raw = match &q4k_imported.tensor_store.get("w").expect("w").backing {
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q4_K,
            storage: castforge::ir::GgmlBlockStorage::InMemory(raw),
        } => raw.clone(),
        other => panic!("expected re-quantized Q4_K for `w`, got {other:?}"),
    };

    let q4k_same = unique_tmp_path("gguf_requant_same_q4k", "gguf");
    let q4k_passthrough = unique_tmp_path("gguf_requant_pt_q4k", "gguf");
    let res_same = run_cli(
        &[
            "export",
            q4k_from_q8_s,
            "-o",
            q4k_same.to_str().expect("q4k same path utf8"),
            "--gguf-type",
            "q4_k",
        ],
        None,
    );
    assert!(res_same.status.success());
    let res_pt = run_cli(
        &[
            "export",
            q4k_from_q8_s,
            "-o",
            q4k_passthrough.to_str().expect("q4k pt path utf8"),
        ],
        None,
    );
    assert!(res_pt.status.success());
    for (label, path) in [("same target", &q4k_same), ("no target", &q4k_passthrough)] {
        let b = fs::read(path).expect("read re-exported q4k gguf");
        let imp = import_gguf_bytes(&b).expect("import re-exported q4k gguf");
        match &imp.tensor_store.get("w").expect("w").backing {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: castforge::ir::GgmlBlockStorage::InMemory(raw),
            } => assert_eq!(raw, &w_q4k_raw, "{label} must copy Q4_K blocks verbatim"),
            other => panic!("expected verbatim Q4_K for {label}, got {other:?}"),
        }
    }
    let _ = fs::remove_file(&q8_gguf);
    let _ = fs::remove_file(&q4k_from_q8);
    let _ = fs::remove_file(&q4k_same);
    let _ = fs::remove_file(&q4k_passthrough);

    // 5. Chain parity: `castforge chain -s "export-gguf(type=q4_k)"` matches `export --gguf-type`.
    let out_cli_q4k = unique_tmp_path("gguf_parity_cli", "gguf");
    let out_chain_q4k = unique_tmp_path("gguf_parity_chain", "gguf");
    let res_cli = run_cli(
        &[
            "export",
            mlir_s,
            "-o",
            out_cli_q4k.to_str().expect("cli path utf8"),
            "--gguf-type",
            "q4_k",
        ],
        None,
    );
    assert!(res_cli.status.success());
    let res_chain = run_cli(
        &[
            "chain",
            mlir_s,
            "-s",
            "export-gguf(type=q4_k)",
            "-o",
            out_chain_q4k.to_str().expect("chain path utf8"),
        ],
        None,
    );
    assert!(
        res_chain.status.success(),
        "chain export-gguf(type=q4_k) failed: {}",
        String::from_utf8_lossy(&res_chain.stderr)
    );
    let cli_bytes = fs::read(&out_cli_q4k).expect("read cli gguf");
    let chain_bytes = fs::read(&out_chain_q4k).expect("read chain gguf");
    let _ = fs::remove_file(&out_cli_q4k);
    let _ = fs::remove_file(&out_chain_q4k);
    assert_eq!(cli_bytes, chain_bytes);

    // 4. Reject invalid --gguf-type and non-gguf format with GGUF flags.
    let out_bad_type = unique_tmp_path("gguf_bad_type", "gguf");
    let res_bad_type = run_cli(
        &[
            "export",
            mlir_s,
            "-o",
            out_bad_type.to_str().expect("bad path utf8"),
            "--gguf-type",
            "not_a_type",
        ],
        None,
    );
    assert!(!res_bad_type.status.success());
    let stderr_bad = String::from_utf8_lossy(&res_bad_type.stderr);
    assert!(stderr_bad.contains("q4_k") && stderr_bad.contains("q8_0"));

    let out_non_gguf = unique_tmp_path("gguf_type_non_gguf", "onnx");
    let res_non_gguf = run_cli(
        &[
            "export",
            mlir_s,
            "-o",
            out_non_gguf.to_str().expect("onnx path utf8"),
            "--gguf-type",
            "q4_k",
        ],
        None,
    );
    assert!(!res_non_gguf.status.success());
    assert!(!out_non_gguf.exists());

    let _ = fs::remove_file(&mlir_path);
}

#[test]
fn test_cli_export_gguf_mixed_presets_overrides_and_chain_parity() {
    use castforge::ir::{
        DType, Dim, GgmlType, GgufMetadataValue, TensorBacking, TensorEntry, TensorStore,
        TensorType, import_gguf_bytes,
    };

    let mut store = TensorStore::new();
    let w_vals: Vec<f32> = (0..(2 * 256)).map(|i| (i as f32 - 256.0) * 0.01).collect();
    let norm_vals: Vec<f32> = (0..256).map(|i| 1.0 + i as f32 * 0.001).collect();
    let ty_2d = TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32);
    let ty_1d = TensorType::new(vec![Dim::Static(256)], DType::F32);

    store.insert(TensorEntry::from_f32(
        "output.weight",
        ty_2d.clone(),
        w_vals.clone(),
    ));
    store.insert(TensorEntry::from_f32(
        "blk.0.attn_norm.weight",
        ty_1d,
        norm_vals,
    ));
    for layer in 0..4 {
        for suffix in ["attn_q.weight", "attn_v.weight", "ffn_down.weight"] {
            store.insert(TensorEntry::from_f32(
                format!("blk.{layer}.{suffix}"),
                ty_2d.clone(),
                w_vals.clone(),
            ));
        }
    }

    let st_path = unique_tmp_path("gguf_mixed_preset_in", "safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("write safetensors");
    let st_s = st_path.to_str().expect("st path utf8");

    // 1. All four mixed presets succeed (case-insensitive) and write standard general.file_type.
    for (flag, expected_ftype, base_ty, promote_half) in [
        ("Q4_K_M", 15u32, GgmlType::Q4_K, true),
        ("q4_k_s", 14u32, GgmlType::Q4_K, false),
        ("Q5_K_M", 17u32, GgmlType::Q5_K, true),
        ("q5_k_s", 16u32, GgmlType::Q5_K, false),
    ] {
        let out_gguf = unique_tmp_path(&format!("gguf_mixed_{flag}"), "gguf");
        let out_s = out_gguf.to_str().expect("out path utf8");
        let res = run_cli(
            &[
                "export",
                st_s,
                "-f",
                "gguf",
                "--gguf-type",
                flag,
                "-o",
                out_s,
            ],
            None,
        );
        assert!(
            res.status.success(),
            "export --gguf-type {flag} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let bytes = fs::read(&out_gguf).expect("read mixed gguf");
        let _ = fs::remove_file(&out_gguf);
        let imported = import_gguf_bytes(&bytes).expect("import mixed gguf");
        assert_eq!(
            imported.gguf_metadata.get("general.file_type"),
            Some(&GgufMetadataValue::UInt32(expected_ftype))
        );
        assert!(matches!(
            imported
                .tensor_store
                .get("output.weight")
                .expect("output")
                .backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q6_K,
                ..
            }
        ));
        for layer in 0..4 {
            let expected_sens = if promote_half && layer >= 2 {
                GgmlType::Q6_K
            } else {
                base_ty
            };
            for suffix in ["attn_v.weight", "ffn_down.weight"] {
                let name = format!("blk.{layer}.{suffix}");
                assert!(matches!(
                    imported.tensor_store.get(&name).expect(&name).backing,
                    TensorBacking::QuantizedBlocks { ggml_type, .. } if ggml_type == expected_sens
                ));
            }
            let q_name = format!("blk.{layer}.attn_q.weight");
            assert!(matches!(
                imported.tensor_store.get(&q_name).expect(&q_name).backing,
                TensorBacking::QuantizedBlocks { ggml_type, .. } if ggml_type == base_ty
            ));
        }
    }

    // 2. Explicit --gguf-leave-output-tensor and --gguf-output-tensor-type override Q5_K_M output.
    let out_leave = unique_tmp_path("gguf_mixed_leave_out", "gguf");
    let res_leave = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_leave.to_str().expect("leave path utf8"),
            "--gguf-type",
            "Q5_K_M",
            "--gguf-leave-output-tensor",
        ],
        None,
    );
    assert!(res_leave.status.success());
    let imp_leave = import_gguf_bytes(&fs::read(&out_leave).expect("read")).expect("import");
    let _ = fs::remove_file(&out_leave);
    assert_eq!(
        imp_leave
            .tensor_store
            .get("output.weight")
            .expect("out")
            .ty
            .dtype,
        DType::F32
    );

    let out_f16_head = unique_tmp_path("gguf_mixed_f16_out", "gguf");
    let res_f16_head = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_f16_head.to_str().expect("f16 path utf8"),
            "--gguf-type",
            "Q5_K_M",
            "--gguf-output-tensor-type",
            "f16",
        ],
        None,
    );
    assert!(res_f16_head.status.success());
    let imp_f16 = import_gguf_bytes(&fs::read(&out_f16_head).expect("read")).expect("import");
    let _ = fs::remove_file(&out_f16_head);
    assert_eq!(
        imp_f16
            .tensor_store
            .get("output.weight")
            .expect("out")
            .ty
            .dtype,
        DType::F16
    );

    // 3. Chain parity: `castforge chain -s "export-gguf(type=Q4_K_M)"` matches `export`.
    let out_cli = unique_tmp_path("gguf_mixed_parity_cli", "gguf");
    let out_chain = unique_tmp_path("gguf_mixed_parity_chain", "gguf");
    assert!(
        run_cli(
            &[
                "export",
                st_s,
                "-o",
                out_cli.to_str().expect("cli utf8"),
                "--gguf-type",
                "Q4_K_M",
            ],
            None,
        )
        .status
        .success()
    );
    let res_chain = run_cli(
        &[
            "chain",
            st_s,
            "-s",
            "import-safetensors,export-gguf(type=Q4_K_M)",
            "-o",
            out_chain.to_str().expect("chain utf8"),
        ],
        None,
    );
    assert!(
        res_chain.status.success(),
        "chain export-gguf(type=Q4_K_M) failed: {}",
        String::from_utf8_lossy(&res_chain.stderr)
    );
    assert_eq!(
        fs::read(&out_cli).expect("read cli"),
        fs::read(&out_chain).expect("read chain")
    );
    let _ = fs::remove_file(&out_cli);
    let _ = fs::remove_file(&out_chain);

    // 4. Reject --gguf-pure with mixed preset and reject mixed preset for output-tensor-type.
    let out_bad = unique_tmp_path("gguf_mixed_bad", "gguf");
    let out_bad_s = out_bad.to_str().expect("bad path utf8");
    let res_pure = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_bad_s,
            "--gguf-type",
            "Q4_K_M",
            "--gguf-pure",
        ],
        None,
    );
    assert!(!res_pure.status.success());
    assert!(String::from_utf8_lossy(&res_pure.stderr).contains("pure"));

    let res_bad_out = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_bad_s,
            "--gguf-output-tensor-type",
            "Q4_K_M",
        ],
        None,
    );
    assert!(!res_bad_out.status.success());

    let res_invalid = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_bad_s,
            "--gguf-type",
            "invalid_preset",
        ],
        None,
    );
    assert!(!res_invalid.status.success());
    let stderr_inv = String::from_utf8_lossy(&res_invalid.stderr);
    for expected in ["q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q4_k", "q8_0"] {
        assert!(
            stderr_inv.contains(expected),
            "expected `{expected}` in invalid --gguf-type error, got:\n{stderr_inv}"
        );
    }

    let _ = fs::remove_file(&st_path);
}

#[test]
fn test_cli_verify_diagnostics_single_file_and_split_input_file() {
    // 1. Single-file parse --verify-diagnostics with expected-error@+1
    let single_src = concat!(
        "module @single_bad {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    // expected-error@+1 {{Undefined SSA value `%missing`}}\n",
        "    %y = stablehlo.add %x, %missing : tensor<4xf32>\n",
        "    return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let single_parse = run_cli(&["parse", "--verify-diagnostics"], Some(single_src));
    assert!(
        single_parse.status.success(),
        "single-file parse --verify-diagnostics failed:\n{}",
        String::from_utf8_lossy(&single_parse.stderr)
    );
    assert!(single_parse.stdout.is_empty());

    let single_opt = run_cli(&["opt", "--verify-diagnostics=all", "-q"], Some(single_src));
    assert!(
        single_opt.status.success(),
        "single-file opt --verify-diagnostics failed:\n{}",
        String::from_utf8_lossy(&single_opt.stderr)
    );

    // 2. Multi-chunk --split-input-file with parse error, verifier error, --verify-shapes error,
    //    and a clean passing chunk.
    let split_src = concat!(
        "module @chunk_parse_err {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    // expected-error@+1 {{Unexpected token `bogus`}}\n",
        "    %y = stablehlo.add %x, %x, bogus : tensor<4xf32>\n",
        "    return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @chunk_broadcast_err {\n",
        "  func.func @g(%x: tensor<4xf32>, %y: tensor<8xf32>) -> tensor<4xf32> {\n",
        "    // expected-error@+1 {{implicit broadcast}}\n",
        "    %z = stablehlo.add %x, %y : tensor<4xf32>\n",
        "    return %z : tensor<4xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @chunk_shape_err {\n",
        "  func.func @h(%x: tensor<2x4xf32>) -> tensor<3x3xf32> {\n",
        "    // expected-error@+1 {{reshape}}\n",
        "    %r = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<3x3xf32>\n",
        "    return %r : tensor<3x3xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @chunk_ok {\n",
        "  func.func @ok(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %y = stablehlo.add %x, %x : tensor<4xf32>\n",
        "    return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let split_path = unique_tmp_path("verify_diag_split", "mlir");
    fs::write(&split_path, split_src).expect("write split verify-diagnostics file");
    let split_s = split_path.to_str().expect("split path utf8");

    let parse_split = run_cli(
        &[
            "parse",
            split_s,
            "--split-input-file",
            "--verify-shapes",
            "--verify-diagnostics",
        ],
        None,
    );
    assert!(
        parse_split.status.success(),
        "split parse --verify-diagnostics failed:\n{}",
        String::from_utf8_lossy(&parse_split.stderr)
    );

    let opt_split = run_cli(
        &[
            "opt",
            split_s,
            "-p",
            "canonicalize",
            "-q",
            "--split-input-file",
            "--verify-shapes",
            "--verify-diagnostics",
        ],
        None,
    );
    assert!(
        opt_split.status.success(),
        "split opt --verify-diagnostics failed:\n{}",
        String::from_utf8_lossy(&opt_split.stderr)
    );

    // 3. opt --verify-diagnostics catches post-pass verify_strict errors with exact line numbers.
    let strict_err_src = concat!(
        "module @strict_err {\n",
        "  func.func @g(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    // expected-error@+1 {{undefined function `@missing_callee`}}\n",
        "    %z = func.call @missing_callee(%x) : (tensor<4xf32>) -> tensor<4xf32>\n",
        "    return %z : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let opt_strict = run_cli(
        &["opt", "-p", "canonicalize", "-q", "--verify-diagnostics"],
        Some(strict_err_src),
    );
    assert!(
        opt_strict.status.success(),
        "opt --verify-diagnostics strict verifier check failed:\n{}",
        String::from_utf8_lossy(&opt_strict.stderr)
    );

    let _ = fs::remove_file(&split_path);
}

#[test]
fn test_cli_verify_diagnostics_only_expected_and_mismatch_reporting() {
    // Two shape errors in one chunk, but only one expected-error comment.
    let two_errs_src = concat!(
        "module @two_shape_errs {\n",
        "  func.func @f(%x: tensor<2x4xf32>) -> tensor<3x3xf32> {\n",
        "    // expected-error@+1 {{reshape}}\n",
        "    %a = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<3x3xf32>\n",
        "    %b = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<5x5xf32>\n",
        "    return %a : tensor<3x3xf32>\n",
        "  }\n",
        "}\n",
    );

    // Default (`all`) mode must fail because line 5 is unexpected.
    let all_out = run_cli(
        &["parse", "--verify-shapes", "--verify-diagnostics"],
        Some(two_errs_src),
    );
    assert!(
        !all_out.status.success(),
        "all mode must reject extra error"
    );
    let all_stderr = String::from_utf8_lossy(&all_out.stderr);
    assert!(
        all_stderr.contains("<stdin>:5: unexpected error:"),
        "expected unexpected error on line 5, got:\n{all_stderr}"
    );

    // `only-expected` mode must succeed since the expected error on line 4 was produced.
    let only_exp_out = run_cli(
        &[
            "parse",
            "--verify-shapes",
            "--verify-diagnostics=only-expected",
        ],
        Some(two_errs_src),
    );
    assert!(
        only_exp_out.status.success(),
        "only-expected mode should ignore extra error:\n{}",
        String::from_utf8_lossy(&only_exp_out.stderr)
    );

    // Multi-chunk failure reporting: both chunks fail and both must be reported in one run.
    let multi_fail_src = concat!(
        "module @c1 {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    // expected-error@+1 {{never happens}}\n",
        "    return %x : tensor<4xf32>\n",
        "  }\n",
        "}\n",
        "// -----\n",
        "module @c2 {\n",
        "  func.func @g(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %y = stablehlo.add %x, %undef : tensor<4xf32>\n",
        "    return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let multi_fail = run_cli(
        &["opt", "-q", "--split-input-file", "--verify-diagnostics"],
        Some(multi_fail_src),
    );
    assert!(!multi_fail.status.success());
    let multi_stderr = String::from_utf8_lossy(&multi_fail.stderr);
    assert!(
        multi_stderr.contains("<stdin>:4: expected error not produced: \"never happens\""),
        "expected chunk 1 failure on line 4, got:\n{multi_stderr}"
    );
    assert!(
        multi_stderr.contains("<stdin>:10: unexpected error: Undefined SSA value `%undef`"),
        "expected chunk 2 failure on line 10, got:\n{multi_stderr}"
    );

    // Malformed expected-error directive (missing `{{...}}`) must fail clearly.
    let malformed_src = concat!(
        "// expected-error@+1 missing delimiters\n",
        "module @m {}\n",
    );
    let malformed = run_cli(&["parse", "--verify-diagnostics"], Some(malformed_src));
    assert!(!malformed.status.success());
    let malformed_stderr = String::from_utf8_lossy(&malformed.stderr);
    assert!(
        malformed_stderr.contains("malformed expected-error directive"),
        "expected malformed directive error, got:\n{malformed_stderr}"
    );
}

#[test]
fn test_cli_verify_diagnostics_rejects_bytecode_flags_and_inputs() {
    let ok_src = concat!(
        "module @bc_test {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    return %x : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );

    // Reject --emit-bytecode with --verify-diagnostics on both parse and opt.
    let parse_emit_bc = run_cli(
        &["parse", "--emit-bytecode", "--verify-diagnostics"],
        Some(ok_src),
    );
    assert!(!parse_emit_bc.status.success());
    assert!(
        String::from_utf8_lossy(&parse_emit_bc.stderr)
            .contains("--emit-bytecode is not supported with --verify-diagnostics")
    );

    let opt_emit_bc = run_cli(
        &["opt", "--emit-bytecode", "--verify-diagnostics"],
        Some(ok_src),
    );
    assert!(!opt_emit_bc.status.success());
    assert!(
        String::from_utf8_lossy(&opt_emit_bc.stderr)
            .contains("--emit-bytecode is not supported with --verify-diagnostics")
    );

    // Emit a real .mlirbc bytecode file, then reject it in --verify-diagnostics mode.
    let bc_path = unique_tmp_path("verify_diag_input", "mlirbc");
    let bc_s = bc_path.to_str().expect("bc path utf8");
    let emit_out = run_cli(&["parse", "--emit-bytecode", "-o", bc_s], Some(ok_src));
    assert!(
        emit_out.status.success(),
        "failed to emit bytecode: {}",
        String::from_utf8_lossy(&emit_out.stderr)
    );

    let parse_bc_in = run_cli(&["parse", bc_s, "--verify-diagnostics"], None);
    assert!(!parse_bc_in.status.success());
    assert!(
        String::from_utf8_lossy(&parse_bc_in.stderr)
            .contains("--verify-diagnostics is not supported for binary MLIR bytecode")
    );

    let opt_bc_in = run_cli(&["opt", bc_s, "--verify-diagnostics"], None);
    assert!(!opt_bc_in.status.success());
    assert!(
        String::from_utf8_lossy(&opt_bc_in.stderr)
            .contains("--verify-diagnostics is not supported for binary MLIR bytecode")
    );

    let _ = fs::remove_file(&bc_path);
}

#[test]
fn test_cli_viz_loads_onnx_gguf_safetensors_hf_dir_and_stdin() {
    // 1. Help text documents multi-format model inputs.
    let help_out = run_cli(&["viz", "--help"], None);
    assert!(help_out.status.success());
    let help_txt = String::from_utf8_lossy(&help_out.stdout);
    for needle in [".onnx", ".gguf", ".safetensors", "HuggingFace"] {
        assert!(
            help_txt.contains(needle),
            "viz --help missing `{needle}`:\n{help_txt}"
        );
    }

    let base_mlir = concat!(
        "module @viz_multi_fmt {\n",
        "  func.func @main(%x: tensor<1x4xf32>) -> tensor<1x4xf32> {\n",
        "    %w = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0]]> : tensor<1x4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<1x4xf32>\n",
        "    func.return %y : tensor<1x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let module = castforge::ir::parse_mlir(base_mlir).expect("parse base_mlir");

    // 2. Direct .onnx binary input.
    let onnx_path = unique_tmp_path("viz_direct_model", "onnx");
    let onnx_html = unique_tmp_path("viz_direct_onnx", "html");
    castforge::ir::export_onnx_binary_file_with_options(
        &module,
        &onnx_path,
        &castforge::ir::OnnxExportOptions::default(),
    )
    .expect("export binary onnx");
    let onnx_out = run_cli(
        &[
            "viz",
            onnx_path.to_str().expect("onnx utf8"),
            "-f",
            "html",
            "-o",
            onnx_html.to_str().expect("onnx html utf8"),
        ],
        None,
    );
    assert!(
        onnx_out.status.success(),
        "viz .onnx failed: {}",
        String::from_utf8_lossy(&onnx_out.stderr)
    );
    let onnx_rendered = fs::read_to_string(&onnx_html).expect("read onnx html");
    assert!(onnx_rendered.contains(r#"id="graphViewport""#));
    assert!(onnx_rendered.contains(r#"id="exportSvgBtn""#));
    assert!(onnx_rendered.contains(r#"id="exportPngBtn""#));
    assert!(onnx_rendered.contains("stablehlo.add"));

    // 3. Direct .gguf input.
    let gguf_path = unique_tmp_path("viz_direct_model", "gguf");
    let gguf_html = unique_tmp_path("viz_direct_gguf", "html");
    castforge::ir::export_gguf_file(&module, &gguf_path).expect("export gguf");
    let gguf_out = run_cli(
        &[
            "viz",
            gguf_path.to_str().expect("gguf utf8"),
            "-f",
            "html",
            "-o",
            gguf_html.to_str().expect("gguf html utf8"),
        ],
        None,
    );
    assert!(
        gguf_out.status.success(),
        "viz .gguf failed: {}",
        String::from_utf8_lossy(&gguf_out.stderr)
    );
    let gguf_rendered = fs::read_to_string(&gguf_html).expect("read gguf html");
    assert!(gguf_rendered.contains("renderEdgeOverlays"));

    // 4. Direct .safetensors input.
    let st_path = unique_tmp_path("viz_direct_weights", "safetensors");
    let st_html = unique_tmp_path("viz_direct_st", "html");
    let mut store = castforge::ir::TensorStore::new();
    store.insert(castforge::ir::TensorEntry::from_f32(
        "layer.weight",
        castforge::ir::TensorType::new(
            vec![castforge::ir::Dim::Static(2), castforge::ir::Dim::Static(2)],
            castforge::ir::DType::F32,
        ),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    store
        .save_safetensors_file(&st_path)
        .expect("save safetensors");
    let st_out = run_cli(
        &[
            "viz",
            st_path.to_str().expect("st utf8"),
            "-f",
            "html",
            "-o",
            st_html.to_str().expect("st html utf8"),
        ],
        None,
    );
    assert!(
        st_out.status.success(),
        "viz .safetensors failed: {}",
        String::from_utf8_lossy(&st_out.stderr)
    );
    let st_rendered = fs::read_to_string(&st_html).expect("read safetensors html");
    assert!(st_rendered.contains("serializeGraphToSvg"));

    // 5. Direct HuggingFace model directory input.
    let hf_dir = unique_tmp_path("viz_direct_hf_dir", "dir");
    fs::create_dir_all(&hf_dir).expect("create hf dir");
    let hf_cfg = concat!(
        "{\n",
        "  \"model_type\": \"llama\",\n",
        "  \"hidden_size\": 4,\n",
        "  \"intermediate_size\": 8,\n",
        "  \"num_hidden_layers\": 1,\n",
        "  \"num_attention_heads\": 2,\n",
        "  \"seq_len\": 2\n",
        "}\n",
    );
    fs::write(hf_dir.join("config.json"), hf_cfg).expect("write config.json");
    let mut hf_store = castforge::ir::TensorStore::new();
    for suffix in [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
    ] {
        hf_store.insert(castforge::ir::TensorEntry::from_f32(
            format!("model.layers.0.{suffix}"),
            castforge::ir::TensorType::new(
                vec![castforge::ir::Dim::Static(4), castforge::ir::Dim::Static(4)],
                castforge::ir::DType::F32,
            ),
            vec![0.1; 16],
        ));
    }
    hf_store.insert(castforge::ir::TensorEntry::from_f32(
        "model.layers.0.mlp.gate_proj.weight",
        castforge::ir::TensorType::new(
            vec![castforge::ir::Dim::Static(4), castforge::ir::Dim::Static(8)],
            castforge::ir::DType::F32,
        ),
        vec![0.2; 32],
    ));
    hf_store.insert(castforge::ir::TensorEntry::from_f32(
        "model.layers.0.mlp.up_proj.weight",
        castforge::ir::TensorType::new(
            vec![castforge::ir::Dim::Static(4), castforge::ir::Dim::Static(8)],
            castforge::ir::DType::F32,
        ),
        vec![0.3; 32],
    ));
    hf_store.insert(castforge::ir::TensorEntry::from_f32(
        "model.layers.0.mlp.down_proj.weight",
        castforge::ir::TensorType::new(
            vec![castforge::ir::Dim::Static(8), castforge::ir::Dim::Static(4)],
            castforge::ir::DType::F32,
        ),
        vec![0.4; 32],
    ));
    let hf_st_path = hf_dir.join("model.safetensors");
    hf_store
        .save_safetensors_file(&hf_st_path)
        .expect("save hf safetensors");
    let hf_html = unique_tmp_path("viz_direct_hf", "html");
    let hf_out = run_cli(
        &[
            "viz",
            hf_dir.to_str().expect("hf dir utf8"),
            "-f",
            "html",
            "-o",
            hf_html.to_str().expect("hf html utf8"),
        ],
        None,
    );
    assert!(
        hf_out.status.success(),
        "viz HF dir failed: {}",
        String::from_utf8_lossy(&hf_out.stderr)
    );
    let hf_rendered = fs::read_to_string(&hf_html).expect("read hf html");
    assert!(hf_rendered.contains(r#"id="zoomFitBtn""#));

    // 6. Stdin MLIR input still works.
    let stdin_out = run_cli(&["viz", "-", "-f", "html"], Some(base_mlir));
    assert!(
        stdin_out.status.success(),
        "viz stdin failed: {}",
        String::from_utf8_lossy(&stdin_out.stderr)
    );
    let stdin_rendered = String::from_utf8_lossy(&stdin_out.stdout);
    assert!(stdin_rendered.contains("stablehlo.add"));

    let _ = fs::remove_file(&onnx_path);
    let _ = fs::remove_file(&onnx_html);
    let _ = fs::remove_file(&gguf_path);
    let _ = fs::remove_file(&gguf_html);
    let _ = fs::remove_file(&st_path);
    let _ = fs::remove_file(&st_html);
    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_file(&hf_html);
}

#[test]
fn test_cli_viz_direction_flag_mermaid_dot_and_html() {
    let mlir_src = concat!(
        "module @viz_dir {\n",
        "  func.func @forward(%x: tensor<1x4xf32>, %y: tensor<1x4xf32>) -> tensor<1x4xf32> {\n",
        "    %0 = stablehlo.add %x, %y : tensor<1x4xf32>\n",
        "    func.return %0 : tensor<1x4xf32>\n",
        "  }\n",
        "}\n",
    );

    let mmd_default = run_cli(&["viz", "-", "-f", "mermaid"], Some(mlir_src));
    assert!(mmd_default.status.success());
    assert!(
        String::from_utf8_lossy(&mmd_default.stdout).starts_with("flowchart TD\n"),
        "default mermaid direction must remain TD"
    );

    let mmd_lr = run_cli(
        &["viz", "-", "-f", "mermaid", "--direction", "lr"],
        Some(mlir_src),
    );
    assert!(mmd_lr.status.success());
    assert!(
        String::from_utf8_lossy(&mmd_lr.stdout).starts_with("flowchart LR\n"),
        "--direction lr must emit flowchart LR"
    );

    let dot_default = run_cli(&["viz", "-", "-f", "dot"], Some(mlir_src));
    assert!(dot_default.status.success());
    assert!(
        String::from_utf8_lossy(&dot_default.stdout).contains("  rankdir=TB;\n"),
        "default dot direction must remain TB"
    );

    let dot_lr = run_cli(
        &["viz", "-", "-f", "dot", "--direction", "lr"],
        Some(mlir_src),
    );
    assert!(dot_lr.status.success());
    assert!(
        String::from_utf8_lossy(&dot_lr.stdout).contains("  rankdir=LR;\n"),
        "--direction lr must emit rankdir=LR;"
    );

    let html_default = run_cli(&["viz", "-", "-f", "html"], Some(mlir_src));
    assert!(html_default.status.success());
    let html_default_str = String::from_utf8_lossy(&html_default.stdout);
    assert!(!html_default_str.contains(r#""initial_direction""#));

    let html_lr = run_cli(
        &["viz", "-", "-f", "html", "--direction", "lr"],
        Some(mlir_src),
    );
    assert!(html_lr.status.success());
    let html_lr_str = String::from_utf8_lossy(&html_lr.stdout);
    assert!(html_lr_str.contains(r#""initial_direction":"lr""#));
    assert!(html_lr_str.contains(r#"id="layoutHorizontalBtn""#));
}

#[test]
fn test_cli_bench_baseline_comparison_formats_warnings_and_regression_gates() {
    let mlir_src = r#"
module @bench_cmp {
  func.func @main(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %a = stablehlo.add %x, %y : tensor<4x4xf32>
    %b = stablehlo.multiply %a, %x : tensor<4x4xf32>
    func.return %b : tensor<4x4xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("bench_cmp_model", "mlir");
    let base_path = unique_tmp_path("bench_cmp_base", "json");
    let slow_base_path = unique_tmp_path("bench_cmp_slow_base", "json");
    let fast_base_path = unique_tmp_path("bench_cmp_fast_base", "json");
    let mismatch_base_path = unique_tmp_path("bench_cmp_mismatch_base", "json");
    fs::write(&mlir_path, mlir_src).expect("write bench_cmp_model.mlir");

    let mlir_s = mlir_path.to_str().expect("mlir path utf8");
    let base_s = base_path.to_str().expect("base path utf8");
    let slow_s = slow_base_path.to_str().expect("slow base path utf8");
    let fast_s = fast_base_path.to_str().expect("fast base path utf8");
    let mismatch_s = mismatch_base_path
        .to_str()
        .expect("mismatch base path utf8");

    // 1. Capture a real baseline JSON via `castforge bench --json -o base.json`.
    let capture = run_cli(
        &[
            "bench", mlir_s, "--target", "c", "--warmup", "1", "--iters", "3", "--json", "-o",
            base_s,
        ],
        None,
    );
    assert!(
        capture.status.success(),
        "baseline capture failed: {}",
        String::from_utf8_lossy(&capture.stderr)
    );
    let base_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&base_path).expect("read base.json"))
            .expect("parse base.json");
    assert!(base_val.get("p50_latency_ns").is_some());

    // 2. Compare in human-readable text mode.
    let human_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            base_s,
        ],
        None,
    );
    assert!(
        human_out.status.success(),
        "bench --baseline human failed: {}",
        String::from_utf8_lossy(&human_out.stderr)
    );
    let human_stdout = String::from_utf8_lossy(&human_out.stdout);
    assert!(
        human_stdout.contains("=== Baseline Comparison"),
        "missing comparison header:\n{human_stdout}"
    );
    assert!(
        human_stdout.contains("p50_latency_ns") && human_stdout.contains("throughput_ips"),
        "missing comparison metrics:\n{human_stdout}"
    );

    // 3. Compare in structured JSON mode ({baseline, candidate, comparison}).
    let json_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            base_s,
            "--json",
        ],
        None,
    );
    assert!(
        json_out.status.success(),
        "bench --baseline --json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let cmp_json: serde_json::Value =
        serde_json::from_slice(&json_out.stdout).expect("parse comparison json");
    assert!(cmp_json.get("baseline").is_some());
    assert!(cmp_json.get("candidate").is_some());
    assert_eq!(cmp_json["comparison"]["mode"], "baseline");
    assert_eq!(cmp_json["comparison"]["compare_metric"], "p50");
    assert!(cmp_json["comparison"]["p50_latency_ns"]["delta_pct"].is_number());
    assert!(cmp_json["comparison"]["p50_latency_ns"]["speedup"].is_number());
    assert!(cmp_json["comparison"]["throughput_ips"]["speedup"].is_number());

    // 4. Compare in CSV mode.
    let csv_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            base_s,
            "--csv",
        ],
        None,
    );
    assert!(
        csv_out.status.success(),
        "bench --baseline --csv failed: {}",
        String::from_utf8_lossy(&csv_out.stderr)
    );
    let csv_stdout = String::from_utf8_lossy(&csv_out.stdout);
    assert!(csv_stdout.lines().any(|l| l.starts_with("baseline,")));
    assert!(csv_stdout.lines().any(|l| l.starts_with("delta_pct,")));
    assert!(csv_stdout.lines().any(|l| l.starts_with("speedup,")));
    for line in csv_stdout.lines() {
        assert_eq!(
            line.split(',').count(),
            16,
            "expected 16 CSV columns: {line}"
        );
    }

    // 5. Deterministic regression gate PASS (baseline artificially huge -> speedup).
    let mut slow_base = base_val.clone();
    slow_base["avg_latency_ns"] = serde_json::json!(1.0e12);
    slow_base["p50_latency_ns"] = serde_json::json!(1.0e12);
    slow_base["p95_latency_ns"] = serde_json::json!(1.0e12);
    slow_base["p99_latency_ns"] = serde_json::json!(1.0e12);
    fs::write(
        &slow_base_path,
        serde_json::to_string_pretty(&slow_base).expect("serialize slow base"),
    )
    .expect("write slow base");
    let gate_pass = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            slow_s,
            "--max-regression",
            "0.0",
        ],
        None,
    );
    assert!(
        gate_pass.status.success(),
        "expected regression gate pass: {}",
        String::from_utf8_lossy(&gate_pass.stderr)
    );
    assert!(
        String::from_utf8_lossy(&gate_pass.stdout).contains("Regression Gate: PASSED"),
        "expected PASSED line in stdout"
    );

    // 6. Deterministic regression gate FAIL (baseline artificially tiny -> regression).
    //    Verify stdout still contains full report and stderr names metric, delta, and threshold.
    let mut fast_base = base_val.clone();
    fast_base["avg_latency_ns"] = serde_json::json!(0.001);
    fast_base["p50_latency_ns"] = serde_json::json!(0.001);
    fast_base["p95_latency_ns"] = serde_json::json!(0.001);
    fast_base["p99_latency_ns"] = serde_json::json!(0.001);
    fs::write(
        &fast_base_path,
        serde_json::to_string_pretty(&fast_base).expect("serialize fast base"),
    )
    .expect("write fast base");
    let gate_fail = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            fast_s,
            "--compare-metric",
            "mean",
            "--max-regression",
            "5.0",
        ],
        None,
    );
    assert!(
        !gate_fail.status.success(),
        "expected regression gate failure"
    );
    let fail_stdout = String::from_utf8_lossy(&gate_fail.stdout);
    assert!(
        fail_stdout.contains("=== Baseline Comparison")
            && fail_stdout.contains("Regression Gate: FAILED"),
        "full report must be written before failing:\n{fail_stdout}"
    );
    let fail_stderr = String::from_utf8_lossy(&gate_fail.stderr);
    assert!(
        fail_stderr.contains("mean")
            && fail_stderr.contains("avg_latency_ns")
            && fail_stderr.contains("+5.00%"),
        "stderr must name regressed metric and threshold, got: {fail_stderr}"
    );

    // 7. Metadata mismatch warnings on stderr.
    let mut mismatch_base = base_val;
    mismatch_base["target"] = serde_json::json!("Rust");
    mismatch_base["function_name"] = serde_json::json!("other_fn");
    fs::write(
        &mismatch_base_path,
        serde_json::to_string_pretty(&mismatch_base).expect("serialize mismatch base"),
    )
    .expect("write mismatch base");
    let warn_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            mismatch_s,
        ],
        None,
    );
    assert!(warn_out.status.success());
    let warn_stderr = String::from_utf8_lossy(&warn_out.stderr);
    assert!(
        warn_stderr.contains("target differs") && warn_stderr.contains("function_name differs"),
        "expected metadata mismatch warnings on stderr, got: {warn_stderr}"
    );

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&base_path);
    let _ = fs::remove_file(&slow_base_path);
    let _ = fs::remove_file(&fast_base_path);
    let _ = fs::remove_file(&mismatch_base_path);
}

#[test]
fn test_cli_bench_compare_passes_and_validation_errors() {
    let mlir_src = r#"
module @bench_passes_cmp {
  func.func @main(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %dead = stablehlo.subtract %x, %y : tensor<4x4xf32>
    %a = stablehlo.add %x, %y : tensor<4x4xf32>
    func.return %a : tensor<4x4xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("bench_passes_cmp", "mlir");
    fs::write(&mlir_path, mlir_src).expect("write bench_passes_cmp.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir path utf8");

    // 1. `--compare-passes` with `-p dce` in JSON and human modes.
    let cmp_json_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "-p",
            "dce",
            "--compare-passes",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--json",
        ],
        None,
    );
    assert!(
        cmp_json_out.status.success(),
        "bench --compare-passes --json failed: {}",
        String::from_utf8_lossy(&cmp_json_out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&cmp_json_out.stdout).expect("parse compare-passes json");
    assert!(parsed.get("baseline").is_some());
    assert!(parsed.get("candidate").is_some());
    assert_eq!(parsed["comparison"]["mode"], "compare_passes");
    assert_eq!(parsed["comparison"]["passes"], "dce");

    let cmp_human_out = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "-p",
            "dce",
            "--compare-passes",
            "--warmup",
            "1",
            "--iters",
            "3",
        ],
        None,
    );
    assert!(cmp_human_out.status.success());
    assert!(
        String::from_utf8_lossy(&cmp_human_out.stdout)
            .contains("=== Pass Comparison (unoptimized vs -p dce) ===")
    );

    // 2. Argument validation errors.
    let conflict = run_cli(
        &[
            "bench",
            mlir_s,
            "-p",
            "dce",
            "--baseline",
            "base.json",
            "--compare-passes",
        ],
        None,
    );
    assert!(!conflict.status.success());
    assert!(
        String::from_utf8_lossy(&conflict.stderr)
            .contains("--baseline and --compare-passes cannot be combined")
    );

    let orphan_gate = run_cli(&["bench", mlir_s, "--max-regression", "5.0"], None);
    assert!(!orphan_gate.status.success());
    assert!(
        String::from_utf8_lossy(&orphan_gate.stderr)
            .contains("--max-regression requires either --baseline")
    );

    let neg_gate = run_cli(
        &[
            "bench",
            mlir_s,
            "-p",
            "dce",
            "--compare-passes",
            "--max-regression",
            "-1.0",
        ],
        None,
    );
    assert!(!neg_gate.status.success());
    assert!(String::from_utf8_lossy(&neg_gate.stderr).contains("Invalid --max-regression"));

    let nan_gate = run_cli(
        &[
            "bench",
            mlir_s,
            "-p",
            "dce",
            "--compare-passes",
            "--max-regression",
            "NaN",
        ],
        None,
    );
    assert!(!nan_gate.status.success());
    assert!(String::from_utf8_lossy(&nan_gate.stderr).contains("Invalid --max-regression"));

    let no_passes = run_cli(&["bench", mlir_s, "--compare-passes"], None);
    assert!(!no_passes.status.success());
    assert!(
        String::from_utf8_lossy(&no_passes.stderr)
            .contains("--compare-passes requires -p/--passes")
    );

    let artifact_cmp = run_cli(
        &[
            "bench",
            "--artifact",
            "dummy.so",
            "-p",
            "dce",
            "--compare-passes",
        ],
        None,
    );
    assert!(!artifact_cmp.status.success());
    assert!(
        String::from_utf8_lossy(&artifact_cmp.stderr)
            .contains("--compare-passes cannot be combined with --artifact")
    );

    let missing_base = unique_tmp_path("missing_bench_base", "json");
    let missing_base_s = missing_base.to_str().expect("missing base path utf8");
    let missing_out = run_cli(&["bench", mlir_s, "--baseline", missing_base_s], None);
    assert!(!missing_out.status.success());
    assert!(
        String::from_utf8_lossy(&missing_out.stderr)
            .contains("Failed to read benchmark baseline file")
    );

    let bad_json = unique_tmp_path("invalid_bench_base", "json");
    fs::write(&bad_json, "{ invalid json").expect("write invalid json");
    let bad_json_s = bad_json.to_str().expect("bad json path utf8");
    let bad_out = run_cli(&["bench", mlir_s, "--baseline", bad_json_s], None);
    assert!(!bad_out.status.success());
    assert!(
        String::from_utf8_lossy(&bad_out.stderr)
            .contains("Failed to parse benchmark baseline JSON")
    );

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&bad_json);
}

#[test]
fn test_cli_bench_chained_comparison_json_csv_gate_and_compare_passes_config_isolation() {
    let mlir_src = r#"
module @bench_parity {
  func.func @main(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %dead = stablehlo.subtract %x, %y : tensor<4x4xf32>
    %a = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %a : tensor<4x4xf32>
  }
}
"#;
    let mlir_path = unique_tmp_path("bench_parity_model", "mlir");
    let run1_path = unique_tmp_path("bench_parity_run1", "json");
    let run2_path = unique_tmp_path("bench_parity_run2", "json");
    let pass_cmp_path = unique_tmp_path("bench_parity_pass_cmp", "json");
    let unrelated_path = unique_tmp_path("bench_parity_unrelated", "json");
    let db_path = unique_tmp_path("bench_parity_tuning_db", "jsonl");
    fs::write(&mlir_path, mlir_src).expect("write bench_parity_model.mlir");

    let mlir_s = mlir_path.to_str().expect("mlir path utf8");
    let run1_s = run1_path.to_str().expect("run1 path utf8");
    let run2_s = run2_path.to_str().expect("run2 path utf8");
    let pass_cmp_s = pass_cmp_path.to_str().expect("pass_cmp path utf8");
    let unrelated_s = unrelated_path.to_str().expect("unrelated path utf8");
    let db_s = db_path.to_str().expect("db path utf8");

    // 1. Capture flat baseline run1.json, then comparison run2.json, then chain run2.json into
    //    --baseline for run3.
    let run1 = run_cli(
        &[
            "bench", mlir_s, "--target", "c", "--warmup", "1", "--iters", "3", "--json", "-o",
            run1_s,
        ],
        None,
    );
    assert!(
        run1.status.success(),
        "run1 failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );

    let run2 = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            run1_s,
            "--json",
            "-o",
            run2_s,
        ],
        None,
    );
    assert!(
        run2.status.success(),
        "run2 failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let run2_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&run2_path).expect("read run2.json"))
            .expect("parse run2.json");

    let run3 = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            run2_s,
            "--json",
        ],
        None,
    );
    assert!(
        run3.status.success(),
        "chaining comparison JSON into --baseline failed: {}",
        String::from_utf8_lossy(&run3.stderr)
    );
    let run3_val: serde_json::Value =
        serde_json::from_slice(&run3.stdout).expect("parse run3 json");
    assert_eq!(
        run3_val["baseline"]["p50_latency_ns"], run2_val["candidate"]["p50_latency_ns"],
        "chained baseline must extract prior candidate"
    );

    // 2. Also chain `--compare-passes --json` output back into `--baseline`.
    let pass_cmp = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "-p",
            "dce",
            "--compare-passes",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--json",
            "-o",
            pass_cmp_s,
        ],
        None,
    );
    assert!(
        pass_cmp.status.success(),
        "compare-passes capture failed: {}",
        String::from_utf8_lossy(&pass_cmp.stderr)
    );
    let pass_cmp_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&pass_cmp_path).expect("read pass_cmp.json"))
            .expect("parse pass_cmp.json");

    let chained_pass_cmp = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            pass_cmp_s,
            "--json",
        ],
        None,
    );
    assert!(
        chained_pass_cmp.status.success(),
        "chaining compare-passes JSON into --baseline failed: {}",
        String::from_utf8_lossy(&chained_pass_cmp.stderr)
    );
    let chained_pass_val: serde_json::Value =
        serde_json::from_slice(&chained_pass_cmp.stdout).expect("parse chained pass cmp json");
    assert_eq!(
        chained_pass_val["baseline"]["avg_latency_ns"],
        pass_cmp_val["candidate"]["avg_latency_ns"]
    );

    // 3. Unrelated JSON fails with actionable format message (not raw serde missing-field error).
    fs::write(&unrelated_path, r#"{"hello": "world"}"#).expect("write unrelated json");
    let unrelated_out = run_cli(&["bench", mlir_s, "--baseline", unrelated_s], None);
    assert!(!unrelated_out.status.success());
    let unrelated_err = String::from_utf8_lossy(&unrelated_out.stderr);
    assert!(
        unrelated_err.contains("JitBenchmarkResult")
            && unrelated_err.contains("{baseline, candidate, comparison}"),
        "expected actionable format error, got: {unrelated_err}"
    );
    assert!(
        !unrelated_err.contains("missing field"),
        "must not leak raw serde missing-field error: {unrelated_err}"
    );

    // 4. CSV comparison mode with --max-regression emits 16-column regression_gate row;
    //    without --max-regression omits it.
    let mut slow_wrapped = run2_val;
    slow_wrapped["candidate"]["p50_latency_ns"] = serde_json::json!(1.0e12);
    let slow_wrapped_path = unique_tmp_path("bench_parity_slow_wrapped", "json");
    let slow_wrapped_s = slow_wrapped_path.to_str().expect("slow wrapped utf8");
    fs::write(
        &slow_wrapped_path,
        serde_json::to_string_pretty(&slow_wrapped).expect("serialize slow wrapped"),
    )
    .expect("write slow wrapped");

    let csv_with_gate = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            slow_wrapped_s,
            "--max-regression",
            "5.0",
            "--csv",
        ],
        None,
    );
    assert!(
        csv_with_gate.status.success(),
        "csv with regression gate failed: {}",
        String::from_utf8_lossy(&csv_with_gate.stderr)
    );
    let csv_text = String::from_utf8_lossy(&csv_with_gate.stdout);
    let gate_line = csv_text
        .lines()
        .find(|l| l.starts_with("regression_gate,"))
        .expect("expected regression_gate CSV row");
    let gate_cols: Vec<&str> = gate_line.split(',').collect();
    assert_eq!(gate_cols.len(), 16, "regression_gate row must have 16 cols");
    assert_eq!(gate_cols[3], "p50");
    assert_eq!(gate_cols[14], "passed");
    assert_eq!(gate_cols[15], "5.000");

    let csv_no_gate = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--baseline",
            slow_wrapped_s,
            "--csv",
        ],
        None,
    );
    assert!(csv_no_gate.status.success());
    assert!(
        !String::from_utf8_lossy(&csv_no_gate.stdout)
            .lines()
            .any(|l| l.starts_with("regression_gate,")),
        "CSV without --max-regression must omit regression_gate row"
    );

    // 5. `--compare-passes` with `--tuning-records` isolates untuned baseline.config from tuned
    //    candidate.config.
    let mut opt_mod = castforge::ir::parse_mlir(mlir_src).expect("parse mlir");
    let registry = castforge::passes::PassRegistry::with_builtin_passes();
    let mut pm = castforge::passes::PassManager::from_pipeline_str(&registry, "dce")
        .expect("build dce pipeline");
    pm.run(&mut opt_mod).expect("run dce");
    let opt_hash = castforge::codegen::compute_workload_hash(&opt_mod);
    let tuned_cfg = castforge::codegen::TargetConfig {
        tile_m: 32,
        unroll_factor: 4,
        loop_order: castforge::codegen::GemmLoopOrder::Mkn,
        vectorize: true,
        ..castforge::codegen::TargetConfig::default()
    };
    let rec = castforge::codegen::TuningRecord {
        schema_version: castforge::codegen::TUNING_RECORD_SCHEMA_VERSION,
        workload_hash: opt_hash,
        target: castforge::codegen::CodegenTarget::C,
        roofline: castforge::codegen::HardwareRoofline::default(),
        config: tuned_cfg,
        min_latency_ns: Some(10.0),
        avg_latency_ns: Some(12.0),
        status: castforge::codegen::AutotuneCandidateStatus::JitVerified,
        recorded_at_unix_s: 1_700_000_000,
    };
    castforge::codegen::TuningDatabase::append_record_to_path(&db_path, &rec)
        .expect("write tuning db");

    let cmp_tuned = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "-p",
            "dce",
            "--compare-passes",
            "--tuning-records",
            db_s,
            "--warmup",
            "1",
            "--iters",
            "2",
            "--json",
        ],
        None,
    );
    assert!(
        cmp_tuned.status.success(),
        "compare-passes with --tuning-records failed: {}",
        String::from_utf8_lossy(&cmp_tuned.stderr)
    );
    let cmp_tuned_val: serde_json::Value =
        serde_json::from_slice(&cmp_tuned.stdout).expect("parse compare-passes tuned json");
    let default_cfg = castforge::codegen::TargetConfig::default();
    assert_eq!(
        cmp_tuned_val["baseline"]["config"]["tile_m"],
        serde_json::json!(default_cfg.tile_m)
    );
    assert_eq!(
        cmp_tuned_val["baseline"]["config"]["unroll_factor"],
        serde_json::json!(default_cfg.unroll_factor)
    );
    assert_eq!(
        cmp_tuned_val["candidate"]["config"]["tile_m"],
        serde_json::json!(32)
    );
    assert_eq!(
        cmp_tuned_val["candidate"]["config"]["unroll_factor"],
        serde_json::json!(4)
    );

    // 6. `--compare-passes` with `--autotune` also keeps baseline.config untuned.
    let cmp_auto = run_cli(
        &[
            "bench",
            mlir_s,
            "--target",
            "c",
            "-p",
            "dce",
            "--compare-passes",
            "--autotune",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--json",
        ],
        None,
    );
    assert!(
        cmp_auto.status.success(),
        "compare-passes with --autotune failed: {}",
        String::from_utf8_lossy(&cmp_auto.stderr)
    );
    let cmp_auto_val: serde_json::Value =
        serde_json::from_slice(&cmp_auto.stdout).expect("parse compare-passes autotune json");
    let base_cfg_json = serde_json::to_value(default_cfg).expect("serialize default TargetConfig");
    assert_eq!(
        cmp_auto_val["baseline"]["config"], base_cfg_json,
        "baseline.config must stay untuned when --compare-passes is combined with --autotune"
    );

    let _ = fs::remove_file(&mlir_path);
    let _ = fs::remove_file(&run1_path);
    let _ = fs::remove_file(&run2_path);
    let _ = fs::remove_file(&pass_cmp_path);
    let _ = fs::remove_file(&unrelated_path);
    let _ = fs::remove_file(&slow_wrapped_path);
    let _ = fs::remove_file(&db_path);
}

#[test]
fn test_cli_gguf_option_validation_and_fallback_reporting() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType, import_gguf_bytes};

    // 1. Clap rejects contradictory and incomplete GGUF flags before loading any input file.
    let missing_in = unique_tmp_path("gguf_missing_input", "safetensors");
    let missing_in_s = missing_in.to_str().expect("missing input utf8");
    let out_dummy = unique_tmp_path("gguf_dummy_out", "gguf");
    let out_dummy_s = out_dummy.to_str().expect("dummy out utf8");

    for (args, expected_terms) in [
        (
            vec![
                "export",
                missing_in_s,
                "-o",
                out_dummy_s,
                "--gguf-type",
                "q4_k",
                "--gguf-leave-output-tensor",
                "--gguf-output-tensor-type",
                "f16",
            ],
            vec!["cannot be used with", "--gguf-output-tensor-type"],
        ),
        (
            vec![
                "export",
                missing_in_s,
                "-o",
                out_dummy_s,
                "--gguf-type",
                "q4_k",
                "--gguf-pure",
                "--gguf-leave-output-tensor",
            ],
            vec!["cannot be used with", "--gguf-leave-output-tensor"],
        ),
        (
            vec![
                "export",
                missing_in_s,
                "-o",
                out_dummy_s,
                "--gguf-type",
                "q4_k",
                "--gguf-pure",
                "--gguf-output-tensor-type",
                "f16",
            ],
            vec!["cannot be used with", "--gguf-output-tensor-type"],
        ),
        (
            vec!["export", missing_in_s, "-o", out_dummy_s, "--gguf-pure"],
            vec!["required", "--gguf-type"],
        ),
        (
            vec![
                "export",
                missing_in_s,
                "-o",
                out_dummy_s,
                "--gguf-leave-output-tensor",
            ],
            vec!["required", "--gguf-type"],
        ),
    ] {
        let res = run_cli(&args, None);
        assert!(
            !res.status.success(),
            "expected Clap parse failure for {args:?}"
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        for term in expected_terms {
            assert!(
                stderr.contains(term),
                "expected `{term}` in stderr for {args:?}, got:\n{stderr}"
            );
        }
    }

    // 2. `castforge chain` enforces the same shared GgufExportOptions validation rules.
    for (stage, expected) in [
        (
            "import-safetensors,export-gguf(type=q4_k,leave_output_tensor=true,\
             output_tensor_type=f16)",
            "leave-output-tensor",
        ),
        (
            "import-safetensors,export-gguf(type=q4_k,pure=true,leave_output_tensor=true)",
            "pure",
        ),
        (
            "import-safetensors,export-gguf(type=q4_k,pure=true,output_tensor_type=f16)",
            "pure",
        ),
        ("import-safetensors,export-gguf(pure=true)", "requires"),
        (
            "import-safetensors,export-gguf(leave_output_tensor=true)",
            "requires",
        ),
    ] {
        let res = run_cli(
            &["chain", missing_in_s, "-s", stage, "-o", out_dummy_s],
            None,
        );
        assert!(!res.status.success(), "expected chain failure for {stage}");
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains(expected),
            "expected `{expected}` in chain stderr for {stage}, got:\n{stderr}"
        );
    }

    // 3. Non-pure GGUF export prints a concise fallback summary to stderr and keeps stdout clean.
    let mut store = TensorStore::new();
    let aligned_vals: Vec<f32> = (0..512).map(|i| (i as f32) * 0.001).collect();
    store.insert(TensorEntry::from_f32(
        "blk.0.attn_q.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
        aligned_vals.clone(),
    ));
    store.insert(TensorEntry::from_f32(
        "blk.0.attn_norm.weight",
        TensorType::new(vec![Dim::Static(256)], DType::F32),
        vec![1.0; 256],
    ));
    store.insert(TensorEntry::from_f32(
        "blk.0.unaligned.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(100)], DType::F32),
        vec![0.25; 200],
    ));
    store.insert(TensorEntry::from_f32(
        "output.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
        aligned_vals,
    ));
    let st_path = unique_tmp_path("gguf_fallback_report", "safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("save safetensors");
    let st_s = st_path.to_str().expect("st utf8");

    let out_q4km = unique_tmp_path("gguf_fallback_q4km", "gguf");
    let out_q4km_s = out_q4km.to_str().expect("q4km utf8");
    let res_q4km = run_cli(
        &["export", st_s, "-o", out_q4km_s, "--gguf-type", "Q4_K_M"],
        None,
    );
    assert!(
        res_q4km.status.success(),
        "Q4_K_M export failed: {}",
        String::from_utf8_lossy(&res_q4km.stderr)
    );
    assert!(
        res_q4km.stdout.is_empty(),
        "stdout should stay clean on export"
    );
    let stderr_q4km = String::from_utf8_lossy(&res_q4km.stderr);
    for expected in [
        "quantized 2/4 GGUF tensor(s)",
        "2 fell back:",
        "blk.0.attn_norm.weight -> F32 (1D/0D tensor)",
        "blk.0.unaligned.weight -> F16 (inner dim 100 not divisible by block size 256)",
    ] {
        assert!(
            stderr_q4km.contains(expected),
            "expected `{expected}` in stderr, got:\n{stderr_q4km}"
        );
    }
    let _ = fs::remove_file(&out_q4km);

    // 4. --gguf-leave-output-tensor also reports the unquantized output tensor on stderr.
    let out_leave = unique_tmp_path("gguf_fallback_leave", "gguf");
    let out_leave_s = out_leave.to_str().expect("leave utf8");
    let res_leave = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_leave_s,
            "--gguf-type",
            "Q4_K_M",
            "--gguf-leave-output-tensor",
        ],
        None,
    );
    assert!(res_leave.status.success());
    assert!(res_leave.stdout.is_empty());
    let stderr_leave = String::from_utf8_lossy(&res_leave.stderr);
    assert!(
        stderr_leave.contains("quantized 1/4 GGUF tensor(s)")
            && stderr_leave.contains("left unquantized: [output.weight (F32)]"),
        "expected left-unquantized note in stderr, got:\n{stderr_leave}"
    );
    let _ = fs::remove_file(&out_leave);

    // 5. Standalone --gguf-output-tensor-type f16 remains valid and produces clean stderr.
    let out_head = unique_tmp_path("gguf_standalone_head", "gguf");
    let out_head_s = out_head.to_str().expect("head utf8");
    let res_head = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_head_s,
            "--gguf-output-tensor-type",
            "f16",
        ],
        None,
    );
    assert!(
        res_head.status.success(),
        "standalone --gguf-output-tensor-type failed: {}",
        String::from_utf8_lossy(&res_head.stderr)
    );
    assert!(res_head.stderr.is_empty());
    let imp_head = import_gguf_bytes(&fs::read(&out_head).expect("read head")).expect("import");
    assert_eq!(
        imp_head
            .tensor_store
            .get("output.weight")
            .expect("output.weight")
            .ty
            .dtype,
        DType::F16
    );
    let _ = fs::remove_file(&out_head);
    let _ = fs::remove_file(&st_path);
}

#[test]
fn cli_export_and_chain_gguf_tensor_type_and_token_embedding_overrides() {
    use castforge::ir::{
        DType, Dim, GgmlType, TensorBacking, TensorEntry, TensorStore, TensorType,
        import_gguf_bytes,
    };

    let missing_in = unique_tmp_path("gguf_ov_missing", "safetensors");
    let missing_in_s = missing_in.to_str().expect("missing utf8");
    let out_dummy = unique_tmp_path("gguf_ov_dummy", "gguf");
    let out_dummy_s = out_dummy.to_str().expect("dummy utf8");

    // 1. Clap rejects --gguf-pure combined with --gguf-token-embedding-type or --gguf-tensor-type.
    for (args, expected_terms) in [
        (
            vec![
                "export",
                missing_in_s,
                "-o",
                out_dummy_s,
                "--gguf-type",
                "q4_k",
                "--gguf-pure",
                "--gguf-token-embedding-type",
                "q6_k",
            ],
            vec!["cannot be used with", "--gguf-token-embedding-type"],
        ),
        (
            vec![
                "export",
                missing_in_s,
                "-o",
                out_dummy_s,
                "--gguf-type",
                "q4_k",
                "--gguf-pure",
                "--gguf-tensor-type",
                ".*ffn_gate_inp.*=f32",
            ],
            vec!["cannot be used with", "--gguf-tensor-type"],
        ),
    ] {
        let res = run_cli(&args, None);
        assert!(
            !res.status.success(),
            "expected Clap parse failure for {args:?}"
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        for term in expected_terms {
            assert!(
                stderr.contains(term),
                "expected `{term}` in stderr for {args:?}, got:\n{stderr}"
            );
        }
    }

    // 2. Non-GGUF format guard rejects the new flags before loading weights.
    let out_onnx = unique_tmp_path("gguf_ov_bad_fmt", "onnx");
    let out_onnx_s = out_onnx.to_str().expect("onnx utf8");
    for extra in [
        vec!["--gguf-token-embedding-type", "q6_k"],
        vec!["--gguf-tensor-type", ".*ffn_gate_inp.*=f32"],
    ] {
        let mut args = vec!["export", missing_in_s, "-o", out_onnx_s];
        args.extend(extra);
        let res = run_cli(&args, None);
        assert!(!res.status.success(), "expected format error for {args:?}");
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains("--gguf-token-embedding-type") && stderr.contains("--gguf-tensor-type"),
            "expected new flags listed in format guard error, got:\n{stderr}"
        );
    }

    // 3. Malformed rule, invalid regex, and unsupported target fail fast before model load.
    for (flag, val, expected) in [
        (
            "--gguf-tensor-type",
            "missing_equals",
            "expected `<regex=type>`",
        ),
        ("--gguf-tensor-type", "[unclosed=f32", "Invalid regex"),
        ("--gguf-tensor-type", ".*attn.*=q2_k", "Invalid target type"),
        (
            "--gguf-token-embedding-type",
            "q2_k",
            "Unsupported GGUF target type",
        ),
    ] {
        let res = run_cli(
            &["export", missing_in_s, "-o", out_dummy_s, flag, val],
            None,
        );
        assert!(!res.status.success(), "expected failure for {flag} {val}");
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains(expected),
            "expected `{expected}` for {flag} {val}, got:\n{stderr}"
        );
    }

    // 4. End-to-end export with --gguf-type q4_k_m, --gguf-token-embedding-type q6_k, and
    //    repeatable --gguf-tensor-type rules verifying first-match-wins precedence.
    let mut store = TensorStore::new();
    let vals: Vec<f32> = (0..512).map(|i| (i as f32) * 0.001).collect();
    let shape = TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32);
    for name in [
        "token_embd.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "output.weight",
    ] {
        store.insert(TensorEntry::from_f32(name, shape.clone(), vals.clone()));
    }
    let st_path = unique_tmp_path("gguf_ov_in", "safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("save safetensors");
    let st_s = st_path.to_str().expect("st utf8");

    let out_gguf = unique_tmp_path("gguf_ov_out", "gguf");
    let out_gguf_s = out_gguf.to_str().expect("out gguf utf8");
    let res = run_cli(
        &[
            "export",
            st_s,
            "-o",
            out_gguf_s,
            "--gguf-type",
            "q4_k_m",
            "--gguf-token-embedding-type",
            "q6_k",
            "--gguf-tensor-type",
            ".*ffn_gate_inp.*=f32",
            "--gguf-tensor-type",
            r"blk\.0\.attn_q=q8_0",
            "--gguf-tensor-type",
            r"blk\.0\.attn_.*=f16",
            "--gguf-tensor-type",
            r"^output\.weight$=bf16",
            "--gguf-output-tensor-type",
            "f16",
        ],
        None,
    );
    assert!(
        res.status.success(),
        "export with overrides failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let imp = import_gguf_bytes(&fs::read(&out_gguf).expect("read gguf")).expect("import gguf");
    assert!(matches!(
        imp.tensor_store
            .get("token_embd.weight")
            .expect("token_embd")
            .backing,
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q6_K,
            ..
        }
    ));
    assert_eq!(
        imp.tensor_store
            .get("blk.0.ffn_gate_inp.weight")
            .expect("router")
            .ty
            .dtype,
        DType::F32
    );
    assert!(matches!(
        imp.tensor_store
            .get("blk.0.attn_q.weight")
            .expect("attn_q")
            .backing,
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q8_0,
            ..
        }
    ));
    assert_eq!(
        imp.tensor_store
            .get("blk.0.attn_k.weight")
            .expect("attn_k")
            .ty
            .dtype,
        DType::F16
    );
    assert_eq!(
        imp.tensor_store
            .get("output.weight")
            .expect("output")
            .ty
            .dtype,
        DType::BF16
    );
    let _ = fs::remove_file(&out_gguf);

    // 5. `castforge chain` supports token_embedding_type and semicolon-separated tensor_types.
    let out_chain = unique_tmp_path("gguf_ov_chain", "gguf");
    let out_chain_s = out_chain.to_str().expect("chain gguf utf8");
    let chain_res = run_cli(
        &[
            "chain",
            st_s,
            "-s",
            "import-safetensors,export-gguf(type=q4_k_m,token_embedding_type=q6_k,\
             tensor_types=\".*ffn_gate_inp.*=f32;blk\\.0\\.attn_q=q8_0\")",
            "-o",
            out_chain_s,
        ],
        None,
    );
    assert!(
        chain_res.status.success(),
        "chain export-gguf with overrides failed: {}",
        String::from_utf8_lossy(&chain_res.stderr)
    );
    let imp_chain =
        import_gguf_bytes(&fs::read(&out_chain).expect("read chain gguf")).expect("import chain");
    assert!(matches!(
        imp_chain
            .tensor_store
            .get("token_embd.weight")
            .expect("chain token_embd")
            .backing,
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q6_K,
            ..
        }
    ));
    assert_eq!(
        imp_chain
            .tensor_store
            .get("blk.0.ffn_gate_inp.weight")
            .expect("chain router")
            .ty
            .dtype,
        DType::F32
    );
    assert!(matches!(
        imp_chain
            .tensor_store
            .get("blk.0.attn_q.weight")
            .expect("chain attn_q")
            .backing,
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q8_0,
            ..
        }
    ));

    let _ = fs::remove_file(&out_chain);
    let _ = fs::remove_file(&st_path);
}

fn assert_closed_pipe_clean_exit(args: &[&str]) {
    use std::io::Read;

    // 1. Drop stdout immediately to guarantee BrokenPipe when the child writes.
    let mut immediate = Command::new(bin_path())
        .args(args)
        .env("CASTFORGE_NO_CACHE", "1")
        .env_remove("CASTFORGE_CACHE_DIR")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn castforge {args:?}: {e}"));
    drop(immediate.stdout.take());
    let immediate_out = immediate.wait_with_output().expect("wait for castforge");
    let immediate_stderr = String::from_utf8_lossy(&immediate_out.stderr);
    assert!(
        immediate_out.status.success(),
        "immediate closed pipe for {args:?} must exit 0, status={}, stderr:\n{immediate_stderr}",
        immediate_out.status
    );
    assert!(
        !immediate_stderr.contains("panicked") && immediate_stderr.is_empty(),
        "immediate closed pipe for {args:?} must not panic or emit stderr:\n{immediate_stderr}"
    );

    // 2. Read a short prefix from stdout and close the pipe early (simulating `| head`).
    let mut prefix_child = Command::new(bin_path())
        .args(args)
        .env("CASTFORGE_NO_CACHE", "1")
        .env_remove("CASTFORGE_CACHE_DIR")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn castforge {args:?}: {e}"));
    let mut prefix = [0u8; 16];
    let n = prefix_child
        .stdout
        .take()
        .expect("piped stdout")
        .read(&mut prefix)
        .expect("read stdout prefix");
    assert!(
        n > 0,
        "expected non-empty stdout prefix for {args:?} before closing pipe"
    );
    let prefix_out = prefix_child.wait_with_output().expect("wait for castforge");
    let prefix_stderr = String::from_utf8_lossy(&prefix_out.stderr);
    assert!(
        prefix_out.status.success(),
        "early-closed pipe for {args:?} must exit 0, status={}, stderr:\n{prefix_stderr}",
        prefix_out.status
    );
    assert!(
        !prefix_stderr.contains("panicked") && prefix_stderr.is_empty(),
        "early-closed pipe for {args:?} must not panic or emit stderr:\n{prefix_stderr}"
    );
}

#[test]
fn test_cli_inspect_list_cache_and_direct_pass_help_broken_pipe_clean_exit() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    assert_closed_pipe_clean_exit(&["list-targets"]);
    assert_closed_pipe_clean_exit(&["list-targets", "--json"]);
    assert_closed_pipe_clean_exit(&["inspect", llama_s]);
    assert_closed_pipe_clean_exit(&["inspect", llama_s, "--json"]);
    assert_closed_pipe_clean_exit(&["cache", "status"]);
    assert_closed_pipe_clean_exit(&["cache", "status", "--json"]);
    assert_closed_pipe_clean_exit(&["fuse-norm", "--help"]);
}

#[test]
fn test_cli_rejects_cache_flags_on_non_native_codegen_and_non_jit_autotune() {
    let llama = repo_file("examples/llama_block.mlir");
    let llama_s = llama.to_str().expect("llama path utf8");

    let cg_dir = run_cli(
        &["codegen", llama_s, "-t", "c", "--cache-dir", "/tmp/unused"],
        None,
    );
    assert!(!cg_dir.status.success());
    let err = String::from_utf8_lossy(&cg_dir.stderr);
    assert!(err.contains("--cache-dir"), "unexpected error:\n{err}");

    let cg_no = run_cli(&["codegen", llama_s, "-t", "c", "--no-cache"], None);
    assert!(!cg_no.status.success());
    let err = String::from_utf8_lossy(&cg_no.stderr);
    assert!(err.contains("--no-cache"), "unexpected error:\n{err}");

    let at_dir = run_cli(&["autotune", llama_s, "--cache-dir", "/tmp/unused"], None);
    assert!(!at_dir.status.success());
    let err = String::from_utf8_lossy(&at_dir.stderr);
    assert!(
        err.contains("--bench-jit"),
        "expected --bench-jit requirement:\n{err}"
    );

    let at_no = run_cli(&["autotune", llama_s, "--no-cache"], None);
    assert!(!at_no.status.success());
    let err = String::from_utf8_lossy(&at_no.stderr);
    assert!(
        err.contains("--bench-jit"),
        "expected --bench-jit requirement:\n{err}"
    );
}

#[test]
fn test_cli_export_sharded_safetensors_and_validation() {
    use castforge::ir::{
        DType, Dim, TensorEntry, TensorStore, TensorType, import_safetensors_file,
    };

    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("castforge_cli_sharded_export_{pid}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");

    // Source checkpoint: 3 tensors (16B + 64B + 16B = 96B total payload).
    let mut src_store = TensorStore::new();
    let w0: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let w1: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5).collect();
    let w2: Vec<f32> = vec![-1.0, -2.0, -3.0, -4.0];
    src_store.insert(TensorEntry::from_f32(
        "layer.0.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        w0.clone(),
    ));
    src_store.insert(TensorEntry::from_f32(
        "embed.weight",
        TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32),
        w1.clone(),
    ));
    src_store.insert(TensorEntry::from_f32(
        "layer.1.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        w2.clone(),
    ));
    let src_st = dir.join("source.safetensors");
    src_store
        .save_safetensors_file(&src_st)
        .expect("write source safetensors");
    let src_s = src_st.to_str().expect("src utf8");

    // 1. Export to `.safetensors.index.json` with `--max-shard-size 32B` (auto-detected format,
    //    oversized 64B `embed.weight` placed in its own dedicated shard).
    let out_idx = dir.join("model.safetensors.index.json");
    let out_idx_s = out_idx.to_str().expect("idx utf8");
    let res_idx = run_cli(
        &["export", src_s, "-o", out_idx_s, "--max-shard-size", "32B"],
        None,
    );
    assert!(
        res_idx.status.success(),
        "sharded index export failed: {}",
        String::from_utf8_lossy(&res_idx.stderr)
    );
    assert!(out_idx.is_file());
    assert!(dir.join("model-00001-of-00003.safetensors").is_file());
    assert!(dir.join("model-00002-of-00003.safetensors").is_file());
    assert!(dir.join("model-00003-of-00003.safetensors").is_file());

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out_idx).expect("read manifest"))
            .expect("parse manifest");
    assert_eq!(manifest["metadata"]["total_size"].as_u64(), Some(96));
    assert_eq!(
        manifest["weight_map"]["layer.0.weight"].as_str(),
        Some("model-00001-of-00003.safetensors")
    );
    assert_eq!(
        manifest["weight_map"]["embed.weight"].as_str(),
        Some("model-00002-of-00003.safetensors")
    );
    assert_eq!(
        manifest["weight_map"]["layer.1.weight"].as_str(),
        Some("model-00003-of-00003.safetensors")
    );

    // Round-trip via TensorStore::load_safetensors_path and import_safetensors_file.
    let mut loaded_store = TensorStore::new();
    assert_eq!(
        loaded_store
            .load_safetensors_path(&out_idx)
            .expect("load sharded path"),
        3
    );
    let imported_mod = import_safetensors_file(&out_idx).expect("import sharded index");
    for (name, expected_shape, expected_vals) in [
        ("layer.0.weight", vec![Dim::Static(2), Dim::Static(2)], &w0),
        ("embed.weight", vec![Dim::Static(4), Dim::Static(4)], &w1),
        ("layer.1.weight", vec![Dim::Static(2), Dim::Static(2)], &w2),
    ] {
        let e1 = loaded_store.get(name).expect("loaded tensor");
        let e2 = imported_mod
            .tensor_store
            .get(name)
            .expect("imported tensor");
        assert_eq!(e1.ty.shape, expected_shape);
        assert_eq!(e1.ty.dtype, DType::F32);
        assert_eq!(&e1.to_f32_vec().expect("loaded vals"), expected_vals);
        assert_eq!(&e2.to_f32_vec().expect("imported vals"), expected_vals);
    }

    // 2. Single-file fallback when `--max-shard-size` exceeds total bytes for `.safetensors`.
    let out_single = dir.join("small.safetensors");
    let res_single = run_cli(
        &[
            "export",
            out_idx_s,
            "-o",
            out_single.to_str().expect("single utf8"),
            "--max-shard-size",
            "1KB",
        ],
        None,
    );
    assert!(
        res_single.status.success(),
        "single-file fallback failed: {}",
        String::from_utf8_lossy(&res_single.stderr)
    );
    assert!(out_single.is_file());
    assert!(!dir.join("small.safetensors.index.json").exists());

    // 3. Target `.safetensors` with `--max-shard-size` smaller than total triggers sharding.
    let out_split = dir.join("split.safetensors");
    let res_split = run_cli(
        &[
            "export",
            out_idx_s,
            "-o",
            out_split.to_str().expect("split utf8"),
            "--max-shard-size",
            "80B",
        ],
        None,
    );
    assert!(
        res_split.status.success(),
        "split export failed: {}",
        String::from_utf8_lossy(&res_split.stderr)
    );
    assert!(dir.join("split.safetensors.index.json").is_file());
    assert!(dir.join("split-00001-of-00002.safetensors").is_file());
    assert!(dir.join("split-00002-of-00002.safetensors").is_file());

    // 4. Reject `--max-shard-size` on non-SafeTensors formats with a clear error.
    let out_onnx = dir.join("bad.onnx");
    let res_onnx = run_cli(
        &[
            "export",
            src_s,
            "-o",
            out_onnx.to_str().expect("onnx utf8"),
            "--max-shard-size",
            "1MB",
        ],
        None,
    );
    assert!(!res_onnx.status.success());
    let onnx_err = String::from_utf8_lossy(&res_onnx.stderr);
    assert!(
        onnx_err.contains("--max-shard-size") && onnx_err.contains("safetensors"),
        "expected clear non-safetensors error, got:\n{onnx_err}"
    );

    // 5. Reject invalid `--max-shard-size` values with actionable CLI errors.
    for bad in ["0", "not-a-size", "5XB"] {
        let res_bad = run_cli(
            &["export", src_s, "-o", out_idx_s, "--max-shard-size", bad],
            None,
        );
        assert!(
            !res_bad.status.success(),
            "expected failure for --max-shard-size {bad}"
        );
        let err = String::from_utf8_lossy(&res_bad.stderr);
        assert!(
            err.contains("Invalid shard size"),
            "expected actionable shard size error for `{bad}`, got:\n{err}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_sharded_export_reporting_stale_cleanup_and_save_weights_index() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let dir = unique_tmp_path("sharded_report_cleanup_save_weights", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let mut src_store = TensorStore::new();
    let w0 = vec![1.0_f32, 2.0, 3.0, 4.0];
    let w1 = vec![5.0_f32, 6.0, 7.0, 8.0];
    let w2 = vec![9.0_f32, 10.0, 11.0, 12.0];
    let w3 = vec![13.0_f32, 14.0, 15.0, 16.0];
    for (name, vals) in [
        ("layer.0.weight", &w0),
        ("layer.1.weight", &w1),
        ("layer.2.weight", &w2),
        ("layer.3.weight", &w3),
    ] {
        src_store.insert(TensorEntry::from_f32(
            name,
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vals.clone(),
        ));
    }
    let src_st = dir.join("source.safetensors");
    src_store
        .save_safetensors_file(&src_st)
        .expect("write source safetensors");
    let src_s = src_st.to_str().expect("src utf8");

    // Unrelated file in export dir must remain untouched across all re-exports.
    let export_dir = dir.join("export_out");
    fs::create_dir_all(&export_dir).expect("create export dir");
    let unrelated = export_dir.join("keep_me.safetensors");
    fs::write(&unrelated, b"unrelated").expect("write unrelated");

    // 1. Export with `-o model.safetensors --max-shard-size 16B` -> redirects to 4 shards + index.
    let single_target = export_dir.join("model.safetensors");
    let index_target = export_dir.join("model.safetensors.index.json");
    let single_s = single_target.to_str().expect("single utf8");
    let index_s = index_target.to_str().expect("index utf8");

    let r4 = run_cli(
        &["export", src_s, "-o", single_s, "--max-shard-size", "16B"],
        None,
    );
    assert!(
        r4.status.success(),
        "4-shard export failed: {}",
        String::from_utf8_lossy(&r4.stderr)
    );
    assert!(r4.stdout.is_empty(), "export stdout must stay empty");
    let r4_err = String::from_utf8_lossy(&r4.stderr);
    assert!(
        r4_err.contains("[castforge:export]")
            && r4_err.contains("4 shard(s)")
            && r4_err.contains("4 tensor(s)")
            && r4_err.contains("64 bytes")
            && r4_err.contains("model.safetensors.index.json")
            && r4_err.contains("redirected from")
            && r4_err
                .contains("model-00001-of-00004.safetensors..model-00004-of-00004.safetensors"),
        "expected sharded export summary with redirection, got:\n{r4_err}"
    );
    for i in 1..=4 {
        assert!(
            export_dir
                .join(format!("model-{i:05}-of-00004.safetensors"))
                .is_file()
        );
    }

    // 2. Re-export from 4 shards to 2 shards: removes all 4 stale shards and reports them.
    let r2 = run_cli(
        &["export", src_s, "-o", index_s, "--max-shard-size", "32B"],
        None,
    );
    assert!(
        r2.status.success(),
        "2-shard re-export failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );
    let r2_err = String::from_utf8_lossy(&r2.stderr);
    assert!(
        r2_err.contains("[castforge:export]")
            && r2_err.contains("2 shard(s)")
            && r2_err.contains("Removed 4 stale sibling file(s)")
            && r2_err.contains("model-00001-of-00004.safetensors"),
        "expected stale shard removal report, got:\n{r2_err}"
    );
    for i in 1..=4 {
        assert!(
            !export_dir
                .join(format!("model-{i:05}-of-00004.safetensors"))
                .exists()
        );
    }
    assert!(
        export_dir
            .join("model-00001-of-00002.safetensors")
            .is_file()
    );
    assert!(
        export_dir
            .join("model-00002-of-00002.safetensors")
            .is_file()
    );

    // 3. Re-export as single-file fallback: removes index manifest and 2 prior shards.
    let r1 = run_cli(
        &["export", src_s, "-o", single_s, "--max-shard-size", "1KB"],
        None,
    );
    assert!(
        r1.status.success(),
        "single-file re-export failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let r1_err = String::from_utf8_lossy(&r1.stderr);
    assert!(
        r1_err.contains("Wrote single SafeTensors file")
            && r1_err.contains("Removed 3 stale sibling file(s)"),
        "expected single-file fallback and stale cleanup report, got:\n{r1_err}"
    );
    assert!(single_target.is_file());
    assert!(!index_target.exists());
    assert!(!export_dir.join("model-00001-of-00002.safetensors").exists());
    assert!(unrelated.is_file());

    // 4. Test `--save-weights <dir>/weights.safetensors.index.json` across import, export, opt,
    //    and direct-pass mode.
    let mlir_path = dir.join("model.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");
    let imp_idx = dir.join("imp_weights.safetensors.index.json");
    let imp_idx_s = imp_idx.to_str().expect("imp_idx utf8");
    let imp_res = run_cli(
        &["import", src_s, "--save-weights", imp_idx_s, "-o", mlir_s],
        None,
    );
    assert!(
        imp_res.status.success(),
        "import --save-weights index failed: {}",
        String::from_utf8_lossy(&imp_res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&imp_res.stderr).contains("[castforge:weights]"),
        "expected [castforge:weights] summary on import"
    );

    let exp_bc = dir.join("exported.mlirbc");
    let exp_idx = dir.join("exp_weights.safetensors.index.json");
    let exp_res = run_cli(
        &[
            "export",
            mlir_s,
            "-w",
            imp_idx_s,
            "--save-weights",
            exp_idx.to_str().expect("exp_idx utf8"),
            "-o",
            exp_bc.to_str().expect("exp_bc utf8"),
        ],
        None,
    );
    assert!(
        exp_res.status.success(),
        "export --save-weights index failed: {}",
        String::from_utf8_lossy(&exp_res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&exp_res.stderr).contains("[castforge:weights]"),
        "expected [castforge:weights] summary on export"
    );

    let opt_idx = dir.join("opt_weights.safetensors.index.json");
    let opt_res = run_cli(
        &[
            "opt",
            mlir_s,
            "-w",
            imp_idx_s,
            "-p",
            "dce",
            "--save-weights",
            opt_idx.to_str().expect("opt_idx utf8"),
        ],
        None,
    );
    assert!(
        opt_res.status.success(),
        "opt --save-weights index failed: {}",
        String::from_utf8_lossy(&opt_res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&opt_res.stderr).contains("[castforge:weights]"),
        "expected [castforge:weights] summary on opt"
    );

    let dp_idx = dir.join("dp_weights.safetensors.index.json");
    let dp_res = run_cli(
        &[
            "dce",
            mlir_s,
            "-w",
            imp_idx_s,
            "--save-weights",
            dp_idx.to_str().expect("dp_idx utf8"),
        ],
        None,
    );
    assert!(
        dp_res.status.success(),
        "direct-pass --save-weights index failed: {}",
        String::from_utf8_lossy(&dp_res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&dp_res.stderr).contains("[castforge:weights]"),
        "expected [castforge:weights] summary on direct-pass"
    );

    // Every `.safetensors.index.json` written by `--save-weights` must be valid JSON and
    // round-trip through TensorStore::load_safetensors_path.
    for idx in [&imp_idx, &exp_idx, &opt_idx, &dp_idx] {
        let text = fs::read_to_string(idx).expect("read index json");
        let parsed: serde_json::Value = serde_json::from_str(&text).expect("valid index json");
        assert_eq!(parsed["metadata"]["total_size"].as_u64(), Some(64));
        let mut loaded = TensorStore::new();
        assert_eq!(
            loaded
                .load_safetensors_path(idx)
                .expect("round-trip sharded save-weights"),
            4
        );
        assert_eq!(
            loaded
                .get("layer.0.weight")
                .expect("layer.0.weight")
                .to_f32_vec()
                .expect("f32"),
            w0
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_export_in_place_save_weights_preserves_lazy_shards_during_export() {
    use castforge_ir::{DType, Dim, SafetensorsShardOptions, TensorEntry, TensorStore, TensorType};

    let dir = unique_tmp_path("export_inplace_save_weights", "dir");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let mlir_path = dir.join("model.mlir");
    fs::write(
        &mlir_path,
        r#"module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}
"#,
    )
    .expect("write mlir");

    let mut store = TensorStore::new();
    let w0 = vec![1.0f32, 2.0, 3.0, 4.0];
    let w1 = vec![5.0f32, 6.0, 7.0, 8.0];
    let w2 = vec![9.0f32, 10.0, 11.0, 12.0];
    let w3 = vec![13.0f32, 14.0, 15.0, 16.0];
    for (name, vals) in [
        ("layer.0.weight", &w0),
        ("layer.1.weight", &w1),
        ("layer.2.weight", &w2),
        ("layer.3.weight", &w3),
    ] {
        store.insert(TensorEntry::from_f32(
            name,
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vals.clone(),
        ));
    }

    let idx_path = dir.join("ckpt.safetensors.index.json");
    let save_report = store
        .save_safetensors_sharded(&idx_path, SafetensorsShardOptions { max_shard_size: 16 })
        .expect("write multi-shard checkpoint");
    assert_eq!(save_report.shard_files.len(), 4);

    let out_st = dir.join("out.safetensors");
    let res = run_cli(
        &[
            "export",
            mlir_path.to_str().expect("mlir utf8"),
            "-w",
            idx_path.to_str().expect("idx utf8"),
            "--save-weights",
            idx_path.to_str().expect("idx utf8"),
            "--format",
            "safetensors",
            "-o",
            out_st.to_str().expect("out utf8"),
        ],
        None,
    );
    assert!(
        res.status.success(),
        "in-place export -w <idx> --save-weights <idx> failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_st.is_file());
    assert!(idx_path.is_file());

    let mut exported = TensorStore::new();
    assert_eq!(
        exported
            .load_safetensors_path(&out_st)
            .expect("reload exported safetensors"),
        4
    );
    for (name, expected) in [
        ("layer.0.weight", &w0),
        ("layer.1.weight", &w1),
        ("layer.2.weight", &w2),
        ("layer.3.weight", &w3),
    ] {
        assert_eq!(
            exported.get(name).expect(name).to_f32_vec().expect("f32"),
            *expected
        );
    }

    let mut reloaded = TensorStore::new();
    assert_eq!(
        reloaded
            .load_safetensors_path(&idx_path)
            .expect("reload updated checkpoint"),
        4
    );
    assert_eq!(
        reloaded
            .get("layer.0.weight")
            .expect("layer.0.weight")
            .to_f32_vec()
            .expect("f32"),
        w0
    );

    let _ = fs::remove_dir_all(&dir);
}

fn run_cli_capture(args: &[&str]) -> (bool, String, String) {
    let out = run_cli(args, None);
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

fn extract_float_attr(mlir: &str, key: &str) -> Option<f64> {
    let needle = format!("{key} = ");
    let start = mlir.find(&needle)? + needle.len();
    let rest = &mlir[start..];
    let end = rest.find([',', '}', ' ', '\n', '\r']).unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

#[test]
fn test_cli_opt_calibration_data_ptq_observers_and_smoothquant() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let dir = unique_tmp_path("ptq_calibration_e2e", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let mlir_src = r#"
module @ptq_cal {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = stablehlo.constant dense<[[1.0, 0.5, -0.5, 0.25],
                                   [0.25, -1.0, 0.5, 0.75],
                                   [-0.5, 0.75, 1.0, -0.25],
                                   [0.5, -0.25, 0.25, 1.0]]> : tensor<4x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let mlir_path = dir.join("model.mlir");
    fs::write(&mlir_path, mlir_src).expect("write mlir");

    let small_npy = dir.join("batch_small.npy");
    fs::write(
        &small_npy,
        make_npy_f32(
            &[2, 4],
            &[0.5, -0.5, 1.0, -1.0, 0.25, -0.25, 0.5, -0.5],
            false,
        ),
    )
    .expect("write small npy");

    let large_npy = dir.join("batch_large.npy");
    fs::write(
        &large_npy,
        make_npy_f32(
            &[2, 4],
            &[5.0, -5.0, 10.0, -10.0, 2.5, -2.5, 5.0, -5.0],
            false,
        ),
    )
    .expect("write large npy");

    // 1. Different calibration magnitudes produce different data-dependent lhs_scale values.
    let (ok_s, out_s, err_s) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        small_npy.to_str().expect("utf8"),
        "--passes=calibrate-quantize{bits=8,observer=minmax}",
    ]);
    assert!(ok_s, "small calibration failed: {err_s}");
    assert!(
        out_s.contains("calibration_observer = \"minmax\""),
        "{out_s}"
    );
    assert!(out_s.contains("calibration_samples = 1"), "{out_s}");
    let scale_small = extract_float_attr(&out_s, "lhs_scale").expect("small lhs_scale");

    let (ok_l, out_l, err_l) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        large_npy.to_str().expect("utf8"),
        "--passes=calibrate-quantize{bits=8,observer=minmax}",
    ]);
    assert!(ok_l, "large calibration failed: {err_l}");
    let scale_large = extract_float_attr(&out_l, "lhs_scale").expect("large lhs_scale");
    assert!(
        (scale_large / scale_small - 10.0).abs() < 1e-2,
        "expected ~10x lhs_scale ratio, got small={scale_small}, large={scale_large}"
    );

    // 2. Directory with .npy + .safetensors batches, percentile & entropy observers, determinism.
    let batch_dir = dir.join("batches");
    fs::create_dir_all(&batch_dir).expect("create batch dir");
    fs::write(
        batch_dir.join("00_batch.npy"),
        make_npy_f32(
            &[2, 4],
            &[1.0, -1.0, 0.5, -0.5, 0.75, -0.75, 0.25, 0.5],
            false,
        ),
    )
    .expect("write 00_batch.npy");
    let mut st = TensorStore::new();
    st.insert(TensorEntry::from_f32(
        "x",
        TensorType::new(vec![Dim::Static(2), Dim::Static(4)], DType::F32),
        vec![0.8, -0.8, 0.4, -0.4, 0.6, -0.6, 0.2, 50.0],
    ));
    st.save_safetensors_file(batch_dir.join("01_batch.safetensors"))
        .expect("write 01_batch.safetensors");

    let (ok_p1, out_p1, err_p1) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        batch_dir.to_str().expect("utf8"),
        "--passes=calibrate-quantize{bits=8,observer=percentile,percentile=90.0}",
    ]);
    assert!(ok_p1, "percentile calibration failed: {err_p1}");
    assert!(
        out_p1.contains("calibration_observer = \"percentile\""),
        "{out_p1}"
    );
    assert!(out_p1.contains("calibration_samples = 2"), "{out_p1}");

    let (ok_p2, out_p2, err_p2) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        batch_dir.to_str().expect("utf8"),
        "--passes=calibrate-quantize{bits=8,observer=percentile,percentile=90.0}",
    ]);
    assert!(ok_p2, "percentile repeat failed: {err_p2}");
    assert_eq!(out_p1, out_p2, "calibration output must be deterministic");

    let (ok_e, out_e, err_e) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        batch_dir.to_str().expect("utf8"),
        "--passes=quantize(scheme=w8a8,bits=8,observer=entropy)",
    ]);
    assert!(ok_e, "entropy calibration failed: {err_e}");
    assert!(
        out_e.contains("calibration_observer = \"entropy\""),
        "{out_e}"
    );
    assert!(out_e.contains("calibration_samples = 2"), "{out_e}");

    // 3. SmoothQuant with real calibration data produces data-dependent scaling and attributes.
    let (ok_sq1, out_sq1, err_sq1) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        small_npy.to_str().expect("utf8"),
        "--passes=smooth-quantize{bits=8,alpha=0.5,observer=minmax}",
    ]);
    assert!(ok_sq1, "smooth-quantize small failed: {err_sq1}");
    assert!(
        out_sq1.contains("castforge.calibration_observer = \"minmax\""),
        "{out_sq1}"
    );
    assert!(
        out_sq1.contains("castforge.calibration_samples = 1"),
        "{out_sq1}"
    );

    let (ok_sq2, out_sq2, err_sq2) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        large_npy.to_str().expect("utf8"),
        "--passes=smooth-quantize{bits=8,alpha=0.5,observer=minmax}",
    ]);
    assert!(ok_sq2, "smooth-quantize large failed: {err_sq2}");
    assert_ne!(
        out_sq1, out_sq2,
        "SmoothQuant output must reflect observed activation magnitudes"
    );

    // 4. Backward-compatible fallback without --calibration-data emits warning and succeeds,
    //    while `-q`/`--quiet` suppresses the fallback warning on stderr.
    let (ok_fb, out_fb, err_fb) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--passes=calibrate-quantize(bits=8,samples=4)",
    ]);
    assert!(ok_fb, "synthetic fallback failed: {err_fb}");
    assert!(
        err_fb.contains("synthetic"),
        "expected synthetic fallback warning on stderr, got: {err_fb}"
    );
    assert!(
        out_fb.contains("calibration_observer = \"synthetic\""),
        "{out_fb}"
    );

    for pass_spec in [
        "calibrate-quantize(bits=8,samples=4)",
        "smooth-quantize(bits=8,alpha=0.5)",
    ] {
        let (ok_q, _out_q, err_q) = run_cli_capture(&[
            "opt",
            mlir_path.to_str().expect("utf8"),
            "-q",
            &format!("--passes={pass_spec}"),
        ]);
        assert!(ok_q, "quiet fallback failed for {pass_spec}: {err_q}");
        assert!(
            !err_q.contains("[castforge:warn]"),
            "expected `-q` to suppress fallback warning for {pass_spec}, got: {err_q}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_opt_calibration_data_error_handling() {
    let dir = unique_tmp_path("ptq_calibration_err", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let mlir_src = r#"
module @ptq_err {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let mlir_path = dir.join("model.mlir");
    fs::write(&mlir_path, mlir_src).expect("write mlir");

    // 1. Missing path
    let missing_path = dir.join("does_not_exist.npy");
    let (ok, _, err) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        missing_path.to_str().expect("utf8"),
        "--passes=calibrate-quantize(bits=8)",
    ]);
    assert!(!ok, "expected failure on missing calibration path");
    assert!(
        err.contains("does not exist") || err.contains("unreadable"),
        "unexpected error: {err}"
    );

    // 2. Empty directory
    let empty_dir = dir.join("empty");
    fs::create_dir_all(&empty_dir).expect("create empty dir");
    let (ok, _, err) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        empty_dir.to_str().expect("utf8"),
        "--passes=calibrate-quantize(bits=8)",
    ]);
    assert!(!ok, "expected failure on empty calibration directory");
    assert!(
        err.contains("contains no .npy or .safetensors"),
        "unexpected error: {err}"
    );

    // 3. Mismatched tensor shape
    let bad_shape_npy = dir.join("bad_shape.npy");
    fs::write(&bad_shape_npy, make_npy_f32(&[3, 4], &[1.0; 12], false))
        .expect("write bad shape npy");
    let (ok, _, err) = run_cli_capture(&[
        "opt",
        mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        bad_shape_npy.to_str().expect("utf8"),
        "--passes=calibrate-quantize(bits=8)",
    ]);
    assert!(
        !ok,
        "expected failure on mismatched calibration tensor shape"
    );
    assert!(
        err.contains("mismatch"),
        "expected shape/element mismatch diagnostic, got: {err}"
    );

    // 4. Dynamic input shape diagnostic
    let dyn_mlir = r#"
module @ptq_dyn {
  func.func @main(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
    %w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<?x4xf32>, tensor<4x4xf32>) -> tensor<?x4xf32>
    func.return %y : tensor<?x4xf32>
  }
}
"#;
    let dyn_mlir_path = dir.join("dyn.mlir");
    fs::write(&dyn_mlir_path, dyn_mlir).expect("write dyn mlir");
    let good_npy = dir.join("good.npy");
    fs::write(&good_npy, make_npy_f32(&[2, 4], &[1.0; 8], false)).expect("write good npy");
    let (ok, _, err) = run_cli_capture(&[
        "opt",
        dyn_mlir_path.to_str().expect("utf8"),
        "--calibration-data",
        good_npy.to_str().expect("utf8"),
        "--passes=calibrate-quantize(bits=8)",
    ]);
    assert!(!ok, "expected failure on dynamic input shape");
    assert!(
        err.contains("dynamic input shapes"),
        "expected dynamic shape diagnostic, got: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_calibration_consumption_direct_pass_and_multifunc_metadata() {
    let dir = unique_tmp_path("ptq_cal_enforce", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let single_fn_mlir = r#"
module @single_fn {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = stablehlo.constant dense<[[1.0, -0.5, 0.25, 0.5],
                                   [-0.5, 1.0, 0.5, -0.25],
                                   [0.25, 0.5, 1.0, -0.5],
                                   [0.5, -0.25, 0.25, 1.0]]> : tensor<4x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let single_path = dir.join("single.mlir");
    fs::write(&single_path, single_fn_mlir).expect("write single.mlir");

    let multi_fn_mlir = r#"
module @multi_fn {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
  func.func @helper(%h: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %hw = stablehlo.constant dense<8.0> : tensor<4x4xf32>
    %hy = stablehlo.dot_general %h, %hw, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %hy : tensor<2x4xf32>
  }
}
"#;
    let multi_path = dir.join("multi.mlir");
    fs::write(&multi_path, multi_fn_mlir).expect("write multi.mlir");

    let batch1 = dir.join("batch1.npy");
    fs::write(
        &batch1,
        make_npy_f32(
            &[2, 4],
            &[4.0, -4.0, 2.0, -2.0, 1.0, -1.0, 0.5, -0.5],
            false,
        ),
    )
    .expect("write batch1.npy");
    let batch2 = dir.join("batch2.npy");
    fs::write(
        &batch2,
        make_npy_f32(
            &[2, 4],
            &[8.0, -8.0, 2.0, -2.0, 1.0, -1.0, 0.5, -0.5],
            false,
        ),
    )
    .expect("write batch2.npy");

    let single_s = single_path.to_str().expect("utf8");
    let multi_s = multi_path.to_str().expect("utf8");
    let b1_s = batch1.to_str().expect("utf8");
    let b2_s = batch2.to_str().expect("utf8");

    // 1. Unused --calibration-data on non-calibrating opt pipelines/schemes fails fast.
    for pipeline in ["O2", "quantize(scheme=int8)"] {
        let (ok, _out, err) =
            run_cli_capture(&["opt", single_s, "-p", pipeline, "--calibration-data", b1_s]);
        assert!(
            !ok,
            "expected failure for unused --calibration-data on {pipeline}"
        );
        assert!(
            err.contains("calibrate-quantize")
                && err.contains("smooth-quantize")
                && err.contains("w8a8")
                && err.contains("smoothquant"),
            "expected actionable calibrating passes/schemes in error for {pipeline}, got: {err}"
        );
    }

    // 2. Pass-local calibration_data with non-calibrating quantize scheme fails during parsing.
    let (ok_fp8, _out_fp8, err_fp8) = run_cli_capture(&[
        "opt",
        single_s,
        "-p",
        &format!("quantize(scheme=fp8,calibration_data={b1_s})"),
    ]);
    assert!(
        !ok_fp8,
        "expected failure for quantize(scheme=fp8,calibration_data=...)"
    );
    assert!(
        err_fp8.contains("calibration_data") && err_fp8.contains("fp8"),
        "unexpected error: {err_fp8}"
    );

    // 3. Direct pass --help documents --calibration-data <PATH>.
    let (ok_help, out_help, err_help) = run_cli_capture(&["calibrate-quantize", "--help"]);
    assert!(ok_help, "calibrate-quantize --help failed: {err_help}");
    assert!(
        out_help.contains("--calibration-data <PATH>"),
        "expected --calibration-data <PATH> in help output:\n{out_help}"
    );

    // 4. Direct pass invocations accept repeatable --calibration-data and stamp metadata.
    let (ok_dc, out_dc, err_dc) = run_cli_capture(&[
        "calibrate-quantize",
        single_s,
        "--calibration-data",
        b1_s,
        &format!("--calibration-data={b2_s}"),
    ]);
    assert!(ok_dc, "direct calibrate-quantize failed: {err_dc}");
    assert!(
        out_dc.contains("calibration_observer = \"minmax\""),
        "{out_dc}"
    );
    assert!(out_dc.contains("calibration_samples = 2"), "{out_dc}");

    let (ok_ds, out_ds, err_ds) =
        run_cli_capture(&["smooth-quantize", single_s, "--calibration-data", b1_s]);
    assert!(ok_ds, "direct smooth-quantize failed: {err_ds}");
    assert!(
        out_ds.contains("castforge.calibration_observer = \"minmax\""),
        "{out_ds}"
    );
    assert!(
        out_ds.contains("castforge.calibration_samples = 1"),
        "{out_ds}"
    );

    let (ok_dq, out_dq, err_dq) = run_cli_capture(&[
        "quantize",
        "scheme=w8a8",
        single_s,
        "--calibration-data",
        b1_s,
    ]);
    assert!(ok_dq, "direct quantize scheme=w8a8 failed: {err_dq}");
    assert!(
        out_dq.contains("calibration_observer = \"minmax\""),
        "{out_dq}"
    );

    let (ok_dce, _out_dce, err_dce) =
        run_cli_capture(&["dce", single_s, "--calibration-data", b1_s]);
    assert!(!ok_dce, "expected direct dce --calibration-data to fail");
    assert!(
        err_dce.contains("calibrate-quantize") && err_dce.contains("smooth-quantize"),
        "unexpected error for direct dce: {err_dce}"
    );

    // 5. Multi-function module: @main gets observed metadata, @helper gets unobserved_fallback
    //    with 0 samples, heuristic scale (8.0 / 127.0, not 1.0 / 127.0), and one stderr warning.
    let (ok_mc, out_mc, err_mc) =
        run_cli_capture(&["calibrate-quantize", multi_s, "--calibration-data", b1_s]);
    assert!(ok_mc, "multi-fn calibrate-quantize failed: {err_mc}");
    let (main_section, helper_section) = out_mc
        .split_once("func.func @helper")
        .expect("output must contain @helper");
    assert!(
        main_section.contains("calibration_observer = \"minmax\"")
            && main_section.contains("calibration_samples = 1"),
        "expected observed metadata on @main:\n{main_section}"
    );
    assert!(
        !main_section.contains("unobserved_fallback"),
        "unexpected unobserved_fallback on @main:\n{main_section}"
    );
    assert!(
        helper_section.contains("calibration_observer = \"unobserved_fallback\"")
            && helper_section.contains("calibration_samples = 0"),
        "expected unobserved_fallback + 0 samples on @helper:\n{helper_section}"
    );
    let helper_rhs_scale =
        extract_float_attr(helper_section, "rhs_scale").expect("helper rhs_scale");
    let expected_helper_rhs_scale = 8.0_f64 / 127.0_f64;
    assert!(
        (helper_rhs_scale - expected_helper_rhs_scale).abs() < 1e-4,
        "expected heuristic rhs_scale ~{expected_helper_rhs_scale} on @helper, \
         got {helper_rhs_scale}"
    );
    assert!(
        err_mc.contains("[castforge:warn]") && err_mc.contains("@helper"),
        "expected stderr warning naming @helper, got: {err_mc}"
    );
    assert_eq!(
        err_mc.matches("[castforge:warn]").count(),
        1,
        "expected exactly one warning on stderr, got: {err_mc}"
    );

    // Multi-function SmoothQuant also scopes observed metadata and warns once.
    let (ok_ms, out_ms, err_ms) =
        run_cli_capture(&["smooth-quantize", multi_s, "--calibration-data", b1_s]);
    assert!(ok_ms, "multi-fn smooth-quantize failed: {err_ms}");
    let (sq_main, sq_helper) = out_ms
        .split_once("func.func @helper")
        .expect("smooth-quantize output must contain @helper");
    assert!(
        sq_main.contains("castforge.calibration_observer = \"minmax\"")
            && sq_main.contains("castforge.calibration_samples = 1"),
        "expected observed metadata on @main in smooth-quantize:\n{sq_main}"
    );
    assert!(
        sq_helper.contains("castforge.calibration_observer = \"unobserved_fallback\"")
            && sq_helper.contains("castforge.calibration_samples = 0"),
        "expected unobserved_fallback + 0 samples on @helper in smooth-quantize:\n{sq_helper}"
    );
    assert!(
        err_ms.contains("[castforge:warn]") && err_ms.contains("@helper"),
        "expected smooth-quantize warning naming @helper, got: {err_ms}"
    );

    // --quiet suppresses the unobserved fallback warning for both passes.
    for pass_cmd in ["calibrate-quantize", "smooth-quantize"] {
        let (ok_q, _out_q, err_q) =
            run_cli_capture(&[pass_cmd, multi_s, "-q", "--calibration-data", b1_s]);
        assert!(ok_q, "quiet multi-fn {pass_cmd} failed: {err_q}");
        assert!(
            !err_q.contains("[castforge:warn]"),
            "expected `-q` to suppress unobserved fallback warning for {pass_cmd}, got: {err_q}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_global_color_quiet_and_verbose_flags() {
    let run_with_env = |args: &[&str], stdin_data: Option<&str>, envs: &[(&str, &str)]| -> Output {
        let mut cmd = Command::new(bin_path());
        cmd.args(args)
            .env_remove("NO_COLOR")
            .env_remove("CLICOLOR")
            .env_remove("CLICOLOR_FORCE")
            .env_remove("FORCE_COLOR");
        for (k, v) in envs {
            cmd.env(k, v);
        }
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
    };

    let bad_mlir = concat!(
        "module @bad {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %y = stablehlo.add %x, %x, bogus : tensor<4xf32>\n",
        "    return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let good_mlir = concat!(
        "module @ok {\n",
        "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %z = stablehlo.constant dense<0.0> : tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %z : tensor<4xf32>\n",
        "    return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );

    // 1. --color always overrides piped stderr and NO_COLOR=1 (both before and after subcommand).
    for argv in [
        vec!["--color", "always", "opt", "-"],
        vec!["opt", "-", "--color=always"],
        vec!["canonicalize", "-", "--color", "always"],
    ] {
        let out = run_with_env(&argv, Some(bad_mlir), &[("NO_COLOR", "1")]);
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("\x1b["),
            "expected ANSI color codes for {argv:?}, got:\n{stderr}"
        );
    }

    // 2. --color never overrides CLICOLOR_FORCE=1 and FORCE_COLOR=1.
    let never_out = run_with_env(
        &["opt", "-", "--color", "never"],
        Some(bad_mlir),
        &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")],
    );
    assert!(!never_out.status.success());
    let never_stderr = String::from_utf8_lossy(&never_out.stderr);
    assert!(
        !never_stderr.contains("\x1b["),
        "expected no ANSI codes for --color never, got:\n{never_stderr}"
    );

    // 3. Auto mode respects CLICOLOR_FORCE / FORCE_COLOR and treats empty NO_COLOR="" as unset.
    let force_out = run_with_env(
        &["opt", "-"],
        Some(bad_mlir),
        &[("NO_COLOR", ""), ("CLICOLOR_FORCE", "1")],
    );
    assert!(!force_out.status.success());
    assert!(
        String::from_utf8_lossy(&force_out.stderr).contains("\x1b["),
        "expected ANSI color with empty NO_COLOR and CLICOLOR_FORCE=1"
    );

    let no_color_out = run_with_env(
        &["opt", "-"],
        Some(bad_mlir),
        &[("NO_COLOR", "1"), ("CLICOLOR_FORCE", "1")],
    );
    assert!(!no_color_out.status.success());
    assert!(
        !String::from_utf8_lossy(&no_color_out.stderr).contains("\x1b["),
        "expected non-empty NO_COLOR=1 to disable color in auto mode"
    );

    // 4. Global -q suppresses status stderr on chain & codegen, but keeps explicit dumps/errors.
    let quiet_chain = run_with_env(
        &["-q", "chain", "-", "-s", "parse-mlir | print-mlir"],
        Some(good_mlir),
        &[],
    );
    assert!(quiet_chain.status.success());
    assert!(
        !String::from_utf8_lossy(&quiet_chain.stderr).contains("[castforge:chain]"),
        "expected -q to suppress [castforge:chain], got:\n{}",
        String::from_utf8_lossy(&quiet_chain.stderr)
    );

    let quiet_codegen = run_with_env(
        &["codegen", "-", "-t", "rust", "--quiet"],
        Some(good_mlir),
        &[],
    );
    assert!(quiet_codegen.status.success());
    assert!(
        !String::from_utf8_lossy(&quiet_codegen.stderr).contains("[castforge:codegen]"),
        "expected --quiet to suppress [castforge:codegen], got:\n{}",
        String::from_utf8_lossy(&quiet_codegen.stderr)
    );

    let quiet_explicit_dumps = run_with_env(
        &[
            "-q",
            "opt",
            "-",
            "-p",
            "dce",
            "--dump-pass-pipeline",
            "--pass-timing",
        ],
        Some(good_mlir),
        &[],
    );
    assert!(quiet_explicit_dumps.status.success());
    let dumps_stderr = String::from_utf8_lossy(&quiet_explicit_dumps.stderr);
    assert!(
        !dumps_stderr.contains("[castforge:pass]"),
        "expected -q to suppress pass stats:\n{dumps_stderr}"
    );
    assert!(
        dumps_stderr.contains("dce"),
        "expected --dump-pass-pipeline / --pass-timing to remain visible under -q:\n{dumps_stderr}"
    );

    // 5. Global -v emits [castforge:verbose] on stderr without polluting stdout.
    for argv in [
        vec!["-v", "opt", "-", "-p", "dce"],
        vec!["chain", "-", "-s", "parse-mlir | print-mlir", "--verbose"],
        vec!["canonicalize", "-", "-v"],
    ] {
        let out = run_with_env(&argv, Some(good_mlir), &[]);
        assert!(
            out.status.success(),
            "verbose {argv:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stderr.contains("[castforge:verbose]"),
            "expected [castforge:verbose] on stderr for {argv:?}, got:\n{stderr}"
        );
        assert!(
            !stdout.contains("[castforge:verbose]"),
            "verbose logs must not pollute stdout for {argv:?}"
        );
    }

    // 6. Conflicting -q and -v fails cleanly (same-level and split across subcommand).
    for argv in [vec!["-q", "-v", "opt", "-"], vec!["-q", "opt", "-", "-v"]] {
        let conflict = run_with_env(&argv, Some(good_mlir), &[]);
        assert!(
            !conflict.status.success(),
            "expected failure for conflicting {argv:?}"
        );
    }

    // 7. -q suppresses the autotune fallback [castforge:warn] warning during schedule resolution.
    let empty_records = std::env::temp_dir().join(format!(
        "castforge_cli_e2e_quiet_autotune_{}.jsonl",
        std::process::id()
    ));
    fs::write(&empty_records, "").expect("write empty tuning records");
    let empty_records_str = empty_records.to_string_lossy().into_owned();
    let normal_fallback = run_with_env(
        &[
            "codegen",
            "-",
            "-t",
            "rust",
            "--tuning-records",
            &empty_records_str,
            "--autotune",
        ],
        Some(good_mlir),
        &[],
    );
    assert!(
        normal_fallback.status.success(),
        "normal autotune fallback failed: {}",
        String::from_utf8_lossy(&normal_fallback.stderr)
    );
    assert!(
        String::from_utf8_lossy(&normal_fallback.stderr).contains("[castforge:warn]"),
        "expected [castforge:warn] without -q, got:\n{}",
        String::from_utf8_lossy(&normal_fallback.stderr)
    );
    let quiet_fallback = run_with_env(
        &[
            "-q",
            "codegen",
            "-",
            "-t",
            "rust",
            "--tuning-records",
            &empty_records_str,
            "--autotune",
        ],
        Some(good_mlir),
        &[],
    );
    assert!(
        quiet_fallback.status.success(),
        "quiet autotune fallback failed: {}",
        String::from_utf8_lossy(&quiet_fallback.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&quiet_fallback.stderr).contains("[castforge:warn]"),
        "expected -q to suppress [castforge:warn], got:\n{}",
        String::from_utf8_lossy(&quiet_fallback.stderr)
    );
    let _ = fs::remove_file(&empty_records);
}

#[test]
fn test_project_config_upward_discovery_priority_and_relative_paths() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let root = unique_tmp_path("proj_cfg_discover", "dir");
    let nested = root.join("packages").join("nested");
    let weights_dir = root.join("weights");
    fs::create_dir_all(&nested).expect("create nested dir");
    fs::create_dir_all(&weights_dir).expect("create weights dir");

    let mlir_path = root.join("model.mlir");
    fs::write(
        &mlir_path,
        concat!(
            "module @cfg_demo {\n",
            "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %w = stablehlo.constant dense_resource<__w0> : tensor<4xf32>\n",
            "    %dead = stablehlo.add %x, %x : tensor<4xf32>\n",
            "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write model.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "__w0",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![1.0, 2.0, 3.0, 4.0],
    ));
    let weights_file = weights_dir.join("model.safetensors");
    store
        .save_safetensors_file(&weights_file)
        .expect("save weights");

    // 1. pyproject.toml [tool.castforge] discovered from nested dir, with relative weights.
    fs::write(
        root.join("pyproject.toml"),
        concat!(
            "[project]\n",
            "name = \"demo\"\n\n",
            "[tool.castforge]\n",
            "passes = \"dce\"\n",
            "weights = \"weights/model.safetensors\"\n",
            "target = \"c\"\n",
            "arch = \"h100\"\n\n",
            "[tool.castforge.codegen]\n",
            "target = \"wgsl\"\n",
        ),
    )
    .expect("write pyproject.toml");

    // `opt` from nested dir discovers pyproject.toml and runs `dce`.
    let opt_out = Command::new(bin_path())
        .current_dir(&nested)
        .args(["opt", mlir_s])
        .output()
        .expect("run opt");
    assert!(
        opt_out.status.success(),
        "opt failed: {}",
        String::from_utf8_lossy(&opt_out.stderr)
    );
    let opt_stdout = String::from_utf8_lossy(&opt_out.stdout);
    assert!(
        !opt_stdout.contains("%dead"),
        "expected dce from pyproject.toml to remove %dead:\n{opt_stdout}"
    );

    // `run` from nested dir resolves relative `weights = "weights/model.safetensors"` against
    // `root` (the config file directory), producing `[1,1,1,1] + [1,2,3,4] = [2,3,4,5]`.
    let run_out = Command::new(bin_path())
        .current_dir(&nested)
        .args(["run", mlir_s, "--inputs", "1,1,1,1", "--json"])
        .output()
        .expect("run with relative weights");
    assert!(
        run_out.status.success(),
        "run with relative weights failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        run_stdout.contains("2.0") && run_stdout.contains("5.0"),
        "expected relative weights to be loaded from config dir:\n{run_stdout}"
    );

    // `codegen` from nested dir applies `target = "wgsl"`.
    let cg_py = Command::new(bin_path())
        .current_dir(&nested)
        .args(["codegen", mlir_s])
        .output()
        .expect("run codegen pyproject");
    assert!(
        cg_py.status.success(),
        "codegen failed: {}",
        String::from_utf8_lossy(&cg_py.stderr)
    );
    assert!(
        String::from_utf8_lossy(&cg_py.stdout).contains("@compute"),
        "expected WGSL output from pyproject.toml"
    );

    // `profile` from nested dir applies `arch = "h100"`.
    let prof_py = Command::new(bin_path())
        .current_dir(&nested)
        .args(["profile", mlir_s, "--json"])
        .output()
        .expect("run profile pyproject");
    assert!(
        prof_py.status.success(),
        "profile failed: {}",
        String::from_utf8_lossy(&prof_py.stderr)
    );
    let prof_json: serde_json::Value =
        serde_json::from_slice(&prof_py.stdout).expect("parse profile json");
    assert!(
        prof_json.get("optimized").is_some(),
        "expected passes from pyproject.toml to trigger baseline+optimized profile"
    );

    // Explicit `--config` resolves relative `cache_dir` against `root`, not `nested`.
    let explicit_py_cfg = root.join("explicit_cache.toml");
    fs::write(&explicit_py_cfg, "cache_dir = \".cf-cache-py\"\n").expect("write explicit cache");
    let cache_py = Command::new(bin_path())
        .current_dir(&nested)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .args([
            "--config",
            explicit_py_cfg.to_str().expect("explicit cfg utf8"),
            "cache",
            "dir",
        ])
        .output()
        .expect("run cache dir");
    assert!(
        cache_py.status.success(),
        "cache dir failed: {}",
        String::from_utf8_lossy(&cache_py.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&cache_py.stdout).trim(),
        root.join(".cf-cache-py").display().to_string()
    );

    // 2. `.castforge.toml` takes precedence over `pyproject.toml` in the same directory.
    fs::write(
        root.join(".castforge.toml"),
        "target = \"c\"\nweights = \"weights/model.safetensors\"\n",
    )
    .expect("write .castforge.toml");
    let cg_dot = Command::new(bin_path())
        .current_dir(&nested)
        .args(["codegen", mlir_s])
        .output()
        .expect("run codegen .castforge.toml");
    assert!(
        cg_dot.status.success(),
        "codegen .castforge.toml failed: {}",
        String::from_utf8_lossy(&cg_dot.stderr)
    );
    let cg_dot_out = String::from_utf8_lossy(&cg_dot.stdout);
    assert!(
        cg_dot_out.contains("#include") && !cg_dot_out.contains("@compute"),
        "expected C codegen from .castforge.toml:\n{cg_dot_out}"
    );

    // 3. `castforge.toml` takes precedence over `.castforge.toml` in the same directory.
    fs::write(
        root.join("castforge.toml"),
        "target = \"header\"\nweights = \"weights/model.safetensors\"\n",
    )
    .expect("write castforge.toml");
    let cg_plain = Command::new(bin_path())
        .current_dir(&nested)
        .args(["codegen", mlir_s])
        .output()
        .expect("run codegen castforge.toml");
    assert!(
        cg_plain.status.success(),
        "codegen castforge.toml failed: {}",
        String::from_utf8_lossy(&cg_plain.stderr)
    );
    assert!(
        String::from_utf8_lossy(&cg_plain.stdout).contains("#ifndef"),
        "expected C header from castforge.toml"
    );

    // 4. `--no-config` skips all config loading and restores built-in defaults (`rust`).
    let cg_no_cfg = Command::new(bin_path())
        .current_dir(&nested)
        .args([
            "codegen",
            mlir_s,
            "-w",
            weights_file.to_str().expect("weights utf8"),
            "--no-config",
        ])
        .output()
        .expect("run codegen --no-config");
    assert!(
        cg_no_cfg.status.success(),
        "codegen --no-config failed: {}",
        String::from_utf8_lossy(&cg_no_cfg.stderr)
    );
    assert!(
        String::from_utf8_lossy(&cg_no_cfg.stdout).contains("pub fn "),
        "expected default Rust output with --no-config"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_project_config_precedence_cli_env_subcommand_and_bench() {
    let root = unique_tmp_path("proj_cfg_prec", "dir");
    let nested = root.join("sub");
    fs::create_dir_all(&nested).expect("create sub dir");

    let mlir_path = root.join("add.mlir");
    fs::write(
        &mlir_path,
        concat!(
            "module @add_mod {\n",
            "  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %dead = stablehlo.add %a, %a : tensor<4xf32>\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write add.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    fs::write(
        root.join("castforge.toml"),
        concat!(
            "passes = \"dce\"\n",
            "target = \"c\"\n",
            "tolerance = 0.05\n\n",
            "[codegen]\n",
            "target = \"wgsl\"\n\n",
            "[bench]\n",
            "target = \"c\"\n",
            "tolerance = 0.02\n",
        ),
    )
    .expect("write castforge.toml");

    let explicit_cache_cfg = root.join("explicit_cache.toml");
    fs::write(&explicit_cache_cfg, "cache_dir = \".cfg-cache\"\n").expect("write explicit cache");
    let explicit_cache_cfg_s = explicit_cache_cfg.to_str().expect("explicit cache utf8");

    // 1. Subcommand table `[codegen]` beats top-level `target = "c"`.
    let cg_sub = Command::new(bin_path())
        .current_dir(&nested)
        .args(["codegen", mlir_s])
        .output()
        .expect("run codegen subcommand table");
    assert!(cg_sub.status.success());
    assert!(
        String::from_utf8_lossy(&cg_sub.stdout).contains("@compute"),
        "expected [codegen].target = wgsl to beat top-level target = c"
    );

    // 2. Explicit CLI `-t rust` (matching clap built-in default!) beats `[codegen].target`.
    let cg_cli = Command::new(bin_path())
        .current_dir(&nested)
        .args(["codegen", mlir_s, "-t", "rust"])
        .output()
        .expect("run codegen -t rust");
    assert!(cg_cli.status.success());
    assert!(
        String::from_utf8_lossy(&cg_cli.stdout).contains("pub fn "),
        "explicit `-t rust` must override [codegen].target = wgsl"
    );

    // 3. Env var `CASTFORGE_CACHE_DIR` beats explicit `--config` `cache_dir`;
    //    CLI `--cache-dir` beats env.
    let env_cache = root.join("env-cache");
    let cli_cache = root.join("cli-cache");
    let cache_explicit = Command::new(bin_path())
        .current_dir(&nested)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .args(["--config", explicit_cache_cfg_s, "cache", "dir"])
        .output()
        .expect("run cache dir with explicit config");
    assert!(cache_explicit.status.success());
    assert_eq!(
        String::from_utf8_lossy(&cache_explicit.stdout).trim(),
        root.join(".cfg-cache").display().to_string()
    );

    let cache_env = Command::new(bin_path())
        .current_dir(&nested)
        .env("CASTFORGE_CACHE_DIR", &env_cache)
        .env_remove("CASTFORGE_NO_CACHE")
        .args(["--config", explicit_cache_cfg_s, "cache", "dir"])
        .output()
        .expect("run cache dir with env");
    assert!(cache_env.status.success());
    assert_eq!(
        String::from_utf8_lossy(&cache_env.stdout).trim(),
        env_cache.display().to_string()
    );

    let cache_no_env = Command::new(bin_path())
        .current_dir(&nested)
        .env("CASTFORGE_NO_CACHE", "1")
        .env_remove("CASTFORGE_CACHE_DIR")
        .args(["--config", explicit_cache_cfg_s, "cache", "dir", "--json"])
        .output()
        .expect("run cache dir with CASTFORGE_NO_CACHE");
    assert!(cache_no_env.status.success());
    let cache_no_json: serde_json::Value =
        serde_json::from_slice(&cache_no_env.stdout).expect("parse cache json");
    assert_eq!(cache_no_json["configured"], serde_json::Value::Bool(false));

    let cache_cli = Command::new(bin_path())
        .current_dir(&nested)
        .env("CASTFORGE_CACHE_DIR", &env_cache)
        .env("CASTFORGE_NO_CACHE", "1")
        .args([
            "--config",
            explicit_cache_cfg_s,
            "cache",
            "dir",
            "--cache-dir",
            cli_cache.to_str().expect("cli_cache utf8"),
        ])
        .output()
        .expect("run cache dir with cli override");
    assert!(cache_cli.status.success());
    assert_eq!(
        String::from_utf8_lossy(&cache_cli.stdout).trim(),
        cli_cache.display().to_string()
    );

    // 4. `bench` from nested dir picks up `[bench].target = "c"` and `[bench].tolerance = 0.02`,
    //    and explicit `--tolerance 1e-3` (matching clap default) overrides `[bench].tolerance`.
    let bench_cfg = Command::new(bin_path())
        .current_dir(&nested)
        .args(["bench", mlir_s, "--warmup", "0", "--iters", "1", "--json"])
        .output()
        .expect("run bench with config");
    assert!(
        bench_cfg.status.success(),
        "bench with config failed: {}",
        String::from_utf8_lossy(&bench_cfg.stderr)
    );
    let bench_json: serde_json::Value =
        serde_json::from_slice(&bench_cfg.stdout).expect("parse bench json");
    assert_eq!(bench_json["target"].as_str(), Some("C"));

    let bench_cli_tol = Command::new(bin_path())
        .current_dir(&nested)
        .args([
            "bench",
            mlir_s,
            "--warmup",
            "0",
            "--iters",
            "1",
            "--tolerance",
            "1e-3",
            "--json",
        ])
        .output()
        .expect("run bench with explicit default tolerance");
    assert!(
        bench_cli_tol.status.success(),
        "bench with explicit tolerance failed: {}",
        String::from_utf8_lossy(&bench_cli_tol.stderr)
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_project_config_errors_and_legacy_opt_pipeline_compat() {
    let root = unique_tmp_path("proj_cfg_err", "dir");
    fs::create_dir_all(&root).expect("create root dir");

    let mlir_path = root.join("simple.mlir");
    fs::write(
        &mlir_path,
        concat!(
            "module @simple {\n",
            "  func.func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %dead = stablehlo.add %x, %x : tensor<2xf32>\n",
            "    func.return %x : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write simple.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    // 1. Unknown field fails fast naming file path and invalid key.
    let bad_cfg = root.join("bad_key.toml");
    fs::write(&bad_cfg, "unknown_knob = 123\n").expect("write bad_key.toml");
    let bad_out = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "--config",
            bad_cfg.to_str().expect("bad_cfg utf8"),
            "codegen",
            mlir_s,
        ])
        .output()
        .expect("run with unknown key");
    assert!(!bad_out.status.success());
    let bad_err = String::from_utf8_lossy(&bad_out.stderr);
    assert!(bad_err.contains("bad_key.toml"), "missing path: {bad_err}");
    assert!(bad_err.contains("unknown_knob"), "missing key: {bad_err}");

    // 2. Missing explicit `--config` path returns an error immediately.
    let missing_cfg = root.join("missing.toml");
    let miss_out = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "codegen",
            mlir_s,
            "--config",
            missing_cfg.to_str().expect("missing utf8"),
        ])
        .output()
        .expect("run with missing config");
    assert!(!miss_out.status.success());
    let miss_err = String::from_utf8_lossy(&miss_out.stderr);
    assert!(
        miss_err.contains("missing.toml"),
        "missing path: {miss_err}"
    );

    // 3. Combining `--config` and `--no-config` fails (even across subcommand boundary).
    let valid_cfg = root.join("castforge.toml");
    fs::write(&valid_cfg, "target = \"c\"\n").expect("write castforge.toml");
    let conflict_out = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "--config",
            valid_cfg.to_str().expect("valid utf8"),
            "codegen",
            mlir_s,
            "--no-config",
        ])
        .output()
        .expect("run with --config and --no-config");
    assert!(!conflict_out.status.success());
    let conflict_err = String::from_utf8_lossy(&conflict_out.stderr);
    assert!(
        conflict_err.contains("--no-config"),
        "expected --no-config conflict error: {conflict_err}"
    );

    // 4. Legacy `opt -c <pipeline.toml>` works even when `castforge.toml` exists in cwd.
    let pipeline_cfg = root.join("pipeline.toml");
    fs::write(
        &pipeline_cfg,
        "[settings]\nverify_after_each_pass = true\n\n[[pipeline]]\npass = \"dce\"\n",
    )
    .expect("write pipeline.toml");
    let legacy_out = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "opt",
            mlir_s,
            "-c",
            pipeline_cfg.to_str().expect("pipeline utf8"),
        ])
        .output()
        .expect("run legacy opt -c pipeline.toml");
    assert!(
        legacy_out.status.success(),
        "legacy opt -c failed: {}",
        String::from_utf8_lossy(&legacy_out.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&legacy_out.stdout).contains("%dead"),
        "expected legacy pipeline dce to run"
    );

    // 5. Global `--config castforge.toml opt <file> -p dce` works (CLI `-p` overrides config).
    let override_cfg = root.join("project_override.toml");
    fs::write(&override_cfg, "passes = \"canonicalize\"\n").expect("write project_override.toml");
    let opt_override = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "--config",
            override_cfg.to_str().expect("override utf8"),
            "opt",
            mlir_s,
            "-p",
            "dce",
        ])
        .output()
        .expect("run --config castforge.toml opt -p dce");
    assert!(
        opt_override.status.success(),
        "--config project.toml opt -p dce failed: {}",
        String::from_utf8_lossy(&opt_override.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&opt_override.stdout).contains("%dead"),
        "expected CLI -p dce to override project config"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_project_config_review_hardening_boundaries_scoping_direct_pass_and_st() {
    use castforge::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

    let root = unique_tmp_path("proj_cfg_review", "dir");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create root dir");

    let mlir_path = root.join("model.mlir");
    fs::write(
        &mlir_path,
        "module {\n\
         \x20 func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n\
         \x20   %dead = stablehlo.add %arg0, %arg0 : tensor<2xf32>\n\
         \x20   return %arg0 : tensor<2xf32>\n\
         \x20 }\n\
         }\n",
    )
    .expect("write model.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    // 1. Top-level `target = "cuda"` does not break `bench` (filtered to rust|c|wgsl), and
    //    `[run].threads = 4` is gated to `artifact.is_some()` so `run model.mlir` succeeds.
    fs::write(
        root.join("castforge.toml"),
        "target = \"cuda\"\npasses = \"dce\"\n\n[run]\nthreads = 4\n",
    )
    .expect("write castforge.toml");

    let run_out = Command::new(bin_path())
        .current_dir(&root)
        .args(["run", mlir_s, "--inputs", "1,2"])
        .output()
        .expect("run with [run].threads in config");
    assert!(
        run_out.status.success(),
        "run without --artifact should ignore [run].threads: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );

    let bench_out = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "bench",
            mlir_s,
            "--warmup",
            "0",
            "--iters",
            "1",
            "--skip-verify",
            "--json",
        ])
        .output()
        .expect("bench with top-level target = cuda");
    assert!(
        bench_out.status.success(),
        "bench should ignore non-JIT top-level target = cuda: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );

    // 2. `inspect` on `.st` skips project config `passes`/`weights` via `is_safetensors_path`.
    let st_path = root.join("weights.st");
    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "w",
        TensorType::new(vec![Dim::Static(2)], DType::F32),
        vec![1.0, 2.0],
    ));
    store
        .save_safetensors_file(&st_path)
        .expect("save weights.st");
    let inspect_st = Command::new(bin_path())
        .current_dir(&root)
        .args(["inspect", st_path.to_str().expect("st utf8"), "--json"])
        .output()
        .expect("inspect .st with project config passes");
    assert!(
        inspect_st.status.success(),
        "inspect on .st should not apply config passes: {}",
        String::from_utf8_lossy(&inspect_st.stderr)
    );

    // 3. `DirectPass` handles `--no-config` and `--config` placed after the pass name.
    let bad_dir = root.join("bad_direct");
    fs::create_dir_all(&bad_dir).expect("create bad_direct");
    fs::write(bad_dir.join("castforge.toml"), "target = [broken\n")
        .expect("write broken castforge.toml");

    let dp_no_cfg = Command::new(bin_path())
        .current_dir(&bad_dir)
        .args(["dce", mlir_s, "--no-config"])
        .output()
        .expect("run direct pass with --no-config");
    assert!(
        dp_no_cfg.status.success(),
        "direct pass --no-config should skip broken config: {}",
        String::from_utf8_lossy(&dp_no_cfg.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&dp_no_cfg.stdout).contains("%dead"),
        "expected direct pass dce to eliminate %dead"
    );

    let custom_cfg = root.join("direct_custom.toml");
    fs::write(&custom_cfg, "verify_shapes = true\n").expect("write direct_custom.toml");
    let dp_with_cfg = Command::new(bin_path())
        .current_dir(&bad_dir)
        .args([
            "dce",
            mlir_s,
            "--config",
            custom_cfg.to_str().expect("custom utf8"),
        ])
        .output()
        .expect("run direct pass with --config");
    assert!(
        dp_with_cfg.status.success(),
        "direct pass --config should load custom config: {}",
        String::from_utf8_lossy(&dp_with_cfg.stderr)
    );

    let dp_conflict = Command::new(bin_path())
        .current_dir(&bad_dir)
        .args([
            "--config",
            custom_cfg.to_str().expect("custom utf8"),
            "dce",
            mlir_s,
            "--no-config",
        ])
        .output()
        .expect("run direct pass with conflicting --config and --no-config");
    assert!(!dp_conflict.status.success());
    let dp_conflict_err = String::from_utf8_lossy(&dp_conflict.stderr);
    assert!(
        dp_conflict_err.contains("--no-config"),
        "expected conflict error for direct pass: {dp_conflict_err}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_cli_six_core_commands_load_external_models_and_reject_split_input() {
    use castforge::ir::{
        DType, Dim, TensorEntry, TensorStore, TensorType, export_gguf_file,
        export_onnx_binary_file, parse_mlir,
    };

    let dir =
        std::env::temp_dir().join(format!("castforge_cli_e2e_load_any_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");

    let mlir_src = r#"module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.constant dense_resource<w_bias> : tensor<4xf32>
    %1 = stablehlo.constant dense_resource<w_scale> : tensor<4xf32>
    %2 = stablehlo.multiply %arg0, %1 : tensor<4xf32>
    %3 = stablehlo.add %2, %0 : tensor<4xf32>
    return %3 : tensor<4xf32>
  }
}
"#;
    let mut base_mod = parse_mlir(mlir_src).expect("parse mlir");
    base_mod.tensor_store.insert(TensorEntry::from_f32(
        "w_bias",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![10.0, 20.0, 30.0, 40.0],
    ));
    base_mod.tensor_store.insert(TensorEntry::from_f32(
        "w_scale",
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![2.0, 2.0, 2.0, 2.0],
    ));

    // Prepare `.onnx`, `.gguf`, `.safetensors`, `.st`, override weights, and HF directory.
    let onnx_path = dir.join("model.onnx");
    export_onnx_binary_file(&base_mod, &onnx_path).expect("export onnx");

    let gguf_path = dir.join("model.gguf");
    export_gguf_file(&base_mod, &gguf_path).expect("export gguf");

    let safetensors_path = dir.join("weights.safetensors");
    base_mod
        .tensor_store
        .save_safetensors_file(&safetensors_path)
        .expect("save safetensors");

    let st_path = dir.join("weights.st");
    base_mod
        .tensor_store
        .save_safetensors_file(&st_path)
        .expect("save .st");

    let hf_dir = dir.join("hf_tiny");
    fs::create_dir_all(&hf_dir).expect("create hf dir");
    fs::write(
        hf_dir.join("config.json"),
        r#"{
  "model_type": "llama",
  "hidden_size": 4,
  "intermediate_size": 4,
  "num_hidden_layers": 1,
  "num_attention_heads": 1,
  "num_key_value_heads": 1,
  "vocab_size": 8
}"#,
    )
    .expect("write config.json");
    let mut hf_store = TensorStore::new();
    for name in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ] {
        hf_store.insert(TensorEntry::from_f32(
            name,
            TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32),
            vec![0.1; 16],
        ));
    }
    hf_store
        .save_safetensors_file(hf_dir.join("model.safetensors"))
        .expect("write hf weights");

    let onnx_s = onnx_path.to_str().expect("onnx utf8");
    let gguf_s = gguf_path.to_str().expect("gguf utf8");
    let safetensors_s = safetensors_path.to_str().expect("safetensors utf8");
    let st_s = st_path.to_str().expect("st utf8");
    let hf_s = hf_dir.to_str().expect("hf utf8");

    // 1. `opt` on `.onnx`, `.gguf`, `.safetensors`, `.st`, and HF directory.
    let opt_saved = dir.join("opt_saved.safetensors");
    let opt_saved_s = opt_saved.to_str().expect("opt_saved utf8");
    let opt_onnx = run_cli(
        &[
            "opt",
            onnx_s,
            "-p",
            "canonicalize",
            "--save-weights",
            opt_saved_s,
        ],
        None,
    );
    assert!(
        opt_onnx.status.success(),
        "opt .onnx failed: {}",
        String::from_utf8_lossy(&opt_onnx.stderr)
    );
    assert!(String::from_utf8_lossy(&opt_onnx.stdout).contains("func.func"));
    let mut saved_store = TensorStore::new();
    let saved_count = saved_store
        .load_safetensors_path(&opt_saved)
        .expect("reload opt_saved.safetensors");
    assert_eq!(
        saved_count, 2,
        "opt --save-weights should save both ONNX weights"
    );
    let bias_key = saved_store
        .iter()
        .find_map(|(k, v)| {
            (v.to_f32_vec().ok() == Some(vec![10.0, 20.0, 30.0, 40.0])).then(|| k.to_string())
        })
        .expect("find imported bias tensor key");

    let mut override_store = TensorStore::new();
    override_store.insert(TensorEntry::from_f32(
        &bias_key,
        TensorType::new(vec![Dim::Static(4)], DType::F32),
        vec![100.0, 200.0, 300.0, 400.0],
    ));
    let override_path = dir.join("override.safetensors");
    override_store
        .save_safetensors_file(&override_path)
        .expect("save override weights");
    let override_s = override_path.to_str().expect("override utf8");

    for (label, path_s) in [
        ("gguf", gguf_s),
        ("safetensors", safetensors_s),
        ("st", st_s),
        ("hf_dir", hf_s),
    ] {
        let out = run_cli(&["opt", path_s, "-p", "canonicalize"], None);
        assert!(
            out.status.success(),
            "opt {label} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("module"));
    }

    // 2. `run` on `.onnx` with embedded weights, plus `--weights` overlay preserving other
    // embedded tensors.
    let run_onnx = run_cli(&["run", onnx_s, "--inputs", "1,2,3,4", "--json"], None);
    assert!(
        run_onnx.status.success(),
        "run .onnx failed: {}",
        String::from_utf8_lossy(&run_onnx.stderr)
    );
    let run_json: serde_json::Value =
        serde_json::from_slice(&run_onnx.stdout).expect("parse run .onnx json");
    assert_eq!(
        run_json["outputs"],
        serde_json::json!([[12.0, 24.0, 36.0, 48.0]])
    );

    let run_override = run_cli(
        &[
            "run", onnx_s, "-w", override_s, "--inputs", "1,2,3,4", "--json",
        ],
        None,
    );
    assert!(
        run_override.status.success(),
        "run .onnx with --weights overlay failed: {}",
        String::from_utf8_lossy(&run_override.stderr)
    );
    let override_json: serde_json::Value =
        serde_json::from_slice(&run_override.stdout).expect("parse run overlay json");
    // `w_bias` is overridden (100..400) while embedded `w_scale` (2.0) is preserved.
    assert_eq!(
        override_json["outputs"],
        serde_json::json!([[102.0, 204.0, 306.0, 408.0]])
    );

    // 3. `codegen` on `.onnx`
    let codegen_onnx = run_cli(&["codegen", onnx_s, "-t", "rust"], None);
    assert!(
        codegen_onnx.status.success(),
        "codegen .onnx failed: {}",
        String::from_utf8_lossy(&codegen_onnx.stderr)
    );
    assert!(String::from_utf8_lossy(&codegen_onnx.stdout).contains("pub fn "));

    // 4. `bench` on `.onnx`
    let bench_onnx = run_cli(
        &[
            "bench",
            onnx_s,
            "-t",
            "rust",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--no-cache",
            "--json",
        ],
        None,
    );
    assert!(
        bench_onnx.status.success(),
        "bench .onnx failed: {}",
        String::from_utf8_lossy(&bench_onnx.stderr)
    );
    let bench_json: serde_json::Value =
        serde_json::from_slice(&bench_onnx.stdout).expect("parse bench .onnx json");
    assert_eq!(bench_json["numerics_verified"], serde_json::json!(true));

    // 5. `profile` on `.onnx`, `.gguf`, `.st`, and HF directory
    for (label, path_s) in [
        ("onnx", onnx_s),
        ("gguf", gguf_s),
        ("st", st_s),
        ("hf_dir", hf_s),
    ] {
        let prof = run_cli(&["profile", path_s, "--json"], None);
        assert!(
            prof.status.success(),
            "profile {label} failed: {}",
            String::from_utf8_lossy(&prof.stderr)
        );
        let _: serde_json::Value =
            serde_json::from_slice(&prof.stdout).expect("parse profile json");
    }

    // 6. `autotune` on `.onnx` and HF directory
    for (label, path_s) in [("onnx", onnx_s), ("hf_dir", hf_s)] {
        let tune = run_cli(&["autotune", path_s, "--top-k", "1", "--json"], None);
        assert!(
            tune.status.success(),
            "autotune {label} failed: {}",
            String::from_utf8_lossy(&tune.stderr)
        );
        let _: serde_json::Value =
            serde_json::from_slice(&tune.stdout).expect("parse autotune json");
    }

    // 7. Stdin MLIR (`-`) continues to work for `opt` and `run`.
    let stdin_mlir = r#"module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"#;
    let opt_stdin = run_cli(&["opt", "-", "-p", "canonicalize"], Some(stdin_mlir));
    assert!(
        opt_stdin.status.success(),
        "opt stdin failed: {}",
        String::from_utf8_lossy(&opt_stdin.stderr)
    );
    let run_stdin = run_cli(
        &["run", "-", "--inputs", "1,2,3,4", "--json"],
        Some(stdin_mlir),
    );
    assert!(
        run_stdin.status.success(),
        "run stdin failed: {}",
        String::from_utf8_lossy(&run_stdin.stderr)
    );

    // 8. `--split-input-file` and `--verify-diagnostics` reject external model paths cleanly.
    let split_opt_onnx = run_cli(&["opt", onnx_s, "--split-input-file"], None);
    assert!(!split_opt_onnx.status.success());
    let split_opt_onnx_err = String::from_utf8_lossy(&split_opt_onnx.stderr);
    assert!(
        split_opt_onnx_err.contains("--split-input-file")
            && split_opt_onnx_err.contains("UTF-8 MLIR text"),
        "unexpected error: {split_opt_onnx_err}"
    );

    let split_opt_hf = run_cli(&["opt", hf_s, "--split-input-file"], None);
    assert!(!split_opt_hf.status.success());
    let split_opt_hf_err = String::from_utf8_lossy(&split_opt_hf.stderr);
    assert!(
        split_opt_hf_err.contains("--split-input-file")
            && !split_opt_hf_err.contains("Is a directory"),
        "unexpected error for HF dir: {split_opt_hf_err}"
    );

    let diag_opt_onnx = run_cli(&["opt", onnx_s, "--verify-diagnostics"], None);
    assert!(!diag_opt_onnx.status.success());
    let diag_opt_onnx_err = String::from_utf8_lossy(&diag_opt_onnx.stderr);
    assert!(
        diag_opt_onnx_err.contains("--verify-diagnostics")
            && diag_opt_onnx_err.contains("UTF-8 MLIR text"),
        "unexpected error: {diag_opt_onnx_err}"
    );

    let split_run_st = run_cli(&["run", st_s, "--split-input-file"], None);
    assert!(!split_run_st.status.success());
    let split_run_st_err = String::from_utf8_lossy(&split_run_st.stderr);
    assert!(
        split_run_st_err.contains("--split-input-file")
            && split_run_st_err.contains("UTF-8 MLIR text"),
        "unexpected error: {split_run_st_err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_export_gguf_imatrix_supports_gguf_dat_json_and_validates_errors() {
    use castforge::ir::{
        DType, Dim, GgmlType, TensorBacking, TensorEntry, TensorStore, TensorType,
        import_gguf_bytes,
    };

    let dir = unique_tmp_path("cli_gguf_imatrix", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let mut w_vals = vec![0.0f32; 512];
    let mut im_weights = vec![1.0f32; 256];
    for r in 0..2 {
        for (c, im_w) in im_weights.iter_mut().enumerate() {
            let idx = r * 256 + c;
            let phase = ((idx as f32) * 0.37).sin();
            if c % 16 == 0 {
                w_vals[idx] = if (c / 16) % 2 == 0 { 12.5 } else { -11.75 };
                *im_w = 0.01;
            } else if c % 16 < 4 {
                w_vals[idx] = 0.85 * phase + 0.31;
                *im_w = 500.0;
            } else {
                w_vals[idx] = 1.4 * phase - 0.2;
                *im_w = 1.0;
            }
        }
    }

    let mut store = TensorStore::new();
    for name in ["blk.0.attn_q.weight", "output.weight"] {
        store.insert(TensorEntry::from_f32(
            name.to_string(),
            TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
            w_vals.clone(),
        ));
    }
    let st_path = dir.join("model.safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("save safetensors");
    let st_s = st_path.to_str().expect("st utf8");

    // 1. Build a .json imatrix (both tensors matched).
    let json_im_path = dir.join("model.imatrix.json");
    let json_payload = serde_json::json!({
        "entries": {
            "blk.0.attn_q.weight": {
                "values": im_weights.iter().map(|&v| v * 2.0).collect::<Vec<f32>>(),
                "ncall": 2
            },
            "output.weight": {
                "values": im_weights.iter().map(|&v| v * 2.0).collect::<Vec<f32>>(),
                "ncall": 2
            }
        }
    });
    fs::write(
        &json_im_path,
        serde_json::to_vec(&json_payload).expect("serialize json"),
    )
    .expect("write json imatrix");

    // 2. Build a legacy .dat imatrix (partial: only blk.0.attn_q.weight).
    let dat_im_path = dir.join("model.imatrix.dat");
    let mut dat_bytes = Vec::new();
    dat_bytes.extend_from_slice(&1i32.to_le_bytes());
    let q_name = b"blk.0.attn_q.weight";
    dat_bytes.extend_from_slice(&(q_name.len() as i32).to_le_bytes());
    dat_bytes.extend_from_slice(q_name);
    dat_bytes.extend_from_slice(&2i32.to_le_bytes());
    dat_bytes.extend_from_slice(&(im_weights.len() as i32).to_le_bytes());
    for &v in &im_weights {
        dat_bytes.extend_from_slice(&(v * 2.0).to_le_bytes());
    }
    fs::write(&dat_im_path, &dat_bytes).expect("write dat imatrix");

    // 3. Build a llama.cpp .gguf imatrix (both tensors).
    let gguf_im_path = dir.join("model.imatrix.gguf");
    let mut im_store = TensorStore::new();
    for name in ["blk.0.attn_q.weight", "output.weight"] {
        im_store.insert(TensorEntry::from_f32(
            format!("{name}.in_sum2"),
            TensorType::new(vec![Dim::Static(256)], DType::F32),
            im_weights.iter().map(|&v| v * 4.0).collect(),
        ));
        im_store.insert(TensorEntry::from_f32(
            format!("{name}.counts"),
            TensorType::new(vec![Dim::Static(1)], DType::F32),
            vec![4.0],
        ));
    }
    let mut im_mod = castforge::ir::Module::new(Some("imatrix".to_string()));
    im_mod.tensor_store = im_store;
    castforge::ir::export_gguf_file(&im_mod, &gguf_im_path).expect("write gguf imatrix");

    // Baseline unweighted export.
    let out_unw = dir.join("unweighted.gguf");
    let res_unw = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "-o",
            out_unw.to_str().expect("unw utf8"),
        ],
        None,
    );
    assert!(res_unw.status.success());

    // All three formats succeed; .gguf and .json (identical normalized weights) match bit-for-bit.
    let out_gguf = dir.join("with_gguf.gguf");
    let res_gguf = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--imatrix",
            gguf_im_path.to_str().expect("gguf im utf8"),
            "-o",
            out_gguf.to_str().expect("out gguf utf8"),
        ],
        None,
    );
    assert!(
        res_gguf.status.success(),
        "export --imatrix .gguf failed: {}",
        String::from_utf8_lossy(&res_gguf.stderr)
    );
    let stderr_gguf = String::from_utf8_lossy(&res_gguf.stderr);
    assert!(
        stderr_gguf.contains("imatrix matched 2/2 K-quant tensor(s)"),
        "expected matched summary on stderr, got:\n{stderr_gguf}"
    );

    let out_json = dir.join("with_json.gguf");
    let res_json = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--imatrix",
            json_im_path.to_str().expect("json im utf8"),
            "-o",
            out_json.to_str().expect("out json utf8"),
        ],
        None,
    );
    assert!(
        res_json.status.success(),
        "export --imatrix .json failed: {}",
        String::from_utf8_lossy(&res_json.stderr)
    );
    assert_eq!(
        fs::read(&out_gguf).expect("read out_gguf"),
        fs::read(&out_json).expect("read out_json"),
        ".gguf and .json imatrix with identical weights should produce identical GGUF bytes"
    );

    // Partial .dat imatrix succeeds and warns about the unmatched output.weight tensor.
    let out_dat = dir.join("with_dat.gguf");
    let res_dat = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--imatrix",
            dat_im_path.to_str().expect("dat im utf8"),
            "-o",
            out_dat.to_str().expect("out dat utf8"),
        ],
        None,
    );
    assert!(
        res_dat.status.success(),
        "export --imatrix .dat failed: {}",
        String::from_utf8_lossy(&res_dat.stderr)
    );
    let stderr_dat = String::from_utf8_lossy(&res_dat.stderr);
    assert!(
        stderr_dat.contains("imatrix matched 1/2 K-quant tensor(s)")
            && stderr_dat.contains("1 unweighted fallback(s)")
            && stderr_dat.contains("output.weight (missing imatrix entry)"),
        "expected partial imatrix warning, got:\n{stderr_dat}"
    );
    let imp_dat = import_gguf_bytes(&fs::read(&out_dat).expect("read dat out")).expect("import");
    assert!(matches!(
        imp_dat
            .tensor_store
            .get("blk.0.attn_q.weight")
            .expect("q")
            .backing,
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q4_K,
            ..
        }
    ));

    // Reject --imatrix on non-GGUF export format.
    let out_st = dir.join("reject.safetensors");
    let res_non_gguf = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "safetensors",
            "--imatrix",
            json_im_path.to_str().expect("json im utf8"),
            "-o",
            out_st.to_str().expect("st out utf8"),
        ],
        None,
    );
    assert!(!res_non_gguf.status.success());
    let stderr_non_gguf = String::from_utf8_lossy(&res_non_gguf.stderr);
    assert!(
        stderr_non_gguf.contains("--imatrix") && stderr_non_gguf.contains("gguf"),
        "expected --imatrix non-gguf error, got:\n{stderr_non_gguf}"
    );

    // Reject corrupted imatrix file before writing output.
    let bad_im_path = dir.join("corrupt.dat");
    fs::write(&bad_im_path, [1u8, 0, 0, 0, 9, 0]).expect("write corrupt dat");
    let out_fail = dir.join("never_written.gguf");
    let res_bad = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--imatrix",
            bad_im_path.to_str().expect("bad im utf8"),
            "-o",
            out_fail.to_str().expect("fail out utf8"),
        ],
        None,
    );
    assert!(!res_bad.status.success());
    assert!(
        !out_fail.exists(),
        "output file must not be written when imatrix is invalid"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_gguf_imatrix_fail_fast_override_warnings_and_chain_parity() {
    use castforge::ir::{
        DType, Dim, GgmlType, TensorBacking, TensorEntry, TensorStore, TensorType,
    };

    let dir = unique_tmp_path("cli_gguf_imatrix_warn_chain", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    // Build a 2-tensor SafeTensors model with K-quant-aligned shapes.
    let mut store = TensorStore::new();
    let q_vals: Vec<f32> = (0..512).map(|i| ((i % 29) as f32 - 14.0) * 0.125).collect();
    let v_vals: Vec<f32> = (0..512).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
    store.insert(TensorEntry {
        name: "blk.0.attn_q.weight".to_string(),
        ty: TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
        backing: TensorBacking::F32Data(q_vals),
    });
    store.insert(TensorEntry {
        name: "blk.0.attn_v.weight".to_string(),
        ty: TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
        backing: TensorBacking::F32Data(v_vals),
    });
    let st_path = dir.join("model.safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("write model safetensors");
    let st_s = st_path.to_str().expect("st utf8");

    // Write a valid JSON imatrix matching both tensors.
    let im_path = dir.join("calib.imatrix.json");
    let im_weights: Vec<f32> = (0..256).map(|i| 1.0 + (i % 16) as f32).collect();
    let im_json = serde_json::json!({
        "blk.0.attn_q.weight": im_weights,
        "blk.0.attn_v.weight": im_weights,
    });
    fs::write(
        &im_path,
        serde_json::to_vec(&im_json).expect("serialize imatrix"),
    )
    .expect("write imatrix");
    let im_s = im_path.to_str().expect("im utf8");

    // 1. Fail-fast static rejection before loading nonexistent imatrix file.
    let missing_im = dir.join("does_not_exist.imatrix.gguf");
    let missing_im_s = missing_im.to_str().expect("missing im utf8");
    let out_reject = dir.join("reject.gguf");
    let out_reject_s = out_reject.to_str().expect("reject out utf8");

    for extra_args in [&[][..], &["--gguf-type", "q4_0"][..]] {
        let mut args = vec![
            "export",
            st_s,
            "--format",
            "gguf",
            "--imatrix",
            missing_im_s,
            "-o",
            out_reject_s,
        ];
        args.extend_from_slice(extra_args);
        let res = run_cli(&args, None);
        assert!(
            !res.status.success(),
            "expected failure for args {extra_args:?}"
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains("--imatrix")
                && stderr.contains("Q4_K")
                && !stderr.contains("does_not_exist"),
            "expected fail-fast K-quant error before file load, got:\n{stderr}"
        );
        assert!(!out_reject.exists());
    }

    // 2. Override K-quant opt-in (--gguf-type q4_0 + --gguf-tensor-type '.*attn_v.*=q6_k').
    let out_optin = dir.join("optin.gguf");
    let res_optin = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_0",
            "--gguf-tensor-type",
            ".*attn_v.*=q6_k",
            "--imatrix",
            im_s,
            "-o",
            out_optin.to_str().expect("optin utf8"),
        ],
        None,
    );
    assert!(
        res_optin.status.success(),
        "override K-quant opt-in failed: {}",
        String::from_utf8_lossy(&res_optin.stderr)
    );
    let imp_optin = castforge::ir::import_gguf_bytes(&fs::read(&out_optin).expect("read optin"))
        .expect("import optin");
    assert!(matches!(
        imp_optin
            .tensor_store
            .get("blk.0.attn_v.weight")
            .expect("v")
            .backing,
        TensorBacking::QuantizedBlocks {
            ggml_type: GgmlType::Q6_K,
            ..
        }
    ));

    // 3. Unmatched --gguf-tensor-type emits [castforge:warn] (and -q suppresses it).
    let out_unmatched = dir.join("unmatched.gguf");
    let res_unmatched = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--gguf-tensor-type",
            ".*ffn_gat_inp.*=f32",
            "-o",
            out_unmatched.to_str().expect("unmatched utf8"),
        ],
        None,
    );
    assert!(res_unmatched.status.success());
    let stderr_unmatched = String::from_utf8_lossy(&res_unmatched.stderr);
    assert!(
        stderr_unmatched.contains("[castforge:warn]")
            && stderr_unmatched.contains(".*ffn_gat_inp.*"),
        "expected unmatched override warning, got:\n{stderr_unmatched}"
    );

    let res_unmatched_q = run_cli(
        &[
            "-q",
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--gguf-tensor-type",
            ".*ffn_gat_inp.*=f32",
            "-o",
            out_unmatched.to_str().expect("unmatched utf8"),
        ],
        None,
    );
    assert!(res_unmatched_q.status.success());
    assert!(
        !String::from_utf8_lossy(&res_unmatched_q.stderr).contains("[castforge:warn]"),
        "expected -q to suppress [castforge:warn]"
    );

    // 4. Runtime zero-K-quant fallback emits [castforge:warn] instead of neutral 0/0 note.
    let mut low_rank_store = TensorStore::new();
    low_rank_store.insert(TensorEntry {
        name: "blk.0.attn_norm.weight".to_string(),
        ty: TensorType::new(vec![Dim::Static(256)], DType::F32),
        backing: TensorBacking::F32Data(vec![1.0f32; 256]),
    });
    let lr_st_path = dir.join("low_rank.safetensors");
    low_rank_store
        .save_safetensors_file(&lr_st_path)
        .expect("write low_rank safetensors");
    let out_lr = dir.join("low_rank.gguf");
    let res_lr = run_cli(
        &[
            "export",
            lr_st_path.to_str().expect("lr st utf8"),
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--imatrix",
            im_s,
            "-o",
            out_lr.to_str().expect("lr out utf8"),
        ],
        None,
    );
    assert!(res_lr.status.success());
    let stderr_lr = String::from_utf8_lossy(&res_lr.stderr);
    assert!(
        stderr_lr.contains("[castforge:warn]")
            && stderr_lr.contains("zero K-quant")
            && !stderr_lr.contains("0/0 K-quant tensor(s)"),
        "expected [castforge:warn] for zero K-quant imatrix, got:\n{stderr_lr}"
    );

    // 5. castforge chain export-gguf(type=q4_k_m,imatrix=...) matches export byte-for-byte
    //    and surfaces unmatched override warnings.
    let out_export = dir.join("export_q4km.gguf");
    let res_export = run_cli(
        &[
            "export",
            st_s,
            "--format",
            "gguf",
            "--gguf-type",
            "q4_k_m",
            "--imatrix",
            im_s,
            "-o",
            out_export.to_str().expect("export out utf8"),
        ],
        None,
    );
    assert!(
        res_export.status.success(),
        "export q4_k_m failed: {}",
        String::from_utf8_lossy(&res_export.stderr)
    );

    let out_chain = dir.join("chain_q4km.gguf");
    let chain_spec = format!(
        "import-safetensors | export-gguf(type=q4_k_m,imatrix={im_s},tensor_type=.*typo.*=f32)"
    );
    let res_chain = run_cli(
        &[
            "chain",
            st_s,
            "-s",
            &chain_spec,
            "-o",
            out_chain.to_str().expect("chain out utf8"),
        ],
        None,
    );
    assert!(
        res_chain.status.success(),
        "chain export-gguf failed: {}",
        String::from_utf8_lossy(&res_chain.stderr)
    );
    let stderr_chain = String::from_utf8_lossy(&res_chain.stderr);
    assert!(
        stderr_chain.contains("[castforge:warn]") && stderr_chain.contains(".*typo.*"),
        "expected chain export-gguf unmatched override warning, got:\n{stderr_chain}"
    );
    assert_eq!(
        fs::read(&out_export).expect("read export bytes"),
        fs::read(&out_chain).expect("read chain bytes"),
        "chain export-gguf with imatrix must match export byte-for-byte"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_opt_quantize_filter_flags_override_and_warnings() {
    let dir = unique_tmp_path("quantize_filter_cli_e2e", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let mlir_src = r#"
module @cli_qfilter {
  func.func @main(
      %x: tensor<2x4xf32>,
      %img: tensor<1x2x2x2xf32>) -> (tensor<2x4xf32>, tensor<1x2x2x2xf32>) {
    %decoder_0_w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %lm_head = stablehlo.constant dense<2.0> : tensor<4x4xf32>
    %w_conv = stablehlo.constant dense<0.5> : tensor<2x2x1x1xf32>
    %h = stablehlo.dot_general %x, %decoder_0_w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %y = stablehlo.dot_general %h, %lm_head, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %c = stablehlo.convolution %img, %w_conv
      {window_strides = [1, 1], padding = [[0, 0], [0, 0]]}
      : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x2xf32>
    func.return %y, %c : tensor<2x4xf32>, tensor<1x2x2x2xf32>
  }
}
"#;
    let mlir_path = dir.join("model.mlir");
    fs::write(&mlir_path, mlir_src).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("utf8");

    // 1. CLI --quantize-exclude-nodes and --quantize-op-types propagate to scheduled passes.
    let (ok, out, err) = run_cli_capture(&[
        "opt",
        mlir_s,
        "--quantize-exclude-nodes",
        "lm_head",
        "--quantize-op-types",
        "stablehlo.dot_general",
        "--passes=quantize-weights",
    ]);
    assert!(ok, "cli quantize-weights failed: {err}");
    assert_eq!(
        out.matches("stablehlo.uniform_dequantize").count(),
        1,
        "only decoder_0_w should be quantized: {out}"
    );
    assert!(
        !err.contains("[castforge:warn]"),
        "matched patterns must not warn: {err}"
    );

    // 2. Pass-local exclude_nodes overrides CLI default.
    let (ok2, out2, err2) = run_cli_capture(&[
        "opt",
        mlir_s,
        "--quantize-exclude-nodes",
        "lm_head;w_conv",
        "--passes=quantize-weights(exclude_nodes=decoder_0_w)",
    ]);
    assert!(ok2, "cli override failed: {err2}");
    assert_eq!(
        out2.matches("stablehlo.uniform_dequantize").count(),
        2,
        "pass-local exclude_nodes should override CLI list: {out2}"
    );

    // 3. Unmatched pattern emits non-fatal stderr warning unless --quiet is set.
    let (ok3, _out3, err3) = run_cli_capture(&[
        "opt",
        mlir_s,
        "--quantize-exclude-nodes",
        "does_not_exist*",
        "--passes=quantize-weights",
    ]);
    assert!(ok3, "unmatched filter must be non-fatal: {err3}");
    assert!(
        err3.contains("[castforge:warn]") && err3.contains("does_not_exist*"),
        "expected unmatched pattern warning on stderr: {err3}"
    );

    let (ok4, _out4, err4) = run_cli_capture(&[
        "opt",
        "--quiet",
        mlir_s,
        "--quantize-exclude-nodes",
        "does_not_exist*",
        "--passes=quantize-weights",
    ]);
    assert!(ok4, "quiet unmatched filter failed: {err4}");
    assert!(
        !err4.contains("[castforge:warn]"),
        "--quiet must suppress unmatched filter warning: {err4}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_quiet_suppresses_pass_reduce_disk_cache_c_composites_and_autotune_warnings() {
    let dir = unique_tmp_path("quiet_all_sinks", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");

    let mlir = concat!(
        "module @quiet_probe {\n",
        "  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %z = stablehlo.add %x, %y : tensor<4xf32>\n",
        "    func.return %z : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let mlir_path = dir.join("model.mlir");
    fs::write(&mlir_path, mlir).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("utf8 mlir path");

    // 1. PassManager call sites outside `opt` (inspect, viz, codegen, diff) inherit `-q`.
    let inspect_noisy = run_cli(&["inspect", mlir_s, "-p", "calibrate-quantize"], None);
    assert!(
        inspect_noisy.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect_noisy.stderr)
    );
    assert!(
        String::from_utf8_lossy(&inspect_noisy.stderr).contains("[castforge:warn]"),
        "expected calibrate-quantize warning without -q, got:\n{}",
        String::from_utf8_lossy(&inspect_noisy.stderr)
    );

    for args in [
        vec!["-q", "inspect", mlir_s, "-p", "calibrate-quantize"],
        vec!["-q", "viz", mlir_s, "-p", "calibrate-quantize"],
        vec![
            "-q",
            "codegen",
            mlir_s,
            "-t",
            "rust",
            "-p",
            "calibrate-quantize",
        ],
        vec!["-q", "diff", mlir_s, "-p", "calibrate-quantize"],
    ] {
        let out = run_cli(&args, None);
        assert!(
            out.status.success(),
            "quiet command {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("[castforge:warn]"),
            "expected -q to suppress pass warnings for {args:?}, got:\n{stderr}"
        );
    }

    // 2. Commands::Reduce suppresses `[castforge:reduce]` progress lines under `-q`.
    #[cfg(unix)]
    {
        let reduce_noisy = run_cli(&["reduce", mlir_s, "--test", "true"], None);
        assert!(
            reduce_noisy.status.success(),
            "reduce failed: {}",
            String::from_utf8_lossy(&reduce_noisy.stderr)
        );
        assert!(
            String::from_utf8_lossy(&reduce_noisy.stderr).contains("[castforge:reduce]"),
            "expected [castforge:reduce] without -q, got:\n{}",
            String::from_utf8_lossy(&reduce_noisy.stderr)
        );

        let reduce_quiet = run_cli(&["-q", "reduce", mlir_s, "--test", "true"], None);
        assert!(
            reduce_quiet.status.success(),
            "quiet reduce failed: {}",
            String::from_utf8_lossy(&reduce_quiet.stderr)
        );
        let reduce_q_err = String::from_utf8_lossy(&reduce_quiet.stderr);
        assert!(
            !reduce_q_err.contains("[castforge:reduce]"),
            "expected -q to suppress [castforge:reduce], got:\n{reduce_q_err}"
        );
        assert!(
            String::from_utf8_lossy(&reduce_quiet.stdout).contains("func.func"),
            "expected reduced MLIR on stdout even under -q"
        );
    }

    // 3. disk_cache (`CASTFORGE_CACHE_MAX_BYTES`) and c_composites corrupt-cache warnings.
    #[cfg(unix)]
    {
        let cache_dir = dir.join("native_cache");
        let cache_s = cache_dir.to_str().expect("utf8 cache dir");
        let out_so = dir.join("libquiet.so");
        let out_so_s = out_so.to_str().expect("utf8 out so");

        let bin = env!("CARGO_BIN_EXE_castforge");
        let bad_max_noisy = Command::new(bin)
            .args([
                "codegen",
                mlir_s,
                "-t",
                "lib",
                "-o",
                out_so_s,
                "--cache-dir",
                cache_s,
            ])
            .env("CASTFORGE_CACHE_MAX_BYTES", "not-a-valid-size")
            .output()
            .expect("run castforge codegen with invalid CASTFORGE_CACHE_MAX_BYTES");
        assert!(
            bad_max_noisy.status.success(),
            "codegen -t lib failed: {}",
            String::from_utf8_lossy(&bad_max_noisy.stderr)
        );
        assert!(
            String::from_utf8_lossy(&bad_max_noisy.stderr)
                .contains("warning: ignoring invalid CASTFORGE_CACHE_MAX_BYTES"),
            "expected disk_cache warning without -q, got:\n{}",
            String::from_utf8_lossy(&bad_max_noisy.stderr)
        );

        // Corrupt the cached .so artifact to trigger c_composites integrity warning.
        let cached_so = fs::read_dir(&cache_dir)
            .expect("read cache dir")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some("so"))
            .expect("cached .so file");
        fs::write(&cached_so, b"corrupted-native-artifact").expect("corrupt cached .so");

        let corrupt_so_noisy = run_cli(
            &[
                "codegen",
                mlir_s,
                "-t",
                "lib",
                "-o",
                out_so_s,
                "--cache-dir",
                cache_s,
            ],
            None,
        );
        assert!(
            corrupt_so_noisy.status.success(),
            "codegen recompile failed: {}",
            String::from_utf8_lossy(&corrupt_so_noisy.stderr)
        );
        assert!(
            String::from_utf8_lossy(&corrupt_so_noisy.stderr)
                .contains("warning: cached native artifact"),
            "expected c_composites cache eviction warning without -q, got:\n{}",
            String::from_utf8_lossy(&corrupt_so_noisy.stderr)
        );

        // Corrupt again and verify `-q` suppresses both disk_cache and c_composites warnings.
        fs::write(&cached_so, b"corrupted-native-artifact-2").expect("corrupt cached .so again");
        let corrupt_so_quiet = Command::new(bin)
            .args([
                "-q",
                "codegen",
                mlir_s,
                "-t",
                "lib",
                "-o",
                out_so_s,
                "--cache-dir",
                cache_s,
            ])
            .env("CASTFORGE_CACHE_MAX_BYTES", "not-a-valid-size")
            .output()
            .expect("run quiet castforge codegen with invalid CASTFORGE_CACHE_MAX_BYTES");
        assert!(
            corrupt_so_quiet.status.success(),
            "quiet codegen recompile failed: {}",
            String::from_utf8_lossy(&corrupt_so_quiet.stderr)
        );
        let q_err = String::from_utf8_lossy(&corrupt_so_quiet.stderr);
        assert!(
            !q_err.contains("warning: ignoring invalid CASTFORGE_CACHE_MAX_BYTES")
                && !q_err.contains("warning: cached native artifact"),
            "expected -q to suppress disk_cache and c_composites warnings, got:\n{q_err}"
        );

        // 4. autotune/bench corrupt cached JIT binary integrity warning.
        let bench_cache = dir.join("bench_cache");
        let bench_cache_s = bench_cache.to_str().expect("utf8 bench cache dir");
        let bench_warm = run_cli(
            &[
                "-q",
                "bench",
                mlir_s,
                "-t",
                "c",
                "--cache-dir",
                bench_cache_s,
                "--warmup",
                "1",
                "--iters",
                "1",
                "--skip-verify",
            ],
            None,
        );
        assert!(
            bench_warm.status.success(),
            "bench warm failed: {}",
            String::from_utf8_lossy(&bench_warm.stderr)
        );

        let cached_bench = fs::read_dir(&bench_cache)
            .expect("read bench cache dir")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some("bench"))
            .expect("cached .bench file");
        fs::write(&cached_bench, b"corrupted-bench-binary").expect("corrupt cached .bench");

        let bench_noisy = run_cli(
            &[
                "bench",
                mlir_s,
                "-t",
                "c",
                "--cache-dir",
                bench_cache_s,
                "--warmup",
                "1",
                "--iters",
                "1",
                "--skip-verify",
            ],
            None,
        );
        assert!(
            bench_noisy.status.success(),
            "bench noisy recompile failed: {}",
            String::from_utf8_lossy(&bench_noisy.stderr)
        );
        assert!(
            String::from_utf8_lossy(&bench_noisy.stderr)
                .contains("warning: cached JIT benchmark binary"),
            "expected autotune cache eviction warning without -q, got:\n{}",
            String::from_utf8_lossy(&bench_noisy.stderr)
        );

        fs::write(&cached_bench, b"corrupted-bench-binary-2").expect("corrupt cached .bench again");
        let bench_quiet = run_cli(
            &[
                "-q",
                "bench",
                mlir_s,
                "-t",
                "c",
                "--cache-dir",
                bench_cache_s,
                "--warmup",
                "1",
                "--iters",
                "1",
                "--skip-verify",
            ],
            None,
        );
        assert!(
            bench_quiet.status.success(),
            "bench quiet recompile failed: {}",
            String::from_utf8_lossy(&bench_quiet.stderr)
        );
        let bench_q_err = String::from_utf8_lossy(&bench_quiet.stderr);
        assert!(
            !bench_q_err.contains("warning: cached JIT benchmark binary"),
            "expected -q to suppress autotune cache eviction warning, got:\n{bench_q_err}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_discovered_config_rejects_cache_dir_across_subcommands_and_allows_explicit() {
    let root = unique_tmp_path("disc_cache_dir_sec", "dir");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create root dir");

    let mlir_path = root.join("model.mlir");
    fs::write(
        &mlir_path,
        concat!(
            "module @m {\n",
            "  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write model.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");
    let lib_out = root.join("out.so");
    let lib_out_s = lib_out.to_str().expect("lib_out utf8");

    // 1. Auto-discovered `castforge.toml` with top-level `cache_dir` is rejected across
    //    `bench`, `autotune --bench-jit`, `codegen -t lib`, and `cache dir`.
    let cfg_path = root.join("castforge.toml");
    let untrusted_cache = root.join(".cf-cache");
    fs::write(&cfg_path, "cache_dir = \"./.cf-cache\"\n").expect("write castforge.toml");

    let commands: [&[&str]; 4] = [
        &[
            "bench",
            mlir_s,
            "--warmup",
            "0",
            "--iters",
            "1",
            "--skip-verify",
        ],
        &["autotune", mlir_s, "--bench-jit"],
        &["codegen", mlir_s, "-t", "lib", "-o", lib_out_s],
        &["cache", "dir"],
    ];
    for args in commands {
        let out = Command::new(bin_path())
            .current_dir(&root)
            .env_remove("CASTFORGE_CACHE_DIR")
            .env_remove("CASTFORGE_NO_CACHE")
            .args(args)
            .output()
            .expect("run subcommand with untrusted castforge.toml");
        assert!(
            !out.status.success(),
            "expected failure for `{args:?}`, got stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("cache_dir"),
            "missing key in stderr: {stderr}"
        );
        assert!(
            stderr.contains("--cache-dir")
                && stderr.contains("CASTFORGE_CACHE_DIR")
                && stderr.contains("--config"),
            "missing actionable guidance in stderr: {stderr}"
        );
        assert!(
            !untrusted_cache.exists(),
            "must never create or touch untrusted cache_dir for `{args:?}`"
        );
    }

    // 2. Subcommand-level `cache_dir` in `.castforge.toml` and `pyproject.toml` is also rejected.
    fs::remove_file(&cfg_path).expect("remove castforge.toml");
    for (filename, body, expected_key) in [
        (
            ".castforge.toml",
            "[bench]\ncache_dir = \"./.cf-cache\"\n",
            "bench.cache_dir",
        ),
        (
            ".castforge.toml",
            "[codegen]\ncache_dir = \"./.cf-cache\"\n",
            "codegen.cache_dir",
        ),
        (
            ".castforge.toml",
            "[autotune]\ncache_dir = \"./.cf-cache\"\n",
            "autotune.cache_dir",
        ),
        (
            "pyproject.toml",
            "[tool.castforge]\ncache_dir = \"./.cf-cache\"\n",
            "cache_dir",
        ),
        (
            "pyproject.toml",
            "[tool.castforge.bench]\ncache_dir = \"./.cf-cache\"\n",
            "bench.cache_dir",
        ),
    ] {
        let p = root.join(filename);
        fs::write(&p, body).expect("write config");
        let out = Command::new(bin_path())
            .current_dir(&root)
            .env_remove("CASTFORGE_CACHE_DIR")
            .env_remove("CASTFORGE_NO_CACHE")
            .args(["cache", "dir"])
            .output()
            .expect("run cache dir");
        assert!(
            !out.status.success(),
            "expected failure for {filename} ({expected_key})"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_key),
            "expected `{expected_key}` in stderr for {filename}: {stderr}"
        );
        assert!(!untrusted_cache.exists(), "must not create cache_dir");

        // 3. Explicit `--config <PATH>` honors `cache_dir` for the same file.
        if expected_key == "cache_dir" {
            let explicit_out = Command::new(bin_path())
                .current_dir(&root)
                .env_remove("CASTFORGE_CACHE_DIR")
                .env_remove("CASTFORGE_NO_CACHE")
                .args(["--config", p.to_str().expect("cfg utf8"), "cache", "dir"])
                .output()
                .expect("run cache dir with explicit --config");
            assert!(
                explicit_out.status.success(),
                "explicit --config failed for {filename}: {}",
                String::from_utf8_lossy(&explicit_out.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&explicit_out.stdout).trim(),
                root.join("./.cf-cache").display().to_string()
            );
        }

        // 4. `--no-config` skips auto-discovery and succeeds using the default cache.
        let no_cfg_out = Command::new(bin_path())
            .current_dir(&root)
            .env_remove("CASTFORGE_CACHE_DIR")
            .env_remove("CASTFORGE_NO_CACHE")
            .args(["--no-config", "cache", "dir"])
            .output()
            .expect("run cache dir with --no-config");
        assert!(
            no_cfg_out.status.success(),
            "--no-config failed for {filename}: {}",
            String::from_utf8_lossy(&no_cfg_out.stderr)
        );
        assert!(
            !String::from_utf8_lossy(&no_cfg_out.stdout).contains(".cf-cache"),
            "--no-config must not use discovered cache_dir"
        );

        fs::remove_file(&p).expect("remove config");
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_project_config_codegen_parallel_false_overrides_config_threads() {
    let root = unique_tmp_path("proj_cfg_par_threads", "dir");
    fs::create_dir_all(&root).expect("create root dir");

    let mlir_path = root.join("add.mlir");
    fs::write(
        &mlir_path,
        concat!(
            "module @add_mod {\n",
            "  func.func @forward(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xf32> {\n",
            "    %c = stablehlo.add %a, %b : tensor<16xf32>\n",
            "    func.return %c : tensor<16xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write add.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    fs::write(
        root.join("castforge.toml"),
        "target = \"c\"\nthreads = 8\n\n[codegen]\nthreads = 8\n",
    )
    .expect("write castforge.toml");

    // 1. `--parallel=false` without CLI `--threads` suppresses config threads and succeeds.
    let seq_out = Command::new(bin_path())
        .current_dir(&root)
        .args(["codegen", "--parallel=false", mlir_s])
        .output()
        .expect("run codegen --parallel=false");
    assert!(
        seq_out.status.success(),
        "codegen --parallel=false with config threads=8 failed: {}",
        String::from_utf8_lossy(&seq_out.stderr)
    );
    let seq_stdout = String::from_utf8_lossy(&seq_out.stdout);
    assert!(
        !seq_stdout.contains("#pragma omp parallel"),
        "expected sequential code without OpenMP pragma:\n{seq_stdout}"
    );

    // 2. Explicit CLI `--parallel=false --threads 8` still fails with conflict error.
    let conflict = Command::new(bin_path())
        .current_dir(&root)
        .args(["codegen", "--parallel=false", "--threads", "8", mlir_s])
        .output()
        .expect("run codegen --parallel=false --threads 8");
    assert!(!conflict.status.success());
    let conflict_err = String::from_utf8_lossy(&conflict.stderr);
    assert!(
        conflict_err.contains("Conflicting flags") && conflict_err.contains("--parallel=false"),
        "expected conflict error: {conflict_err}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_project_config_verify_shapes_false_and_bare_flag_across_commands() {
    let root = unique_tmp_path("proj_cfg_vshapes", "dir");
    fs::create_dir_all(&root).expect("create root dir");

    // Valid SSA syntax that passes structural verification, but fails StableHLO shape inference.
    let bad_shape_path = root.join("bad_shape.mlir");
    fs::write(
        &bad_shape_path,
        concat!(
            "module @bad_shape {\n",
            "  func.func @main(%lo: tensor<4xf32>, %x: tensor<4xf32>, %hi: tensor<4xf32>)\n",
            "      -> tensor<8xf32> {\n",
            "    %y = \"stablehlo.clamp\"(%lo, %x, %hi)\n",
            "      : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<8xf32>\n",
            "    func.return %y : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write bad_shape.mlir");
    let bad_s = bad_shape_path.to_str().expect("bad utf8");

    let valid_path = root.join("valid.mlir");
    fs::write(
        &valid_path,
        concat!(
            "module @valid {\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.add %x, %x : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write valid.mlir");
    let valid_s = valid_path.to_str().expect("valid utf8");

    fs::write(root.join("castforge.toml"), "verify_shapes = true\n").expect("write castforge.toml");

    // 1. `opt`: config verify_shapes=true fails; `--verify-shapes=false` succeeds; bare
    //    `--verify-shapes valid.mlir` keeps `valid.mlir` as positional input.
    let opt_fail = Command::new(bin_path())
        .current_dir(&root)
        .args(["opt", "-p", "dce", bad_s])
        .output()
        .expect("run opt with config verify_shapes=true");
    assert!(!opt_fail.status.success());

    let opt_ok = Command::new(bin_path())
        .current_dir(&root)
        .args(["opt", "-p", "dce", "--verify-shapes=false", bad_s])
        .output()
        .expect("run opt --verify-shapes=false");
    assert!(
        opt_ok.status.success(),
        "opt --verify-shapes=false failed: {}",
        String::from_utf8_lossy(&opt_ok.stderr)
    );

    let opt_bare = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "opt",
            "--no-config",
            "-p",
            "dce",
            "--verify-shapes",
            valid_s,
        ])
        .output()
        .expect("run opt --verify-shapes valid.mlir");
    assert!(
        opt_bare.status.success(),
        "opt --verify-shapes valid.mlir failed: {}",
        String::from_utf8_lossy(&opt_bare.stderr)
    );

    // 2. `parse`: config verify_shapes=true fails; `--verify-shapes=false` succeeds; bare works.
    let parse_fail = Command::new(bin_path())
        .current_dir(&root)
        .args(["parse", bad_s])
        .output()
        .expect("run parse with config verify_shapes=true");
    assert!(!parse_fail.status.success());

    let parse_ok = Command::new(bin_path())
        .current_dir(&root)
        .args(["parse", "--verify-shapes=false", bad_s])
        .output()
        .expect("run parse --verify-shapes=false");
    assert!(
        parse_ok.status.success(),
        "parse --verify-shapes=false failed: {}",
        String::from_utf8_lossy(&parse_ok.stderr)
    );

    let parse_bare = Command::new(bin_path())
        .current_dir(&root)
        .args(["parse", "--no-config", "--verify-shapes", valid_s])
        .output()
        .expect("run parse --verify-shapes valid.mlir");
    assert!(
        parse_bare.status.success(),
        "parse --verify-shapes valid.mlir failed: {}",
        String::from_utf8_lossy(&parse_bare.stderr)
    );

    // 3. `DirectPass` (`dce`): config verify_shapes=true fails; `--verify-shapes=false` succeeds.
    let dp_fail = Command::new(bin_path())
        .current_dir(&root)
        .args(["dce", bad_s])
        .output()
        .expect("run dce with config verify_shapes=true");
    assert!(!dp_fail.status.success());

    let dp_ok = Command::new(bin_path())
        .current_dir(&root)
        .args(["dce", "--verify-shapes=false", bad_s])
        .output()
        .expect("run dce --verify-shapes=false");
    assert!(
        dp_ok.status.success(),
        "dce --verify-shapes=false failed: {}",
        String::from_utf8_lossy(&dp_ok.stderr)
    );

    let dp_bare = Command::new(bin_path())
        .current_dir(&root)
        .args(["dce", "--no-config", "--verify-shapes", valid_s])
        .output()
        .expect("run dce --verify-shapes valid.mlir");
    assert!(
        dp_bare.status.success(),
        "dce --verify-shapes valid.mlir failed: {}",
        String::from_utf8_lossy(&dp_bare.stderr)
    );

    // 4. `reduce`: `--verify-shapes=false` overrides config `verify_shapes = true`, and
    //    `[reduce] verify_shapes = false` also overrides top-level `verify_shapes = true`.
    let reduce_ok = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "reduce",
            "--verify-shapes=false",
            "--max-steps",
            "1",
            "--test",
            "true",
            bad_s,
        ])
        .output()
        .expect("run reduce --verify-shapes=false");
    assert!(
        reduce_ok.status.success(),
        "reduce --verify-shapes=false failed: {}",
        String::from_utf8_lossy(&reduce_ok.stderr)
    );

    let reduce_bare = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "reduce",
            "--no-config",
            "--max-steps",
            "1",
            "--test",
            "true",
            "--verify-shapes",
            valid_s,
        ])
        .output()
        .expect("run reduce --verify-shapes valid.mlir");
    assert!(
        reduce_bare.status.success(),
        "reduce --verify-shapes valid.mlir failed: {}",
        String::from_utf8_lossy(&reduce_bare.stderr)
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_project_config_new_subcommand_tables_and_empty_passes_clear() {
    let root = unique_tmp_path("proj_cfg_subtables", "dir");
    fs::create_dir_all(&root).expect("create root dir");

    let mlir_path = root.join("dead.mlir");
    fs::write(
        &mlir_path,
        concat!(
            "module @dead_mod {\n",
            "  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %dead = stablehlo.add %a, %a : tensor<4xf32>\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        ),
    )
    .expect("write dead.mlir");
    let mlir_s = mlir_path.to_str().expect("mlir utf8");

    fs::write(
        root.join("castforge.toml"),
        concat!(
            "passes = \"dce\"\n",
            "tolerance = 0.05\n\n",
            "[export]\n",
            "passes = \"\"\n\n",
            "[import]\n",
            "passes = \"\"\n\n",
            "[inspect]\n",
            "passes = \"\"\n\n",
            "[diff]\n",
            "passes = \"dce\"\n\n",
            "[link]\n",
            "passes = \"\"\n\n",
            "[chain]\n\n",
            "[reduce]\n",
            "verify_shapes = false\n",
        ),
    )
    .expect("write castforge.toml");

    // 1. `[export] passes = ""` clears top-level `passes = "dce"`, preserving `%dead` in export.
    let bc_path = root.join("exported.mlirbc");
    let bc_s = bc_path.to_str().expect("bc utf8");
    let exp_out = Command::new(bin_path())
        .current_dir(&root)
        .args(["export", mlir_s, "-o", bc_s])
        .output()
        .expect("run export with [export] passes = \"\"");
    assert!(
        exp_out.status.success(),
        "export failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );

    // 2. `[import] passes = ""` also preserves `%dead` when importing `.mlirbc`.
    let imp_out = Command::new(bin_path())
        .current_dir(&root)
        .args(["import", bc_s])
        .output()
        .expect("run import with [import] passes = \"\"");
    assert!(
        imp_out.status.success(),
        "import failed: {}",
        String::from_utf8_lossy(&imp_out.stderr)
    );
    let imp_stdout = String::from_utf8_lossy(&imp_out.stdout);
    assert_eq!(
        imp_stdout.matches("stablehlo.add").count(),
        2,
        "expected both stablehlo.add ops preserved when [export]/[import] clear passes:\n\
         {imp_stdout}"
    );

    // 3. `[inspect] passes = ""` preserves both ops in inspection report.
    let insp_out = Command::new(bin_path())
        .current_dir(&root)
        .args(["inspect", mlir_s, "--json"])
        .output()
        .expect("run inspect with [inspect] passes = \"\"");
    assert!(
        insp_out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&insp_out.stderr)
    );
    let insp_json: serde_json::Value =
        serde_json::from_slice(&insp_out.stdout).expect("parse inspect json");
    assert_eq!(
        insp_json["total_ops"].as_u64(),
        Some(2),
        "expected 2 stablehlo.add ops preserved when [inspect] clears passes: {insp_json}"
    );

    // 4. `castforge run -p ""` clears top-level `passes = "dce"` and skips pass verification
    //    and tolerance inheritance.
    let run_clear = Command::new(bin_path())
        .current_dir(&root)
        .args([
            "run",
            mlir_s,
            "-p",
            "",
            "--inputs",
            "1,2,3,4;5,6,7,8",
            "--json",
        ])
        .output()
        .expect("run with -p \"\"");
    assert!(
        run_clear.status.success(),
        "run -p \"\" failed: {}",
        String::from_utf8_lossy(&run_clear.stderr)
    );
    let run_json: serde_json::Value =
        serde_json::from_slice(&run_clear.stdout).expect("parse run json");
    assert!(
        run_json.get("verification").is_none() && run_json.get("tolerance").is_none(),
        "expected run -p \"\" to skip pass execution and tolerance inheritance: {run_json}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_non_serving_subcommands_parse_castforge_toml_with_serve_table() {
    let root = std::env::temp_dir().join(format!(
        "castforge_cli_serve_table_non_serving_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let nested = root.join("nested");
    fs::create_dir_all(&nested).expect("create nested dir");

    let mlir_path = root.join("simple.mlir");
    fs::write(
        &mlir_path,
        r#"
module @serve_cfg_coexist {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %dead = stablehlo.add %x, %y : tensor<4xf32>
    %out = stablehlo.add %x, %y : tensor<4xf32>
    return %out : tensor<4xf32>
  }
}
"#,
    )
    .expect("write simple.mlir");

    fs::write(
        root.join("castforge.toml"),
        r#"
passes = "dce"
threads = 2

[serve]
model_repository = "models/repo"
model_control_mode = "poll"
repository_poll_secs = 10
model_version_policy = "latest:2"
exit_on_error = true
host = "127.0.0.1"
port = 8090
workers = 4
max_body_bytes = 2097152
keep_alive_timeout_secs = 15
max_keep_alive_requests = 500
cors_allow_origin = "https://example.com"
api_key_file = "secrets/keys.txt"
metrics = true
metrics_port = 9091
metrics_address = "127.0.0.1"
access_log = true
log_format = "json"
access_log_health = false
"#,
    )
    .expect("write castforge.toml with [serve]");

    let out = Command::new(bin_path())
        .current_dir(&nested)
        .args(["opt", mlir_path.to_str().expect("utf8 path")])
        .output()
        .expect("run castforge opt in repo with [serve]");
    assert!(
        out.status.success(),
        "castforge opt must succeed when castforge.toml defines [serve]: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("stablehlo.add"),
        "expected valid optimized MLIR output:\n{stdout}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_cli_quantize_filter_fail_fast_direct_pass_parity_and_quiet() {
    let dir = unique_tmp_path("quantize_filter_parity", "dir");
    fs::create_dir_all(&dir).expect("create temp dir");
    let mlir_src = r#"
module @cli_quantize_parity {
  func.func @main(
      %x: tensor<2x4xf32>,
      %img: tensor<1x2x2x2xf32>) -> (tensor<2x4xf32>, tensor<1x2x2x2xf32>) {
    %decoder_0_w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %lm_head = stablehlo.constant dense<2.0> : tensor<4x4xf32>
    %w_conv = stablehlo.constant dense<0.5> : tensor<2x2x1x1xf32>
    %h = stablehlo.dot_general %x, %decoder_0_w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %y = stablehlo.dot_general %h, %lm_head, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %c = stablehlo.convolution %img, %w_conv
      {window_strides = [1, 1], padding = [[0, 0], [0, 0]]}
      : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x2xf32>
    func.return %y, %c : tensor<2x4xf32>, tensor<1x2x2x2xf32>
  }
}
"#;
    let mlir_path = dir.join("model.mlir");
    fs::write(&mlir_path, mlir_src).expect("write mlir");
    let mlir_s = mlir_path.to_str().expect("utf8");

    // 1. `castforge opt` with default `canonicalize` pipeline fails fast with actionable error.
    let (ok_def, _out_def, err_def) =
        run_cli_capture(&["opt", "--quantize-exclude-nodes", "foo", mlir_s]);
    assert!(
        !ok_def,
        "opt with default canonicalize must fail fast when filter is unconsumed"
    );
    assert!(
        err_def.contains("canonicalize")
            && err_def.contains("--quantize-exclude-nodes")
            && err_def.contains("quantize-weights"),
        "expected pipeline name and compatible passes in error, got: {err_def}"
    );

    // 2. `castforge opt -p O2 --quantize-op-types dot_general` fails fast naming O2.
    let (ok_o2, _out_o2, err_o2) = run_cli_capture(&[
        "opt",
        "-p",
        "O2",
        "--quantize-op-types",
        "dot_general",
        mlir_s,
    ]);
    assert!(!ok_o2, "opt -p O2 must fail fast when filter is unconsumed");
    assert!(
        err_o2.contains("O2")
            && err_o2.contains("--quantize-op-types")
            && err_o2.contains("quantize-fp8"),
        "expected O2 and compatible passes in error, got: {err_o2}"
    );

    // 3. Empty or whitespace/semicolon-only filter values fail fast in opt and direct passes.
    for args in [
        vec!["opt", "--quantize-exclude-nodes=", "-p", "quantize", mlir_s],
        vec![
            "opt",
            "--quantize-exclude-nodes",
            " ; ",
            "-p",
            "quantize",
            mlir_s,
        ],
        vec![
            "opt",
            "--quantize-include-nodes",
            "   ",
            "-p",
            "quantize",
            mlir_s,
        ],
        vec!["opt", "--quantize-op-types", ";;", "-p", "quantize", mlir_s],
        vec!["quantize", "--quantize-exclude-nodes=", mlir_s],
        vec!["quantize", "--quantize-exclude-nodes", " ; ", mlir_s],
        vec!["quantize", "--quantize-include-nodes=", mlir_s],
        vec!["quantize", "--quantize-op-types=", mlir_s],
    ] {
        let (ok, _out, err) = run_cli_capture(&args);
        assert!(!ok, "empty/whitespace filter {args:?} must fail fast");
        assert!(
            err.contains("Empty or whitespace-only") || err.contains("Missing"),
            "expected actionable empty-pattern error for {args:?}, got: {err}"
        );
    }

    // 4. Direct pass `castforge quantize --quantize-exclude-nodes lm_head` matches `opt -p`.
    let (ok_opt_q, out_opt_q, err_opt_q) = run_cli_capture(&[
        "opt",
        "-p",
        "quantize",
        "--quantize-exclude-nodes",
        "lm_head",
        "--quantize-op-types",
        "dot_general",
        mlir_s,
    ]);
    assert!(ok_opt_q, "opt -p quantize failed: {err_opt_q}");
    let (ok_dir_q, out_dir_q, err_dir_q) = run_cli_capture(&[
        "quantize",
        "--quantize-exclude-nodes",
        "lm_head",
        "--quantize-op-types=dot_general",
        mlir_s,
    ]);
    assert!(ok_dir_q, "direct quantize failed: {err_dir_q}");
    assert_eq!(
        out_dir_q, out_opt_q,
        "direct `quantize` must match `opt -p quantize` output"
    );

    // 5. Direct pass `castforge quantize-fp8 --quantize-op-types=dot_general` matches `opt -p`.
    let (ok_opt_fp8, out_opt_fp8, err_opt_fp8) = run_cli_capture(&[
        "opt",
        "-p",
        "quantize-fp8",
        "--quantize-op-types=dot_general",
        "--quantize-include-nodes",
        "decoder_0_w",
        mlir_s,
    ]);
    assert!(ok_opt_fp8, "opt -p quantize-fp8 failed: {err_opt_fp8}");
    let (ok_dir_fp8, out_dir_fp8, err_dir_fp8) = run_cli_capture(&[
        "quantize-fp8",
        "--quantize-op-types=dot_general",
        "--quantize-include-nodes",
        "decoder_0_w",
        mlir_s,
    ]);
    assert!(ok_dir_fp8, "direct quantize-fp8 failed: {err_dir_fp8}");
    assert_eq!(
        out_dir_fp8, out_opt_fp8,
        "direct `quantize-fp8` must match `opt -p quantize-fp8` output"
    );

    // 6. Repeatable filter flags work in direct pass.
    let (ok_rep, out_rep, err_rep) = run_cli_capture(&[
        "quantize-weights",
        "--quantize-exclude-nodes",
        "lm_head",
        "--quantize-exclude-nodes=w_conv",
        mlir_s,
    ]);
    assert!(ok_rep, "repeatable direct-pass filter failed: {err_rep}");
    assert_eq!(
        out_rep.matches("stablehlo.uniform_dequantize").count(),
        1,
        "only decoder_0_w should be quantized: {out_rep}"
    );

    // 7. Non-quantizing direct pass fails fast with unconsumed filter error (not unrecognized arg).
    let (ok_canon, _out_canon, err_canon) =
        run_cli_capture(&["canonicalize", "--quantize-exclude-nodes", "foo", mlir_s]);
    assert!(
        !ok_canon,
        "canonicalize direct pass must fail fast when filter is unconsumed"
    );
    assert!(
        !err_canon.contains("Unrecognized argument")
            && err_canon.contains("canonicalize")
            && err_canon.contains("consumes quantization filters"),
        "expected unconsumed filter error for direct canonicalize, got: {err_canon}"
    );

    // 8. `castforge quantize --help` lists all three flags under `Direct-Pass Flags`.
    let (ok_help, out_help, err_help) = run_cli_capture(&["quantize", "--help"]);
    assert!(ok_help, "quantize --help failed: {err_help}");
    let flags_section = out_help
        .split("Direct-Pass Flags:")
        .nth(1)
        .expect("Direct-Pass Flags section in help output");
    assert!(
        flags_section.contains("--quantize-exclude-nodes")
            && flags_section.contains("--quantize-include-nodes")
            && flags_section.contains("--quantize-op-types"),
        "missing quantize filter flags in Direct-Pass Flags:\n{flags_section}"
    );

    // 9. Unmatched filter warning on direct pass and global `-q` suppression via warn_eprintln!.
    let (ok_warn, _out_warn, err_warn) = run_cli_capture(&[
        "quantize",
        "--quantize-exclude-nodes",
        "does_not_exist*",
        mlir_s,
    ]);
    assert!(
        ok_warn,
        "direct quantize unmatched pattern failed: {err_warn}"
    );
    assert!(
        err_warn.contains("[castforge:warn]") && err_warn.contains("does_not_exist*"),
        "expected unmatched pattern warning on direct pass stderr: {err_warn}"
    );

    let (ok_quiet_dir, _out_quiet_dir, err_quiet_dir) = run_cli_capture(&[
        "-q",
        "quantize",
        "--quantize-exclude-nodes",
        "does_not_exist*",
        mlir_s,
    ]);
    assert!(
        ok_quiet_dir,
        "quiet direct quantize failed: {err_quiet_dir}"
    );
    assert!(
        !err_quiet_dir.contains("[castforge:warn]"),
        "global -q must suppress direct-pass unmatched filter warning: {err_quiet_dir}"
    );

    // Global `-q` also suppresses unmatched filter warnings via diagnostics::warn_eprintln!
    // in commands like `inspect` that run passes with pass-local options.
    let (ok_insp_quiet, _out_insp_quiet, err_insp_quiet) = run_cli_capture(&[
        "-q",
        "inspect",
        mlir_s,
        "-p",
        "quantize-weights(exclude_nodes=does_not_exist*)",
    ]);
    assert!(ok_insp_quiet, "quiet inspect failed: {err_insp_quiet}");
    assert!(
        !err_insp_quiet.contains("[castforge:warn]"),
        "global -q must suppress unmatched filter warning in inspect: {err_insp_quiet}"
    );

    let _ = fs::remove_dir_all(&dir);
}
