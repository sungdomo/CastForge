//! Unit and CLI integration tests for `ddmin` IR reduction (`castforge reduce`) and `O(log N)`
//! binary pass bisection (`PassManager::run_prefix`, `PassManager::bisect_prefix`, and
//! `castforge opt/run --bisect`).

use anyhow::Result;
use castforge::codegen::{compare_output_tensors, evaluate_module, generate_synthetic_inputs};
use castforge::ir::{Module, OpName, parse_mlir, print_mlir};
use castforge::passes::{
    EXTERNAL_CMD_OUTPUT_LIMIT, ExternalCmdStatus, Pass, PassManager, PassResult, PrefixCheckResult,
    ReduceConfig, TempMlirFile, count_compute_ops, ddmin_reduce_module,
    run_external_command_on_mlir, run_external_command_on_mlir_with_weights,
};
use std::time::{Duration, Instant};

const MULTI_FUNC_MLIR: &str = r#"module @reduce_demo {
  func.func @unused_helper(%u: tensor<4xf32>) -> tensor<4xf32> {
    %u1 = stablehlo.negate %u : tensor<4xf32>
    %u2 = stablehlo.tanh %u1 : tensor<4xf32>
    func.return %u2 : tensor<4xf32>
  }
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %v0 = stablehlo.negate %x : tensor<4xf32>
    %v1 = stablehlo.tanh %v0 : tensor<4xf32>
    %v2 = stablehlo.exponential %v1 : tensor<4xf32>
    %v3 = stablehlo.abs %v2 : tensor<4xf32>
    %v4 = stablehlo.cosine %v3 : tensor<4xf32>
    %v5 = stablehlo.sine %v4 : tensor<4xf32>
    %v6 = stablehlo.log %v5 : tensor<4xf32>
    func.return %v6 : tensor<4xf32>
  }
}
"#;

#[test]
fn test_ddmin_reduces_multi_op_and_multi_function_module_with_operand_promotion() {
    let module = parse_mlir(MULTI_FUNC_MLIR).expect("parse multi-func MLIR");
    assert_eq!(module.functions().len(), 2);
    assert_eq!(count_compute_ops(&module), 9);

    let cfg = ReduceConfig {
        max_steps: 200,
        verify_shapes: true,
        log_progress: false,
    };
    let (reduced, report) = ddmin_reduce_module(&module, &cfg, |cand| {
        Ok(print_mlir(cand).contains("stablehlo.abs"))
    })
    .expect("ddmin reduction succeeds");

    assert_eq!(report.initial_functions, 2);
    assert_eq!(report.final_functions, 1);
    assert_eq!(report.initial_ops, 9);
    assert_eq!(report.final_ops, 1);
    assert!(!report.hit_max_steps);
    assert!(reduced.verify_strict().is_ok());

    let printed = print_mlir(&reduced);
    assert!(printed.contains("stablehlo.abs"));
    assert!(!printed.contains("@unused_helper"));
    assert!(!printed.contains("stablehlo.negate"));
    assert!(!printed.contains("stablehlo.log"));

    // Round-trip through parser and strict verifier to ensure promoted block args & signature
    // serialize cleanly.
    let reparsed = parse_mlir(&printed).expect("reparse reduced MLIR");
    assert!(reparsed.verify_strict().is_ok());
    assert_eq!(count_compute_ops(&reparsed), 1);
}

#[test]
fn test_ddmin_baseline_failure_errors_fast() {
    let module = parse_mlir(MULTI_FUNC_MLIR).expect("parse multi-func MLIR");
    let cfg = ReduceConfig {
        max_steps: 50,
        verify_shapes: false,
        log_progress: false,
    };
    let err = ddmin_reduce_module(&module, &cfg, |_cand| Ok(false))
        .expect_err("baseline failure must return Err");
    assert!(
        err.to_string()
            .contains("Initial module does not reproduce"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_ddmin_max_steps_budget_enforced() {
    let module = parse_mlir(MULTI_FUNC_MLIR).expect("parse multi-func MLIR");
    let cfg = ReduceConfig {
        max_steps: 2,
        verify_shapes: false,
        log_progress: false,
    };
    let (_reduced, report) = ddmin_reduce_module(&module, &cfg, |cand| {
        Ok(print_mlir(cand).contains("stablehlo.abs"))
    })
    .expect("ddmin with small budget");
    assert!(report.steps_evaluated <= 2);
    assert!(report.hit_max_steps);
}

#[test]
fn test_external_command_timeout_and_temp_file_cleanup() {
    let module = parse_mlir(MULTI_FUNC_MLIR).expect("parse multi-func MLIR");

    // TempMlirFile must remove its file on drop.
    let leaked_path = {
        let tmp = TempMlirFile::create("cleanup_check", &print_mlir(&module)).expect("create tmp");
        assert!(tmp.path().exists());
        tmp.path().to_path_buf()
    };
    assert!(
        !leaked_path.exists(),
        "TempMlirFile should clean up on drop"
    );

    // Hung command must be killed promptly on timeout.
    let start = Instant::now();
    let output =
        run_external_command_on_mlir("sleep 10; : \"$1\"", &module, Duration::from_millis(150))
            .expect("run timed out command");
    assert_eq!(output.status, ExternalCmdStatus::TimedOut);
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "timeout took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn test_external_command_captures_bounded_stdout_stderr_and_truncates() {
    let module = parse_mlir(MULTI_FUNC_MLIR).expect("parse multi-func MLIR");
    let cmd = "awk 'BEGIN { for (i=0; i<6000; i++) printf \"a\"; \
               for (i=0; i<6000; i++) printf \"b\" > \"/dev/stderr\" }'; exit 2";
    let output = run_external_command_on_mlir(cmd, &module, Duration::from_secs(5))
        .expect("run noisy command");
    assert_eq!(output.status, ExternalCmdStatus::Exited(2));
    assert_eq!(output.stdout.len(), EXTERNAL_CMD_OUTPUT_LIMIT);
    assert_eq!(output.stderr.len(), EXTERNAL_CMD_OUTPUT_LIMIT);
    assert!(output.stdout_truncated);
    assert!(output.stderr_truncated);
    let details = output.format_failure_details(cmd, Duration::from_secs(5));
    assert!(details.contains("exited with code 2"));
    assert!(details.contains("... (truncated)"));
}

#[test]
fn test_external_command_weights_forwarding_without_loading_tensor_store() {
    let module = parse_mlir(MULTI_FUNC_MLIR).expect("parse multi-func MLIR");
    assert!(module.tensor_store.is_empty());

    let weights_path = std::env::temp_dir().join(format!(
        "castforge_unit_weights_{}.safetensors",
        std::process::id()
    ));
    std::fs::write(&weights_path, b"dummy weights bytes").expect("write dummy weights");

    let output = run_external_command_on_mlir_with_weights(
        "test \"$CASTFORGE_WEIGHTS\" = {weights} && printf '%s' {weights}; : \"$1\"",
        &module,
        Duration::from_secs(5),
        Some(&weights_path),
    )
    .expect("run command with weights");
    let _ = std::fs::remove_file(&weights_path);

    assert!(output.is_success(), "stderr: {}", output.stderr);
    assert_eq!(output.stdout, weights_path.display().to_string());
    assert!(module.tensor_store.is_empty());

    let err = run_external_command_on_mlir_with_weights(
        "echo {weights}",
        &module,
        Duration::from_secs(5),
        None,
    )
    .expect_err("referencing {weights} without weights path must error");
    assert!(err.to_string().contains("{weights}"));
}

// ---------------------------------------------------------------------------
// Synthetic test passes for binary bisection tests
// ---------------------------------------------------------------------------

struct NoopPass;

impl Pass for NoopPass {
    fn name(&self) -> &'static str {
        "noop-pass"
    }

    fn description(&self) -> &'static str {
        "No-op test pass"
    }

    fn run(&mut self, _module: &mut Module) -> Result<PassResult> {
        Ok(PassResult::unchanged(self.name()))
    }
}

struct ErrorPass;

impl Pass for ErrorPass {
    fn name(&self) -> &'static str {
        "boom-pass"
    }

    fn description(&self) -> &'static str {
        "Returns an error for bisect testing"
    }

    fn run(&mut self, _module: &mut Module) -> Result<PassResult> {
        anyhow::bail!("simulated pass crash")
    }
}

struct CorruptIrPass;

impl Pass for CorruptIrPass {
    fn name(&self) -> &'static str {
        "corrupt-ir-pass"
    }

    fn description(&self) -> &'static str {
        "Moves terminator before compute op to trigger verify_strict failure"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let fn_id = module.functions()[0];
        let reg_id = module.ops[fn_id].regions[0];
        let blk_id = module.regions[reg_id].blocks[0];
        let len = module.blocks[blk_id].ops.len();
        if len >= 2 {
            module.blocks[blk_id].ops.swap(0, len - 1);
        }
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: true,
            ops_removed: 0,
            ops_modified: 1,
            ops_created: 0,
        })
    }
}

struct NumericDriftPass;

impl Pass for NumericDriftPass {
    fn name(&self) -> &'static str {
        "drift-pass"
    }

    fn description(&self) -> &'static str {
        "Rewrites stablehlo.add into stablehlo.subtract to induce numeric drift"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        for op_id in module.live_ops() {
            if module.ops[op_id].is_op("stablehlo", "add") {
                module.ops[op_id].name = OpName::new("stablehlo", "subtract");
                return Ok(PassResult {
                    pass_name: self.name().to_string(),
                    changed: true,
                    ops_removed: 0,
                    ops_modified: 1,
                    ops_created: 0,
                });
            }
        }
        Ok(PassResult::unchanged(self.name()))
    }
}

const SIMPLE_ADD_MLIR: &str = r#"module @bisect_demo {
  func.func @f(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

fn build_n_pass_manager_with_fault(
    n: usize,
    fault_idx_1based: usize,
    fault: Box<dyn Pass>,
) -> PassManager {
    let mut pm = PassManager::new();
    for i in 1..=n {
        if i == fault_idx_1based {
            pm.push_boxed(fault);
            // Push remaining no-ops after fault.
            for _ in (i + 1)..=n {
                pm.push_boxed(Box::new(NoopPass));
            }
            break;
        }
        pm.push_boxed(Box::new(NoopPass));
    }
    pm
}

#[test]
fn test_binary_bisect_locates_pass_error_verify_error_numeric_drift_and_external_cmd() {
    let module = parse_mlir(SIMPLE_ADD_MLIR).expect("parse simple add MLIR");
    let n = 16usize;
    let max_evals = (n as f64).log2().ceil() as usize + 2; // ceil(log2(16)) + 2 = 6

    // 1. Pass error at step #11
    let mut pm_err = build_n_pass_manager_with_fault(n, 11, Box::new(ErrorPass));
    let (res_err, rep_err) = pm_err
        .bisect_prefix(&module, |_k, _cand| Ok(PrefixCheckResult::Passed))
        .expect("bisect pass error");
    assert!(res_err.is_none());
    assert!(rep_err.evaluations <= max_evals);
    let (idx, name, reason) = rep_err.first_failing_pass.expect("must find failing pass");
    assert_eq!(idx, 11);
    assert_eq!(name, "boom-pass");
    assert!(reason.contains("simulated pass crash"));

    // 2. verify_strict failure at step #6
    let mut pm_ver = build_n_pass_manager_with_fault(n, 6, Box::new(CorruptIrPass));
    let (res_ver, rep_ver) = pm_ver
        .bisect_prefix(&module, |_k, _cand| Ok(PrefixCheckResult::Passed))
        .expect("bisect verify_strict error");
    assert!(res_ver.is_none());
    assert!(rep_ver.evaluations <= max_evals);
    let (idx, name, reason) = rep_ver.first_failing_pass.expect("must find corrupt pass");
    assert_eq!(idx, 6);
    assert_eq!(name, "corrupt-ir-pass");
    assert!(reason.contains("IR verification failed"));

    // 3. Numeric drift at step #13
    let inputs = generate_synthetic_inputs(&module, None).expect("synthetic inputs");
    let out_before = evaluate_module(&module, &inputs).expect("baseline eval");
    let mut pm_num = build_n_pass_manager_with_fault(n, 13, Box::new(NumericDriftPass));
    let (res_num, rep_num) = pm_num
        .bisect_prefix(&module, |k, cand| {
            if k == 0 {
                return Ok(PrefixCheckResult::Passed);
            }
            let out_step = evaluate_module(cand, &inputs)?;
            let cmp = compare_output_tensors(&out_before, &out_step, 1e-4)?;
            if cmp.passed {
                Ok(PrefixCheckResult::Passed)
            } else {
                Ok(PrefixCheckResult::Failed {
                    reason: format!("numeric drift: {}", cmp.max_abs_diff),
                })
            }
        })
        .expect("bisect numeric drift");
    assert!(res_num.is_none());
    assert!(rep_num.evaluations <= max_evals);
    let (idx, name, reason) = rep_num.first_failing_pass.expect("must find drift pass");
    assert_eq!(idx, 13);
    assert_eq!(name, "drift-pass");
    assert!(reason.contains("numeric drift"));

    // 4. External command failure at step #4 (checks that stablehlo.subtract was not introduced)
    let mut pm_ext = build_n_pass_manager_with_fault(n, 4, Box::new(NumericDriftPass));
    let (res_ext, rep_ext) = pm_ext
        .bisect_prefix(&module, |_k, cand| {
            let status = run_external_command_on_mlir(
                "! grep -q stablehlo.subtract",
                cand,
                Duration::from_secs(10),
            )?;
            if status.is_success() {
                Ok(PrefixCheckResult::Passed)
            } else {
                Ok(PrefixCheckResult::Failed {
                    reason: "external predicate failed".to_string(),
                })
            }
        })
        .expect("bisect external cmd");
    assert!(res_ext.is_none());
    assert!(rep_ext.evaluations <= max_evals);
    let (idx, name, _) = rep_ext.first_failing_pass.expect("must find step 4");
    assert_eq!(idx, 4);
    assert_eq!(name, "drift-pass");

    // 5. Fault at step #1 (exercises k=0 baseline confirmation)
    let mut pm_first = build_n_pass_manager_with_fault(n, 1, Box::new(ErrorPass));
    let (_res_first, rep_first) = pm_first
        .bisect_prefix(&module, |_k, _cand| Ok(PrefixCheckResult::Passed))
        .expect("bisect step 1");
    assert!(rep_first.evaluations <= max_evals);
    assert!(!rep_first.baseline_failed);
    assert_eq!(
        rep_first.first_failing_pass.map(|(i, name, _)| (i, name)),
        Some((1, "boom-pass".to_string()))
    );

    // 6. All passing pipeline completes in 1 evaluation
    let mut pm_ok = PassManager::new();
    for _ in 0..n {
        pm_ok.push_boxed(Box::new(NoopPass));
    }
    let (res_ok, rep_ok) = pm_ok
        .bisect_prefix(&module, |_k, _cand| Ok(PrefixCheckResult::Passed))
        .expect("bisect all-pass");
    assert!(res_ok.is_some());
    assert_eq!(rep_ok.evaluations, 1);
    assert!(rep_ok.first_failing_pass.is_none());
}

#[cfg(feature = "cli")]
mod cli_tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::process::{Command, Output, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};

    static CLI_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn bin_path() -> &'static str {
        env!("CARGO_BIN_EXE_castforge")
    }

    fn tmp_path(prefix: &str, ext: &str) -> PathBuf {
        let seq = CLI_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "castforge_reduce_bisect_{prefix}_{}_{seq}.{ext}",
            std::process::id()
        ))
    }

    fn run_cli(args: &[&str]) -> Output {
        Command::new(bin_path())
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .expect("run castforge binary")
    }

    #[test]
    fn test_cli_reduce_shrinks_and_validates_strict() {
        let in_path = tmp_path("in", "mlir");
        let out_path = tmp_path("out", "mlir");
        fs::write(&in_path, MULTI_FUNC_MLIR).expect("write input mlir");

        let output = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "--test",
            "grep -q stablehlo.abs",
            "-o",
            out_path.to_str().expect("out utf8"),
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "reduce failed: {stderr}");
        assert!(stderr.contains("[castforge:reduce]"));

        let reduced_src = fs::read_to_string(&out_path).expect("read reduced mlir");
        let _ = fs::remove_file(&in_path);
        let _ = fs::remove_file(&out_path);

        let parsed = parse_mlir(&reduced_src).expect("parse reduced output");
        assert!(parsed.verify_strict().is_ok());
        assert_eq!(parsed.functions().len(), 1);
        assert_eq!(count_compute_ops(&parsed), 1);
        assert!(reduced_src.contains("stablehlo.abs"));
    }

    #[test]
    fn test_cli_reduce_baseline_failure_writes_no_output() {
        let in_path = tmp_path("base_fail_in", "mlir");
        let out_path = tmp_path("base_fail_out", "mlir");
        fs::write(&in_path, MULTI_FUNC_MLIR).expect("write input mlir");

        let output = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "--test",
            "grep -q stablehlo.does_not_exist",
            "-o",
            out_path.to_str().expect("out utf8"),
        ]);
        let _ = fs::remove_file(&in_path);

        assert!(!output.status.success());
        assert!(
            !out_path.exists(),
            "output file must not be written when baseline fails"
        );
    }

    #[test]
    fn test_cli_reduce_timeout_kills_hung_test_script() {
        let in_path = tmp_path("timeout_in", "mlir");
        let out_path = tmp_path("timeout_out", "mlir");
        fs::write(&in_path, MULTI_FUNC_MLIR).expect("write input mlir");

        let start = Instant::now();
        let output = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "--test",
            "sleep 10; : \"$1\"",
            "--timeout",
            "1",
            "-o",
            out_path.to_str().expect("out utf8"),
        ]);
        let _ = fs::remove_file(&in_path);
        let stderr = String::from_utf8_lossy(&output.stderr);

        assert!(!output.status.success());
        assert!(
            stderr.contains("timed out after 1s"),
            "expected timeout duration in stderr, got:\n{stderr}"
        );
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(!out_path.exists());
    }

    #[test]
    fn test_cli_reduce_missing_command_reports_exit_127_and_stderr() {
        let in_path = tmp_path("missing_cmd_in", "mlir");
        fs::write(&in_path, MULTI_FUNC_MLIR).expect("write input mlir");

        let output = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "--test",
            "nonexistent_tool_xyz",
        ]);
        let _ = fs::remove_file(&in_path);
        let stderr = String::from_utf8_lossy(&output.stderr);

        assert!(!output.status.success());
        assert!(
            stderr.contains("exited with code 127"),
            "expected exit code 127 in stderr, got:\n{stderr}"
        );
        assert!(
            stderr.contains("nonexistent_tool_xyz"),
            "expected command name in stderr, got:\n{stderr}"
        );
        assert!(
            stderr.contains("stderr:"),
            "expected captured shell stderr excerpt, got:\n{stderr}"
        );
    }

    #[test]
    fn test_cli_reduce_timeout_zero_rejected() {
        let in_path = tmp_path("timeout_zero_in", "mlir");
        fs::write(&in_path, MULTI_FUNC_MLIR).expect("write input mlir");

        let output = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "--test",
            "true",
            "--timeout",
            "0",
        ]);
        let _ = fs::remove_file(&in_path);
        let stderr = String::from_utf8_lossy(&output.stderr);

        assert!(!output.status.success());
        assert!(
            stderr.contains("0") && stderr.contains("timeout"),
            "expected CLI validation error for --timeout 0, got:\n{stderr}"
        );
    }

    #[test]
    fn test_cli_help_documents_defaults_placeholders_and_exit_polarity() {
        let reduce_help = run_cli(&["reduce", "--help"]);
        assert!(reduce_help.status.success());
        let reduce_out = String::from_utf8_lossy(&reduce_help.stdout);
        assert!(!reduce_out.contains("(default: 30)"));
        assert!(!reduce_out.contains("(default: 500)"));
        assert!(reduce_out.contains("[default: 30]"));
        assert!(reduce_out.contains("[default: 500]"));
        assert!(reduce_out.contains("{}"));
        assert!(reduce_out.contains("$1"));
        assert!(reduce_out.contains("${1}"));
        assert!(reduce_out.contains("CASTFORGE_WEIGHTS"));
        assert!(reduce_out.contains("{weights}"));
        assert!(reduce_out.contains("exit 0 = reproduces failure"));

        for subcmd in ["opt", "run"] {
            let help = run_cli(&[subcmd, "--help"]);
            assert!(help.status.success(), "{subcmd} --help failed");
            let out = String::from_utf8_lossy(&help.stdout);
            assert!(out.contains("{}"), "{subcmd} --help missing {{}}");
            assert!(out.contains("$1"), "{subcmd} --help missing $1");
            assert!(out.contains("${1}"), "{subcmd} --help missing ${{1}}");
            assert!(
                out.contains("exit 0 = pass, non-zero = fail"),
                "{subcmd} --help missing exit-code polarity"
            );
        }
    }

    #[test]
    fn test_cli_reduce_forwards_weights_without_loading_tensor_store() {
        let in_path = tmp_path("weights_in", "mlir");
        let out_path = tmp_path("weights_out", "mlir");
        // Intentionally not a valid safetensors archive: verifies reduce validates existence
        // on disk and forwards the path without loading into `module.tensor_store`.
        let weights_path = tmp_path("weights_dummy", "safetensors");
        fs::write(&in_path, MULTI_FUNC_MLIR).expect("write input mlir");
        fs::write(&weights_path, b"not-parsed-by-tensor-store").expect("write dummy weights");

        let output = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "-w",
            weights_path.to_str().expect("weights utf8"),
            "--test",
            "test \"$CASTFORGE_WEIGHTS\" = {weights} && test -f {weights} \
             && grep -q stablehlo.abs {}",
            "-o",
            out_path.to_str().expect("out utf8"),
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "reduce with -w failed: {stderr}");

        let reduced_src = fs::read_to_string(&out_path).expect("read reduced mlir");
        let parsed = parse_mlir(&reduced_src).expect("parse reduced output");
        assert_eq!(count_compute_ops(&parsed), 1);
        assert!(reduced_src.contains("stablehlo.abs"));

        let missing_weights = tmp_path("weights_missing", "safetensors");
        let bad = run_cli(&[
            "reduce",
            in_path.to_str().expect("in utf8"),
            "-w",
            missing_weights.to_str().expect("missing utf8"),
            "--test",
            "true",
        ]);
        let bad_stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(!bad.status.success());
        assert!(
            bad_stderr.contains("Weights file not found"),
            "expected missing weights error, got:\n{bad_stderr}"
        );

        let _ = fs::remove_file(&in_path);
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&weights_path);
    }

    #[test]
    fn test_cli_bisect_cmd_includes_stderr_excerpt_on_failure() {
        let in_path = tmp_path("bisect_stderr_in", "mlir");
        let src = r#"module @cli_bisect_stderr {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.negate %x : tensor<4xf32>
    %b = stablehlo.abs %a : tensor<4xf32>
    func.return %b : tensor<4xf32>
  }
}
"#;
        fs::write(&in_path, src).expect("write bisect input");
        let in_s = in_path.to_str().expect("in utf8");
        let pipeline = "dce,cse,dce,cse,reduce-ir(max_ops=1),dce,cse,dce";

        let opt_cmd = run_cli(&[
            "opt",
            in_s,
            "-p",
            pipeline,
            "--bisect",
            "--bisect-cmd",
            "grep -q stablehlo.abs \"$1\" || { echo 'missing abs op' >&2; exit 7; }",
        ]);
        let _ = fs::remove_file(&in_path);
        let opt_cmd_err = String::from_utf8_lossy(&opt_cmd.stderr);

        assert!(!opt_cmd.status.success());
        assert!(
            opt_cmd_err.contains("step #5 (`reduce-ir`)"),
            "expected failure at step #5, got:\n{opt_cmd_err}"
        );
        assert!(
            opt_cmd_err.contains("exited with code 7"),
            "expected exit code 7 in bisect error, got:\n{opt_cmd_err}"
        );
        assert!(
            opt_cmd_err.contains("missing abs op"),
            "expected stderr excerpt in bisect error, got:\n{opt_cmd_err}"
        );
    }

    #[test]
    fn test_cli_opt_and_run_binary_bisect_numeric_and_external_cmd() {
        let in_path = tmp_path("bisect_in", "mlir");
        let src = r#"module @cli_bisect {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.negate %x : tensor<4xf32>
    %b = stablehlo.abs %a : tensor<4xf32>
    func.return %b : tensor<4xf32>
  }
}
"#;
        fs::write(&in_path, src).expect("write bisect input");
        let in_s = in_path.to_str().expect("in utf8");
        // 8-pass pipeline where pass #5 (`reduce-ir(max_ops=1)`) drops `stablehlo.abs`,
        // causing both numeric drift and `--bisect-cmd "grep -q stablehlo.abs"` failure.
        let pipeline = "dce,cse,dce,cse,reduce-ir(max_ops=1),dce,cse,dce";

        // 1. `castforge opt --bisect` (numeric drift)
        let opt_num = run_cli(&["opt", in_s, "-p", pipeline, "--bisect"]);
        let opt_num_err = String::from_utf8_lossy(&opt_num.stderr);
        assert!(!opt_num.status.success());
        assert!(
            opt_num_err.contains("step #5 (`reduce-ir`)"),
            "expected failure at step #5 (`reduce-ir`), got:\n{opt_num_err}"
        );
        assert!(
            opt_num_err.contains("after 4 evaluation(s)")
                || opt_num_err.contains("after 5 evaluation(s)"),
            "expected <= ceil(log2(8))+2 = 5 evaluations, got:\n{opt_num_err}"
        );

        // 2. `castforge opt --bisect --bisect-cmd`
        let opt_cmd = run_cli(&[
            "opt",
            in_s,
            "-p",
            pipeline,
            "--bisect",
            "--bisect-cmd",
            "grep -q stablehlo.abs",
        ]);
        let opt_cmd_err = String::from_utf8_lossy(&opt_cmd.stderr);
        assert!(!opt_cmd.status.success());
        assert!(
            opt_cmd_err.contains("step #5 (`reduce-ir`)"),
            "expected --bisect-cmd failure at step #5, got:\n{opt_cmd_err}"
        );

        // 3. `castforge run --bisect` (numeric drift)
        let run_num = run_cli(&["run", in_s, "-p", pipeline, "--bisect"]);
        let run_num_err = String::from_utf8_lossy(&run_num.stderr);
        assert!(!run_num.status.success());
        assert!(
            run_num_err.contains("step #5 (`reduce-ir`)"),
            "expected run --bisect failure at step #5, got:\n{run_num_err}"
        );

        // 4. `castforge run --bisect --bisect-cmd`
        let run_cmd = run_cli(&[
            "run",
            in_s,
            "-p",
            pipeline,
            "--bisect",
            "--bisect-cmd",
            "grep -q stablehlo.abs",
        ]);
        let run_cmd_err = String::from_utf8_lossy(&run_cmd.stderr);
        assert!(!run_cmd.status.success());
        assert!(
            run_cmd_err.contains("step #5 (`reduce-ir`)"),
            "expected run --bisect-cmd failure at step #5, got:\n{run_cmd_err}"
        );

        let _ = fs::remove_file(&in_path);
    }
}
