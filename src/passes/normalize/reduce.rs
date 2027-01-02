//! Iterative `ddmin` delta IR reducer and timeout-safe external predicate runner.
//!
//! Unlike the static [`crate::passes::ReduceIrPass`] (`reduce-ir`), this module iteratively shrinks
//! MLIR functions and operations against an interestingness predicate (such as an external test
//! script) while preserving SSA dominance, valid `function_type` signatures, and
//! `Module::verify_strict()` invariants.

use crate::ir::{
    Attribute, BlockId, Module, OpId, PrintOptions, RegionId, Type, ValueDef, ValueId,
    print_mlir_with_options, verify_stablehlo_shapes,
};
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

/// Maximum number of bytes captured per stream (stdout / stderr) from an external command.
pub const EXTERNAL_CMD_OUTPUT_LIMIT: usize = 4096;

static TEMP_MLIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII guard for a temporary `.mlir` file that removes the file on drop.
#[derive(Debug)]
pub struct TempMlirFile {
    path: PathBuf,
}

impl TempMlirFile {
    /// Writes `mlir_text` into a uniquely named temporary `.mlir` file created exclusively in
    /// `std::env::temp_dir()`.
    pub fn create(prefix: &str, mlir_text: &str) -> Result<Self> {
        use std::collections::hash_map::RandomState;
        use std::fs::OpenOptions;
        use std::hash::{BuildHasher, Hasher};
        use std::io::{ErrorKind, Write};
        use std::time::SystemTime;

        let temp_dir = std::env::temp_dir();
        for _ in 0..64 {
            let seq = TEMP_MLIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u32(std::process::id());
            hasher.write_u64(seq);
            hasher.write_u128(nanos);
            let rand_tag = hasher.finish();
            let path = temp_dir.join(format!("castforge_{prefix}_{rand_tag:016x}.mlir"));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(mut file) => {
                    if let Err(err) = file.write_all(mlir_text.as_bytes()) {
                        drop(file);
                        let _ = fs::remove_file(&path);
                        return Err(err).with_context(|| {
                            format!("Failed to write temporary MLIR file {}", path.display())
                        });
                    }
                    return Ok(Self { path });
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Failed to create temporary MLIR file {}", path.display())
                    });
                }
            }
        }
        anyhow::bail!("Failed to allocate unique temporary MLIR file after 64 attempts")
    }

    /// Returns the filesystem path to the temporary `.mlir` file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMlirFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Exit outcome of invoking an external shell command against a candidate MLIR file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalCmdStatus {
    /// Process exited normally with the given exit code.
    Exited(i32),
    /// Process terminated due to a signal without an exit code.
    Signal,
    /// Process exceeded the configured timeout and was killed.
    TimedOut,
}

impl ExternalCmdStatus {
    /// Returns `true` when the command exited cleanly with status code 0.
    pub fn is_success(self) -> bool {
        matches!(self, Self::Exited(0))
    }
}

/// Structured result of invoking an external shell command against a candidate MLIR file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalCmdOutput {
    /// Exit status, signal termination, or timeout outcome.
    pub status: ExternalCmdStatus,
    /// POSIX signal number when `status` is [`ExternalCmdStatus::Signal`], if available.
    pub signal: Option<i32>,
    /// Captured standard output (bounded to [`EXTERNAL_CMD_OUTPUT_LIMIT`] bytes).
    pub stdout: String,
    /// Captured standard error (bounded to [`EXTERNAL_CMD_OUTPUT_LIMIT`] bytes).
    pub stderr: String,
    /// `true` when standard output exceeded [`EXTERNAL_CMD_OUTPUT_LIMIT`] bytes and was truncated.
    pub stdout_truncated: bool,
    /// `true` when standard error exceeded [`EXTERNAL_CMD_OUTPUT_LIMIT`] bytes and was truncated.
    pub stderr_truncated: bool,
}

impl ExternalCmdOutput {
    /// Returns `true` when the command exited cleanly with status code 0.
    pub fn is_success(&self) -> bool {
        self.status.is_success()
    }

    /// Formats a human-readable summary of the exit status, signal, or timeout duration.
    pub fn format_status(&self, timeout: Duration) -> String {
        match self.status {
            ExternalCmdStatus::Exited(code) => format!("exited with code {code}"),
            ExternalCmdStatus::Signal => match self.signal {
                Some(sig) => format!("terminated by signal {sig}"),
                None => "terminated by signal".to_string(),
            },
            ExternalCmdStatus::TimedOut => format!("timed out after {}s", timeout.as_secs()),
        }
    }

    /// Returns the trimmed stderr excerpt (with a truncation marker if truncated), if non-empty.
    pub fn stderr_excerpt(&self) -> Option<String> {
        format_stream_excerpt(&self.stderr, self.stderr_truncated)
    }

    /// Returns the trimmed stdout excerpt (with a truncation marker if truncated), if non-empty.
    pub fn stdout_excerpt(&self) -> Option<String> {
        format_stream_excerpt(&self.stdout, self.stdout_truncated)
    }

    /// Formats the command, exit status, and any non-empty stderr/stdout excerpts for diagnostics.
    pub fn format_failure_details(&self, cmd: &str, timeout: Duration) -> String {
        let mut msg = format!("command `{cmd}` {}", self.format_status(timeout));
        if let Some(stderr) = self.stderr_excerpt() {
            msg.push_str("\nstderr:\n");
            msg.push_str(&stderr);
        }
        if let Some(stdout) = self.stdout_excerpt() {
            msg.push_str("\nstdout:\n");
            msg.push_str(&stdout);
        }
        msg
    }
}

fn format_stream_excerpt(raw: &str, truncated: bool) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if truncated {
        Some(format!("{trimmed}\n... (truncated)"))
    } else {
        Some(trimmed.to_string())
    }
}

struct BoundedStreamBuf {
    bytes: Vec<u8>,
    truncated: bool,
}

struct BoundedPipeReader {
    buf: Arc<Mutex<BoundedStreamBuf>>,
    done_rx: mpsc::Receiver<()>,
}

impl BoundedPipeReader {
    fn spawn<R: Read + Send + 'static>(reader: Option<R>, limit: usize) -> Self {
        let buf = Arc::new(Mutex::new(BoundedStreamBuf {
            bytes: Vec::new(),
            truncated: false,
        }));
        let (done_tx, done_rx) = mpsc::channel();
        if let Some(mut stream) = reader {
            let buf_clone = Arc::clone(&buf);
            let _ = thread::spawn(move || {
                let mut chunk = [0u8; 1024];
                let mut capped = false;
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if capped {
                                continue;
                            }
                            let mut guard = buf_clone.lock().unwrap_or_else(|e| e.into_inner());
                            let remaining = limit.saturating_sub(guard.bytes.len());
                            if n <= remaining {
                                guard.bytes.extend_from_slice(&chunk[..n]);
                            } else {
                                if remaining > 0 {
                                    guard.bytes.extend_from_slice(&chunk[..remaining]);
                                }
                                guard.truncated = true;
                                capped = true;
                            }
                        }
                    }
                }
                let _ = done_tx.send(());
            });
        } else {
            let _ = done_tx.send(());
        }
        Self { buf, done_rx }
    }

    fn finish(self, wait_timeout: Duration) -> (String, bool) {
        let _ = self.done_rx.recv_timeout(wait_timeout);
        let guard = self.buf.lock().unwrap_or_else(|e| e.into_inner());
        let text = String::from_utf8_lossy(&guard.bytes).into_owned();
        (text, guard.truncated)
    }
}

/// Writes `module` to a temporary `.mlir` file, invokes `cmd` with a hard `timeout`, and deletes
/// the temporary file on return.
///
/// The candidate file path is supplied to `cmd` via:
/// - replacing `{}` with `"$1"` if `{}` appears in `cmd`,
/// - passing `$1` directly if `$1` or `${1}` already appears in `cmd`, or
/// - appending `"$1"` to `cmd` otherwise.
pub fn run_external_command_on_mlir(
    cmd: &str,
    module: &Module,
    timeout: Duration,
) -> Result<ExternalCmdOutput> {
    run_external_command_on_mlir_with_weights(cmd, module, timeout, None)
}

/// Like [`run_external_command_on_mlir`], additionally exposing `weights` (when `Some`) via the
/// `CASTFORGE_WEIGHTS` environment variable and `{weights}` placeholder substitution.
pub fn run_external_command_on_mlir_with_weights(
    cmd: &str,
    module: &Module,
    timeout: Duration,
    weights: Option<&Path>,
) -> Result<ExternalCmdOutput> {
    run_external_command_on_mlir_with_options(
        cmd,
        module,
        timeout,
        weights,
        PrintOptions::default(),
    )
}

/// Like [`run_external_command_on_mlir_with_weights`], serializing the candidate module using
/// custom [`PrintOptions`] (e.g., `dialect_resources` policy and byte cap).
pub fn run_external_command_on_mlir_with_options(
    cmd: &str,
    module: &Module,
    timeout: Duration,
    weights: Option<&Path>,
    print_opts: PrintOptions,
) -> Result<ExternalCmdOutput> {
    let mlir_text = print_mlir_with_options(module, print_opts);
    let temp = TempMlirFile::create("cand", &mlir_text)?;
    run_external_command_on_path_with_weights(cmd, temp.path(), timeout, weights)
}

/// Runs `cmd` against an existing file `path` with a hard `timeout`, capturing bounded stdout
/// and stderr output.
pub fn run_external_command_on_path(
    cmd: &str,
    path: &Path,
    timeout: Duration,
) -> Result<ExternalCmdOutput> {
    run_external_command_on_path_with_weights(cmd, path, timeout, None)
}

/// Runs `cmd` against an existing file `path` with a hard `timeout`, optionally forwarding
/// `weights` via `CASTFORGE_WEIGHTS` and `{weights}` placeholder substitution.
pub fn run_external_command_on_path_with_weights(
    cmd: &str,
    path: &Path,
    timeout: Duration,
    weights: Option<&Path>,
) -> Result<ExternalCmdOutput> {
    if cmd.contains("{weights}") && weights.is_none() {
        anyhow::bail!(
            "External command `{cmd}` references `{{weights}}` but no `-w/--weights` path \
             was provided"
        );
    }

    let with_weights = if cmd.contains("{weights}") {
        cmd.replace("\"{weights}\"", "\"$CASTFORGE_WEIGHTS\"")
            .replace("'{weights}'", "\"$CASTFORGE_WEIGHTS\"")
            .replace("{weights}", "\"$CASTFORGE_WEIGHTS\"")
    } else {
        cmd.to_string()
    };

    let shell_script = if with_weights.contains("{}") {
        with_weights
            .replace("\"{}\"", "\"$1\"")
            .replace("'{}'", "\"$1\"")
            .replace("{}", "\"$1\"")
    } else if with_weights.contains("$1") || with_weights.contains("${1}") {
        with_weights
    } else {
        format!("{with_weights} \"$1\"")
    };

    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(&shell_script)
        .arg("--")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(weights_path) = weights {
        command.env("CASTFORGE_WEIGHTS", weights_path);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command
        .spawn()
        .with_context(|| format!("Failed to spawn external command `{cmd}`"))?;

    let stdout_reader = BoundedPipeReader::spawn(child.stdout.take(), EXTERNAL_CMD_OUTPUT_LIMIT);
    let stderr_reader = BoundedPipeReader::spawn(child.stderr.take(), EXTERNAL_CMD_OUTPUT_LIMIT);

    let deadline = Instant::now() + timeout;
    let mut poll_ms = 5u64;
    let (status, signal, drain_wait) = loop {
        if let Some(exit_status) = child
            .try_wait()
            .with_context(|| format!("Failed while waiting for `{cmd}`"))?
        {
            let (status, signal) = match exit_status.code() {
                Some(code) => (ExternalCmdStatus::Exited(code), None),
                None => {
                    #[cfg(unix)]
                    let sig = {
                        use std::os::unix::process::ExitStatusExt;
                        exit_status.signal()
                    };
                    #[cfg(not(unix))]
                    let sig = None;
                    (ExternalCmdStatus::Signal, sig)
                }
            };
            break (status, signal, Duration::from_millis(200));
        }
        if Instant::now() >= deadline {
            #[cfg(unix)]
            {
                let pgid_arg = format!("-{}", child.id());
                let _ = Command::new("kill")
                    .args(["-KILL", "--", &pgid_arg])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
            break (
                ExternalCmdStatus::TimedOut,
                None,
                Duration::from_millis(100),
            );
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        thread::sleep(remaining.min(Duration::from_millis(poll_ms)));
        poll_ms = (poll_ms * 2).min(20);
    };

    let (stdout, stdout_truncated) = stdout_reader.finish(drain_wait);
    let (stderr, stderr_truncated) = stderr_reader.finish(drain_wait);
    Ok(ExternalCmdOutput {
        status,
        signal,
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
    })
}

/// Configuration for [`ddmin_reduce_module`].
#[derive(Debug, Clone)]
pub struct ReduceConfig {
    /// Maximum number of candidate evaluations allowed after the baseline check.
    pub max_steps: usize,
    /// When `true`, also verify StableHLO shape rules on every candidate before testing.
    pub verify_shapes: bool,
    /// When `true`, emit progress logs to stderr.
    pub log_progress: bool,
}

impl Default for ReduceConfig {
    fn default() -> Self {
        Self {
            max_steps: 500,
            verify_shapes: false,
            log_progress: true,
        }
    }
}

/// Summary statistics returned by [`ddmin_reduce_module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceReport {
    /// Number of non-terminator compute ops in the initial module.
    pub initial_ops: usize,
    /// Number of non-terminator compute ops in the reduced module.
    pub final_ops: usize,
    /// Number of `func.func` operations in the initial module.
    pub initial_functions: usize,
    /// Number of `func.func` operations in the reduced module.
    pub final_functions: usize,
    /// Total candidate evaluations executed (excluding the initial baseline check).
    pub steps_evaluated: usize,
    /// Number of candidate reductions accepted.
    pub reductions_accepted: usize,
    /// True if reduction stopped early because `max_steps` was reached.
    pub hit_max_steps: bool,
}

/// Counts non-terminator compute operations across all `func.func` blocks in `module`.
pub fn count_compute_ops(module: &Module) -> usize {
    let mut total = 0usize;
    for fn_id in module.functions() {
        let Some(&reg_id) = module.ops[fn_id].regions.first() else {
            continue;
        };
        for &blk_id in &module.regions[reg_id].blocks {
            total += module.blocks[blk_id]
                .ops
                .iter()
                .filter(|&&op_id| !module.ops[op_id].is_terminator())
                .count();
        }
    }
    total
}

fn verify_candidate(module: &Module, verify_shapes: bool) -> bool {
    if module.verify_strict().is_err() {
        return false;
    }
    if verify_shapes {
        for op_id in module.live_ops() {
            if verify_stablehlo_shapes(module, op_id).is_err() {
                return false;
            }
        }
    }
    true
}

/// Builds a candidate module keeping only the `func.func` operations at `keep_fn_indices`.
/// Returns `None` if the candidate fails strict verification (e.g. dangling `func.call`).
pub fn build_reduced_functions_candidate(
    base: &Module,
    keep_fn_indices: &[usize],
    verify_shapes: bool,
) -> Option<Module> {
    let mut candidate = base.clone();
    let funcs = candidate.functions();
    let keep_idx_set: HashSet<usize> = keep_fn_indices.iter().copied().collect();
    let body_block = candidate.body_block();

    for (idx, &fn_id) in funcs.iter().enumerate() {
        if !keep_idx_set.contains(&idx) {
            candidate.remove_op(body_block, fn_id);
        }
    }

    verify_candidate(&candidate, verify_shapes).then_some(candidate)
}

fn collect_op_and_nested_operands(module: &Module, op_id: OpId, out: &mut Vec<ValueId>) {
    let Some(op) = module.ops.get(op_id) else {
        return;
    };
    out.extend_from_slice(&op.operands);
    for &reg_id in &op.regions {
        collect_region_operands(module, reg_id, out);
    }
}

fn collect_region_operands(module: &Module, reg_id: RegionId, out: &mut Vec<ValueId>) {
    let Some(reg) = module.regions.get(reg_id) else {
        return;
    };
    for &blk_id in &reg.blocks {
        let Some(blk) = module.blocks.get(blk_id) else {
            continue;
        };
        for &op_id in &blk.ops {
            collect_op_and_nested_operands(module, op_id, out);
        }
    }
}

fn function_has_callers(module: &Module, fn_op_id: OpId) -> bool {
    let Some(sym_name) = module.ops[fn_op_id]
        .attributes
        .get("sym_name")
        .and_then(|a| a.as_str())
    else {
        return false;
    };
    for op_id in module.live_ops() {
        let op = &module.ops[op_id];
        if op.is_op("func", "call")
            && op
                .attributes
                .get("callee")
                .and_then(|a| a.as_str())
                .is_some_and(|c| c == sym_name)
        {
            return true;
        }
    }
    false
}

fn prune_unused_block_args(module: &mut Module, block_id: BlockId) {
    let use_counts = module.compute_use_counts();
    let old_args = module.blocks[block_id].arguments.clone();
    let mut kept_args = Vec::with_capacity(old_args.len());
    for arg in old_args {
        if use_counts.get(&arg).copied().unwrap_or(0) > 0 {
            kept_args.push(arg);
        } else {
            module.values.remove(arg);
        }
    }
    for (idx, &arg) in kept_args.iter().enumerate() {
        if let Some(val) = module.values.get_mut(arg) {
            val.def = ValueDef::BlockArgument {
                block: block_id,
                index: idx as u32,
            };
        }
    }
    module.blocks[block_id].arguments = kept_args;
}

/// Builds a candidate module by retaining only `keep_op_indices` among non-terminator operations
/// in `(fn_idx, blk_idx)`, promoting eliminated producer SSA values to block arguments, updating
/// `func.return` and `function_type`, and validating with `verify_strict()`.
pub fn build_reduced_block_candidate(
    base: &Module,
    fn_idx: usize,
    blk_idx: usize,
    keep_op_indices: &[usize],
    verify_shapes: bool,
) -> Option<Module> {
    let mut candidate = base.clone();
    let fn_op_id = *candidate.functions().get(fn_idx)?;
    let reg_id = *candidate.ops[fn_op_id].regions.first()?;
    let block_id = *candidate.regions[reg_id].blocks.get(blk_idx)?;
    let all_ops = candidate.blocks[block_id].ops.clone();

    let mut compute_ops = Vec::new();
    let mut terminators = Vec::new();
    for &op_id in &all_ops {
        if candidate.ops[op_id].is_terminator() {
            terminators.push(op_id);
        } else {
            compute_ops.push(op_id);
        }
    }

    let keep_idx_set: HashSet<usize> = keep_op_indices.iter().copied().collect();
    let mut retained = Vec::with_capacity(keep_idx_set.len());
    let mut removed_set = HashSet::new();
    for (idx, &op_id) in compute_ops.iter().enumerate() {
        if keep_idx_set.contains(&idx) {
            retained.push(op_id);
        } else {
            removed_set.insert(op_id);
        }
    }

    if removed_set.is_empty() {
        return verify_candidate(&candidate, verify_shapes).then_some(candidate);
    }

    // 1. Collect and promote eliminated producer SSA values used by retained ops (and nested
    //    regions), following the block-argument promotion pattern in `ReduceIrPass`.
    let mut retained_operands = Vec::new();
    for &op_id in &retained {
        collect_op_and_nested_operands(&candidate, op_id, &mut retained_operands);
    }

    let mut to_promote = Vec::new();
    let mut to_promote_seen = HashSet::new();
    for opnd in retained_operands {
        if let ValueDef::OpResult { op: prod_op, .. } = candidate.values[opnd].def
            && removed_set.contains(&prod_op)
            && to_promote_seen.insert(opnd)
        {
            to_promote.push(opnd);
        }
    }

    for &vid in &to_promote {
        let ssa = candidate.values[vid].ssa_name.clone();
        let ty = candidate.values[vid].ty.clone();
        let new_arg = candidate.add_block_argument(block_id, ssa, ty);
        candidate.replace_all_uses(vid, new_arg);
    }

    // 2. Collect sink results among retained ops (unused by other retained ops) in reverse order
    //    so `func.return` can keep retained ops live when its original producer was removed.
    let mut used_by_retained = HashSet::new();
    for &op_id in &retained {
        let mut ops_uses = Vec::new();
        collect_op_and_nested_operands(&candidate, op_id, &mut ops_uses);
        for v in ops_uses {
            used_by_retained.insert(v);
        }
    }
    let mut sink_results: Vec<ValueId> = Vec::new();
    for &op_id in retained.iter().rev() {
        for &res in &candidate.ops[op_id].results {
            if !used_by_retained.contains(&res) {
                sink_results.push(res);
            }
        }
    }
    let mut assigned_sinks = HashSet::new();

    // 3. Repair terminator operands that pointed to eliminated ops.
    let mut return_op_id = None;
    for &term_id in &terminators {
        let is_func_return = candidate.ops[term_id].is_op("func", "return");
        if is_func_return {
            return_op_id = Some(term_id);
        }
        let orig_operands = candidate.ops[term_id].operands.clone();
        let mut new_operands = orig_operands.clone();
        let mut term_promoted: std::collections::HashMap<ValueId, ValueId> =
            std::collections::HashMap::new();
        for (slot_idx, &opnd) in orig_operands.iter().enumerate() {
            let is_removed = matches!(
                candidate.values[opnd].def,
                ValueDef::OpResult { op: prod_op, .. } if removed_set.contains(&prod_op)
            );
            if !is_removed {
                continue;
            }
            if let Some(&existing_arg) = term_promoted.get(&opnd) {
                new_operands[slot_idx] = existing_arg;
                continue;
            }
            if is_func_return {
                let want_ty = &candidate.values[opnd].ty;
                let picked = sink_results
                    .iter()
                    .copied()
                    .find(|&s| !assigned_sinks.contains(&s) && &candidate.values[s].ty == want_ty);
                if let Some(sink_val) = picked {
                    assigned_sinks.insert(sink_val);
                    new_operands[slot_idx] = sink_val;
                    continue;
                }
            }
            let ssa = candidate.values[opnd].ssa_name.clone();
            let ty = candidate.values[opnd].ty.clone();
            let new_arg = candidate.add_block_argument(block_id, ssa, ty);
            candidate.replace_all_uses(opnd, new_arg);
            term_promoted.insert(opnd, new_arg);
            new_operands[slot_idx] = new_arg;
        }
        candidate.set_operands(term_id, new_operands);
    }

    // 4. Remove eliminated compute operations in one O(N) block pass.
    candidate.retain_block_ops(block_id, |id| !removed_set.contains(&id));
    for &op_id in &compute_ops {
        if removed_set.contains(&op_id) {
            candidate.remove_op_unlinked(op_id);
        }
    }

    // 5. Prune dead entry-block arguments when the function has no internal callers.
    if blk_idx == 0 && !function_has_callers(&candidate, fn_op_id) {
        prune_unused_block_args(&mut candidate, block_id);
    }

    // 6. Synchronize `func.func`'s `function_type` attribute with entry args & return operands.
    let entry_block = candidate.regions[reg_id].blocks[0];
    let in_types: Vec<Type> = candidate.blocks[entry_block]
        .arguments
        .iter()
        .map(|&a| candidate.values[a].ty.clone())
        .collect();
    let out_types: Vec<Type> = if let Some(ret_id) = return_op_id {
        candidate.ops[ret_id]
            .operands
            .iter()
            .map(|&v| candidate.values[v].ty.clone())
            .collect()
    } else if let Some(Attribute::Type(Type::Function { results, .. })) =
        candidate.ops[fn_op_id].attributes.get("function_type")
    {
        results.clone()
    } else {
        Vec::new()
    };
    candidate.ops[fn_op_id].attributes.insert(
        "function_type".to_string(),
        Attribute::Type(Type::Function {
            inputs: in_types,
            results: out_types,
        }),
    );

    verify_candidate(&candidate, verify_shapes).then_some(candidate)
}

fn chunk_ranges(len: usize, n: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(n);
    for i in 0..n {
        let start = i * len / n;
        let end = (i + 1) * len / n;
        if start < end {
            ranges.push((start, end));
        }
    }
    ranges
}

/// Runs Zeller's `ddmin` algorithm over `0..len`, calling `build_and_test(&keep_indices)`.
///
/// `build_and_test` returns:
/// - `Ok(Some(new_len))` if the candidate was valid and interesting (already committed),
/// - `Ok(None)` if the candidate was invalid or not interesting.
fn run_ddmin_loop<F>(
    mut len: usize,
    allow_empty: bool,
    steps_evaluated: &mut usize,
    max_steps: usize,
    hit_max_steps: &mut bool,
    mut build_and_test: F,
) -> Result<()>
where
    F: FnMut(&[usize], &mut usize) -> Result<Option<usize>>,
{
    if len == 0 {
        return Ok(());
    }
    if len == 1 {
        if allow_empty {
            if *steps_evaluated >= max_steps {
                *hit_max_steps = true;
                return Ok(());
            }
            let _ = build_and_test(&[], steps_evaluated)?;
        }
        return Ok(());
    }

    let mut n = 2usize;
    loop {
        if len == 0 {
            break;
        }
        if len == 1 {
            if allow_empty {
                if *steps_evaluated >= max_steps {
                    *hit_max_steps = true;
                    break;
                }
                let _ = build_and_test(&[], steps_evaluated)?;
            }
            break;
        }
        let ranges = chunk_ranges(len, n);
        let mut reduced = false;

        // 1. Try reducing directly to one chunk.
        for &(start, end) in &ranges {
            if *steps_evaluated >= max_steps {
                *hit_max_steps = true;
                return Ok(());
            }
            let subset: Vec<usize> = (start..end).collect();
            if let Some(new_len) = build_and_test(&subset, steps_evaluated)? {
                len = new_len;
                n = 2;
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }

        // 2. Try complements (skip when n == 2 since complements equal the chunks tested above).
        if n > 2 {
            for &(start, end) in &ranges {
                if *steps_evaluated >= max_steps {
                    *hit_max_steps = true;
                    return Ok(());
                }
                let complement: Vec<usize> = (0..start).chain(end..len).collect();
                if complement.is_empty() && !allow_empty {
                    continue;
                }
                if let Some(new_len) = build_and_test(&complement, steps_evaluated)? {
                    len = new_len;
                    n = (n - 1).max(2);
                    reduced = true;
                    break;
                }
            }
            if reduced {
                continue;
            }
        }

        // 3. Increase granularity until single-element chunks are exhausted.
        if n < len {
            n = (n * 2).min(len);
        } else {
            break;
        }
    }
    Ok(())
}

/// Outcome returned by an interestingness predicate with optional diagnostic context on failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterestingnessResult {
    /// Candidate reproduces the target failure.
    Interesting,
    /// Candidate does not reproduce the target failure, with an optional diagnostic detail.
    NotInteresting(Option<String>),
}

/// Iteratively reduces `initial` using `ddmin` over functions and operations, keeping only
/// candidates that pass `verify_strict()` (and optional shape checks) and satisfy
/// `is_interesting`.
///
/// Fails fast without modifying or emitting output if `initial` itself does not satisfy
/// `is_interesting`.
pub fn ddmin_reduce_module<F>(
    initial: &Module,
    config: &ReduceConfig,
    mut is_interesting: F,
) -> Result<(Module, ReduceReport)>
where
    F: FnMut(&Module) -> Result<bool>,
{
    ddmin_reduce_module_with_diagnostics(initial, config, |cand, _is_baseline| {
        if is_interesting(cand)? {
            Ok(InterestingnessResult::Interesting)
        } else {
            Ok(InterestingnessResult::NotInteresting(None))
        }
    })
}

/// Like [`ddmin_reduce_module`], accepting a predicate that receives `(candidate, is_baseline)`
/// and returns [`InterestingnessResult`] so baseline failures can surface detailed diagnostics
/// (exit code, signal, timeout duration, and captured command output).
pub fn ddmin_reduce_module_with_diagnostics<F>(
    initial: &Module,
    config: &ReduceConfig,
    mut check_interesting: F,
) -> Result<(Module, ReduceReport)>
where
    F: FnMut(&Module, bool) -> Result<InterestingnessResult>,
{
    let initial_ops = count_compute_ops(initial);
    let initial_functions = initial.functions().len();

    if config.log_progress {
        eprintln!(
            "[castforge:reduce] checking baseline ({initial_functions} func(s), \
             {initial_ops} compute op(s))"
        );
    }

    match check_interesting(initial, true)? {
        InterestingnessResult::Interesting => {}
        InterestingnessResult::NotInteresting(Some(detail)) => {
            anyhow::bail!("Initial module does not reproduce the failure: {detail}");
        }
        InterestingnessResult::NotInteresting(None) => {
            anyhow::bail!(
                "Initial module does not reproduce the failure (interestingness test returned \
                 non-zero or timed out)"
            );
        }
    }

    let mut current = initial.clone();
    let mut steps_evaluated = 0usize;
    let mut reductions_accepted = 0usize;
    let mut hit_max_steps = false;

    // Phase 1: Reduce unused / unnecessary functions via ddmin.
    let num_funcs = current.functions().len();
    if num_funcs > 1 {
        run_ddmin_loop(
            num_funcs,
            false,
            &mut steps_evaluated,
            config.max_steps,
            &mut hit_max_steps,
            |keep_fn_indices, steps| {
                let Some(cand) = build_reduced_functions_candidate(
                    &current,
                    keep_fn_indices,
                    config.verify_shapes,
                ) else {
                    return Ok(None);
                };
                *steps += 1;
                if matches!(
                    check_interesting(&cand, false)?,
                    InterestingnessResult::Interesting
                ) {
                    let old_funcs = current.functions().len();
                    let new_funcs = cand.functions().len();
                    let new_ops = count_compute_ops(&cand);
                    current = cand;
                    reductions_accepted += 1;
                    if config.log_progress {
                        eprintln!(
                            "[castforge:reduce] step {}/{} | funcs: {} -> {} | ops: {} (accepted)",
                            *steps, config.max_steps, old_funcs, new_funcs, new_ops
                        );
                    }
                    Ok(Some(new_funcs))
                } else {
                    Ok(None)
                }
            },
        )?;
    }

    // Phase 2: Reduce compute operations inside each remaining function's blocks via ddmin.
    let remaining_funcs = current.functions().len();
    for fn_idx in 0..remaining_funcs {
        if hit_max_steps {
            break;
        }
        let num_blocks = {
            let fn_id = current.functions()[fn_idx];
            current.ops[fn_id]
                .regions
                .first()
                .map(|&rid| current.regions[rid].blocks.len())
                .unwrap_or(0)
        };
        for blk_idx in 0..num_blocks {
            if hit_max_steps {
                break;
            }
            let num_ops = {
                let fn_id = current.functions()[fn_idx];
                let reg_id = current.ops[fn_id].regions[0];
                let blk_id = current.regions[reg_id].blocks[blk_idx];
                current.blocks[blk_id]
                    .ops
                    .iter()
                    .filter(|&&op_id| !current.ops[op_id].is_terminator())
                    .count()
            };
            if num_ops == 0 {
                continue;
            }
            run_ddmin_loop(
                num_ops,
                true,
                &mut steps_evaluated,
                config.max_steps,
                &mut hit_max_steps,
                |keep_op_indices, steps| {
                    let Some(cand) = build_reduced_block_candidate(
                        &current,
                        fn_idx,
                        blk_idx,
                        keep_op_indices,
                        config.verify_shapes,
                    ) else {
                        return Ok(None);
                    };
                    *steps += 1;
                    if matches!(
                        check_interesting(&cand, false)?,
                        InterestingnessResult::Interesting
                    ) {
                        let old_total = count_compute_ops(&current);
                        let new_total = count_compute_ops(&cand);
                        current = cand;
                        reductions_accepted += 1;
                        if config.log_progress {
                            eprintln!(
                                "[castforge:reduce] step {}/{} | ops: {} -> {} (accepted)",
                                *steps, config.max_steps, old_total, new_total
                            );
                        }
                        Ok(Some(keep_op_indices.len()))
                    } else {
                        Ok(None)
                    }
                },
            )?;
        }
    }

    let final_ops = count_compute_ops(&current);
    let final_functions = current.functions().len();
    if config.log_progress {
        let budget_note = if hit_max_steps {
            " (max-steps budget reached)"
        } else {
            ""
        };
        eprintln!(
            "[castforge:reduce] finished{budget_note} | funcs: {initial_functions} -> \
             {final_functions} | ops: {initial_ops} -> {final_ops} | steps: {steps_evaluated} \
             (accepted: {reductions_accepted})"
        );
    }

    Ok((
        current,
        ReduceReport {
            initial_ops,
            final_ops,
            initial_functions,
            final_functions,
            steps_evaluated,
            reductions_accepted,
            hit_max_steps,
        },
    ))
}
