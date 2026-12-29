//! Shared epilogue helper functions for fusion passes.

use crate::ir::Module;
use crate::passes::{DeadCodeEliminationPass, Pass, PassResult};
use anyhow::Result;

/// Runs optional SSA-only dead code elimination and constructs the final [`PassResult`]
/// for a fusion pass.
pub(super) fn finalize_fusion_pass(
    module: &mut Module,
    pass_name: &str,
    created: usize,
    modified: usize,
    mut removed: usize,
    run_dce: bool,
    changed: bool,
) -> Result<PassResult> {
    if run_dce {
        let dce_res = DeadCodeEliminationPass::ssa_only().run(module)?;
        removed += dce_res.ops_removed;
    }
    Ok(PassResult {
        pass_name: pass_name.to_string(),
        changed,
        ops_removed: removed,
        ops_modified: modified,
        ops_created: created,
    })
}
