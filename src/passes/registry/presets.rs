//! Standard compiler optimization level presets (`O1`, `O2`, `O3`).

use crate::ir::Module;
use crate::passes::{
    CanonicalizePass, FlattenElementwisePass, FoldWeightsPass, FuseActivationsPass, FuseAddMaxPass,
    FuseAttentionPass, FuseGemmPass, FuseNormPass, FuseReshapeEpiloguePass, InjectKvCachePass,
    InlineCallsPass, LowerPagedAttentionPass, MergeWeightsPass, OptimizeMemoryPass, Pass,
    PassResult, PromoteNarrowAccumulatorsPass, ShardDistributedPass, SimplifyAlgebraicPass,
    SinkTransposesPass, SpecializeShapesPass, TopologicalSortPass,
};
use anyhow::Result;
use indexmap::IndexMap;

/// Level 1 Optimization Preset (`O1`):
/// Runs inlining, constant folding, LICM, GVN/CSE, view folding, canonicalization, DCE, and
/// topological sort.
pub struct OptO1Pass;

impl Pass for OptO1Pass {
    fn name(&self) -> &'static str {
        "O1"
    }

    fn description(&self) -> &'static str {
        "Preset O1: Inlining, simplify-algebraic, LICM, CSE/GVN, fold-views, canonicalize, dce"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "inline-calls",
            "simplify-algebraic",
            "cse",
            "fold-views",
            "canonicalize",
            "dce",
            "topological-sort",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let steps = [
            InlineCallsPass.run(module)?,
            CanonicalizePass::default().run(module)?,
            TopologicalSortPass::default().run(module)?,
        ];
        Ok(PassResult::aggregate(self.name(), &steps))
    }

    fn expand_for_trace(&self) -> Option<Vec<Box<dyn Pass>>> {
        Some(vec![
            Box::new(InlineCallsPass),
            Box::new(CanonicalizePass::default()),
            Box::new(TopologicalSortPass::default()),
        ])
    }
}

/// Level 2 Optimization Preset (`O2`):
/// Runs `O1` followed by weight folding (`merge-weights(method=lora)`, `fold-weights`),
/// unified macro-fusions (`fuse-norm`, `fuse-attention`, `fuse-activations`, `fuse-softmax`,
/// `fuse-gemm`, `fuse-elementwise`), and post-fusion cleanup.
pub struct OptO2Pass;

impl OptO2Pass {
    pub(crate) fn run_with_options(
        &self,
        module: &mut Module,
        pack_horizontal_weights: bool,
    ) -> Result<PassResult> {
        let steps = [
            OptO1Pass.run(module)?,
            MergeWeightsPass {
                method: "lora".to_string(),
                alpha: 1.0,
                ..Default::default()
            }
            .run(module)?,
            FoldWeightsPass {
                mode: "batchnorm".to_string(),
                ..Default::default()
            }
            .run(module)?,
            FuseNormPass::default().run(module)?,
            FuseAttentionPass {
                kind: "rope".to_string(),
                ..Default::default()
            }
            .run(module)?,
            FuseActivationsPass {
                kind: "gated_mlp".to_string(),
                pack_horizontal_weights,
                ..Default::default()
            }
            .run(module)?,
            FuseAttentionPass {
                kind: "sdpa".to_string(),
                ..Default::default()
            }
            .run(module)?,
            FuseGemmPass {
                pack_horizontal_weights,
                ..Default::default()
            }
            .run(module)?,
            FuseAddMaxPass.run(module)?,
            CanonicalizePass::default().run(module)?,
        ];
        Ok(PassResult::aggregate(self.name(), &steps))
    }

    pub(crate) fn expand_for_trace_with_options(
        pack_horizontal_weights: bool,
    ) -> Vec<Box<dyn Pass>> {
        vec![
            Box::new(OptO1Pass),
            Box::new(MergeWeightsPass {
                method: "lora".to_string(),
                alpha: 1.0,
                ..Default::default()
            }),
            Box::new(FoldWeightsPass {
                mode: "batchnorm".to_string(),
                ..Default::default()
            }),
            Box::new(FuseNormPass::default()),
            Box::new(FuseAttentionPass {
                kind: "rope".to_string(),
                ..Default::default()
            }),
            Box::new(FuseActivationsPass {
                kind: "gated_mlp".to_string(),
                pack_horizontal_weights,
                ..Default::default()
            }),
            Box::new(FuseAttentionPass {
                kind: "sdpa".to_string(),
                ..Default::default()
            }),
            Box::new(FuseGemmPass {
                pack_horizontal_weights,
                ..Default::default()
            }),
            Box::new(FuseAddMaxPass),
            Box::new(CanonicalizePass::default()),
        ]
    }
}

impl Pass for OptO2Pass {
    fn name(&self) -> &'static str {
        "O2"
    }

    fn description(&self) -> &'static str {
        "Preset O2: O1 + LoRA/BatchNorm weight folding + unified Transformer/GEMM fusions"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "O1",
            "fold-views",
            "merge-weights",
            "fold-weights",
            "fuse-norm",
            "fuse-attention",
            "fuse-activations",
            "fuse-softmax",
            "fuse-gemm",
            "fuse-elementwise",
            "canonicalize",
            "dce",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        self.run_with_options(module, false)
    }

    fn expand_for_trace(&self) -> Option<Vec<Box<dyn Pass>>> {
        Some(Self::expand_for_trace_with_options(false))
    }
}

/// Level 3 Optimization Preset (`O3`):
/// Runs symbolic/dynamic shape specialization, `O2` operator fusions, `fuse-activations(kind=moe)`,
/// `simplify-algebraic(fuse_fma=true)`, `shard-distributed`, `optimize-memory`,
/// `fold-weights(mode=pack)`, and peak-memory topological sorting.
pub struct OptO3Pass {
    pub preset_name: &'static str,
    pub default_dim: i64,
    pub bindings: IndexMap<String, i64>,
}

impl Default for OptO3Pass {
    fn default() -> Self {
        Self {
            preset_name: "O3",
            default_dim: 1,
            bindings: IndexMap::new(),
        }
    }
}

impl Pass for OptO3Pass {
    fn name(&self) -> &'static str {
        self.preset_name
    }

    fn description(&self) -> &'static str {
        "Preset O3: Shape specialization + O2 + MoE/FMA/zero-copy + weight packing + arena"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "specialize-shapes",
            "O2",
            "fuse-activations",
            "simplify-algebraic",
            "shard-distributed",
            "fold-weights",
            "optimize-memory",
            "topological-sort",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut spec_pass = SpecializeShapesPass {
            default_dim: self.default_dim,
            bindings: self.bindings.clone(),
            batch: None,
            buckets: None,
            token_prune_ratio: None,
            preserve_unbound: false,
        };
        let steps = vec![
            spec_pass.run(module)?,
            OptO2Pass.run_with_options(module, true)?,
            FuseActivationsPass {
                kind: "moe".to_string(),
                ..Default::default()
            }
            .run(module)?,
            SimplifyAlgebraicPass {
                fold_constants: true,
                include_conditional: true,
                egraph: true,
                fuse_fma: true,
            }
            .run(module)?,
            ShardDistributedPass {
                mode: "coalesce".to_string(),
                ..Default::default()
            }
            .run(module)?,
            FoldWeightsPass {
                mode: "pack".to_string(),
                ..Default::default()
            }
            .run(module)?,
            OptimizeMemoryPass {
                mode: "all".to_string(),
                ..Default::default()
            }
            .run(module)?,
            TopologicalSortPass::default().run(module)?,
        ];
        Ok(PassResult::aggregate(self.name(), &steps))
    }

    fn expand_for_trace(&self) -> Option<Vec<Box<dyn Pass>>> {
        let mut children: Vec<Box<dyn Pass>> = vec![Box::new(SpecializeShapesPass {
            default_dim: self.default_dim,
            bindings: self.bindings.clone(),
            batch: None,
            buckets: None,
            token_prune_ratio: None,
            preserve_unbound: false,
        })];
        children.extend(OptO2Pass::expand_for_trace_with_options(true));
        children.extend::<[Box<dyn Pass>; 6]>([
            Box::new(FuseActivationsPass {
                kind: "moe".to_string(),
                ..Default::default()
            }),
            Box::new(SimplifyAlgebraicPass {
                fold_constants: true,
                include_conditional: true,
                egraph: true,
                fuse_fma: true,
            }),
            Box::new(ShardDistributedPass {
                mode: "coalesce".to_string(),
                ..Default::default()
            }),
            Box::new(FoldWeightsPass {
                mode: "pack".to_string(),
                ..Default::default()
            }),
            Box::new(OptimizeMemoryPass {
                mode: "all".to_string(),
                ..Default::default()
            }),
            Box::new(TopologicalSortPass::default()),
        ]);
        Some(children)
    }
}

/// Unified serving IR optimization pass (`optimize-serving`):
/// Orchestrates core StableHLO serving-oriented passes (`sink-transposes`,
/// `flatten-elementwise`, `fuse-reshape-epilogue`, `promote-narrow-accumulators`,
/// `inject-kv-cache`, and `lower-paged-attention`).
pub struct OptimizeServingPass {
    /// Execution mode (`"all"`, `"layout"`, `"precision"`, or `"kv"`).
    pub mode: String,
}

impl Default for OptimizeServingPass {
    fn default() -> Self {
        Self {
            mode: "all".to_string(),
        }
    }
}

impl Pass for OptimizeServingPass {
    fn name(&self) -> &'static str {
        "optimize-serving"
    }

    fn description(&self) -> &'static str {
        "Unified serving pass (mode=all|layout|precision|kv)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mode = self.mode.as_str();
        let run_all = mode.is_empty() || mode == "all";
        let mut steps = Vec::new();

        if run_all || mode == "layout" {
            steps.push(SinkTransposesPass.run(module)?);
            steps.push(FlattenElementwisePass.run(module)?);
            steps.push(FuseReshapeEpiloguePass.run(module)?);
        }
        if run_all || mode == "precision" {
            steps.push(PromoteNarrowAccumulatorsPass.run(module)?);
        }
        if run_all || mode == "kv" {
            steps.push(InjectKvCachePass::default().run(module)?);
            steps.push(LowerPagedAttentionPass::default().run(module)?);
        }

        Ok(PassResult::aggregate(self.name(), &steps))
    }

    fn expand_for_trace(&self) -> Option<Vec<Box<dyn Pass>>> {
        let mode = self.mode.as_str();
        let run_all = mode.is_empty() || mode == "all";
        let mut children: Vec<Box<dyn Pass>> = Vec::new();

        if run_all || mode == "layout" {
            children.push(Box::new(SinkTransposesPass));
            children.push(Box::new(FlattenElementwisePass));
            children.push(Box::new(FuseReshapeEpiloguePass));
        }
        if run_all || mode == "precision" {
            children.push(Box::new(PromoteNarrowAccumulatorsPass));
        }
        if run_all || mode == "kv" {
            children.push(Box::new(InjectKvCachePass::default()));
            children.push(Box::new(LowerPagedAttentionPass::default()));
        }

        Some(children)
    }
}
