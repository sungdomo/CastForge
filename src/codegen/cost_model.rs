//! Roofline, FLOPs, and memory bandwidth cost model for CastForge IR modules.

use super::table_format::{format_result_cell, format_scaled_ns, write_seven_col_table};
use crate::codegen::memory_plan::build_memory_plan;
use crate::ir::{Attribute, BlockId, Dim, Module, OpId, ValueId};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Hardware Roofline parameters used to classify operations as compute- or memory-bound.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardwareRoofline {
    /// Peak compute throughput in GFLOP/s (10^9 FLOP/s, equivalent to FLOP/ns).
    pub peak_gflops: f64,
    /// Peak memory bandwidth in GB/s (10^9 Bytes/s, equivalent to Bytes/ns).
    pub peak_bandwidth_gbps: f64,
}

impl Default for HardwareRoofline {
    fn default() -> Self {
        Self {
            peak_gflops: 1000.0,
            peak_bandwidth_gbps: 100.0,
        }
    }
}

impl HardwareRoofline {
    /// Creates a custom hardware roofline configuration.
    pub fn new(peak_gflops: f64, peak_bandwidth_gbps: f64) -> Self {
        Self {
            peak_gflops: peak_gflops.max(1e-3),
            peak_bandwidth_gbps: peak_bandwidth_gbps.max(1e-3),
        }
    }

    /// Returns the Roofline ridge point in FLOPs/Byte (`peak_gflops / peak_bandwidth_gbps`).
    pub fn ridge_point(&self) -> f64 {
        self.peak_gflops / self.peak_bandwidth_gbps.max(1e-9)
    }

    /// Returns `true` if both Roofline profiles have finite, equal compute and bandwidth limits.
    ///
    /// Non-finite values (`NaN`, infinities) never match and never panic.
    pub fn matches(&self, other: &Self) -> bool {
        self.peak_gflops.is_finite()
            && other.peak_gflops.is_finite()
            && self.peak_bandwidth_gbps.is_finite()
            && other.peak_bandwidth_gbps.is_finite()
            && self.peak_gflops == other.peak_gflops
            && self.peak_bandwidth_gbps == other.peak_bandwidth_gbps
    }

    /// Creates a pre-configured [`HardwareRoofline`] for a named CPU or GPU architecture profile.
    pub fn for_arch(arch: &str) -> Self {
        match arch.trim().to_ascii_lowercase().as_str() {
            "x86_64-avx512" | "avx512" | "avx-512" => Self::new(2048.0, 200.0),
            "x86_64-avx2" | "x86_64" | "avx2" => Self::new(1024.0, 100.0),
            "aarch64-sve" | "sve" | "sve2" | "armv9" => Self::new(1536.0, 160.0),
            "aarch64-neon" | "aarch64" | "arm64" | "neon" => Self::new(768.0, 100.0),
            "metal-apple" | "apple-m-series" | "metal" | "msl" | "m1" | "m2" | "m3" | "m3-max"
            | "m4" => Self::new(14000.0, 400.0),
            "cuda-sm80" | "nvidia-ampere" | "cuda" | "a100" | "sm80" => Self::new(19500.0, 1555.0),
            "nvidia-hopper" | "hopper" | "sm90" | "h100" => Self::new(67000.0, 3350.0),
            "nvidia-blackwell" | "blackwell" | "sm100" | "b200" => Self::new(140000.0, 8000.0),
            "rocm-gfx90a" | "amd-cdna3" | "hip" | "rocm" | "mi250" | "mi300" | "mi300x" => {
                Self::new(45000.0, 3200.0)
            }
            "riscv64-rvv" | "riscv64" | "rvv" => Self::new(512.0, 64.0),
            "wasm32-simd128" | "wasm32" | "wasm" => Self::new(256.0, 32.0),
            _ => Self::default(),
        }
    }
}

/// Roofline bottleneck classification for an operation or module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BottleneckKind {
    /// Arithmetic intensity is at or above the hardware ridge point.
    ComputeBound,
    /// Arithmetic intensity is below the hardware ridge point.
    MemoryBound,
    /// Compile-time metadata or terminator with zero runtime traffic.
    MetadataOnly,
}

impl std::fmt::Display for BottleneckKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ComputeBound => write!(f, "Compute-Bound"),
            Self::MemoryBound => write!(f, "Memory-Bound"),
            Self::MetadataOnly => write!(f, "Metadata-Only"),
        }
    }
}

/// Cost and Roofline metrics for a single IR operation.
#[derive(Debug, Clone, Serialize)]
pub struct OpCostProfile {
    pub op_name: String,
    pub result_name: String,
    pub flops: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub arithmetic_intensity: f64,
    pub bottleneck: BottleneckKind,
    pub estimated_ns: f64,
}

impl OpCostProfile {
    /// Total memory traffic (`bytes_read + bytes_written`) for this operation.
    pub fn total_bytes(&self) -> u64 {
        self.bytes_read + self.bytes_written
    }
}

/// Whole-module FLOPs, memory traffic, arithmetic intensity, and Roofline summary.
#[derive(Debug, Clone, Serialize)]
pub struct ModuleCostReport {
    pub roofline: HardwareRoofline,
    pub ops: Vec<OpCostProfile>,
    pub total_flops: u64,
    pub total_bytes_read: u64,
    pub total_bytes_written: u64,
    pub total_memory_traffic_bytes: u64,
    pub arithmetic_intensity: f64,
    pub overall_bottleneck: BottleneckKind,
    pub estimated_latency_ns: f64,
    pub peak_activation_bytes: usize,
    pub naive_activation_bytes: usize,
    pub total_constant_bytes: usize,
    pub compute_bound_ops: usize,
    pub memory_bound_ops: usize,
}

fn format_scaled_count(val: u64) -> String {
    if val >= 1_000_000_000 {
        format!("{:.2}G", val as f64 / 1e9)
    } else if val >= 1_000_000 {
        format!("{:.2}M", val as f64 / 1e6)
    } else if val >= 1_000 {
        format!("{:.2}K", val as f64 / 1e3)
    } else {
        val.to_string()
    }
}

fn format_scaled_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.2} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

impl ModuleCostReport {
    /// Renders a human-readable Roofline & cost summary table.
    pub fn summary_table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Roofline Target: {:.1} GFLOP/s | {:.1} GB/s (Ridge: {:.2} FLOP/Byte)",
            self.roofline.peak_gflops,
            self.roofline.peak_bandwidth_gbps,
            self.roofline.ridge_point()
        );

        let headers = [
            "Result",
            "Operation",
            "FLOPs",
            "Traffic",
            "AI (F/B)",
            "Latency",
            "Bottleneck",
        ];
        let rows: Vec<[String; 7]> = self
            .ops
            .iter()
            .filter(|op| op.bottleneck != BottleneckKind::MetadataOnly)
            .map(|op| {
                [
                    format_result_cell(&op.result_name),
                    op.op_name.clone(),
                    format_scaled_count(op.flops),
                    format_scaled_bytes(op.total_bytes()),
                    format!("{:.2}", op.arithmetic_intensity),
                    format_scaled_ns(op.estimated_ns),
                    op.bottleneck.to_string(),
                ]
            })
            .collect();

        write_seven_col_table(
            &mut out,
            headers,
            &rows,
            "(no runtime compute or memory operations; all operations are metadata-only)",
        );
        let _ = writeln!(
            out,
            "Total FLOPs: {} | Traffic: {} B | AI: {:.2} FLOP/B | {} | Est: {}",
            self.total_flops,
            self.total_memory_traffic_bytes,
            self.arithmetic_intensity,
            self.overall_bottleneck,
            format_scaled_ns(self.estimated_latency_ns)
        );
        let _ = writeln!(
            out,
            "Arena Workspace: {} B (Naive: {} B, Constants: {} B)",
            self.peak_activation_bytes, self.naive_activation_bytes, self.total_constant_bytes
        );
        out
    }
}

fn is_private_func(module: &Module, func_id: OpId) -> bool {
    module.ops[func_id]
        .attributes
        .get("sym_visibility")
        .and_then(|a| a.as_str())
        == Some("private")
}

fn func_sym_name(module: &Module, func_id: OpId) -> &str {
    match module.ops[func_id].attributes.get("sym_name") {
        Some(Attribute::SymbolRef(s)) | Some(Attribute::String(s)) => s.trim_start_matches('@'),
        _ => "",
    }
}

fn collect_block_op_profiles(
    module: &Module,
    block_id: BlockId,
    roofline: &HardwareRoofline,
    visited_funcs: &mut HashSet<OpId>,
    callee_flops_cache: &mut HashMap<OpId, u64>,
    ops: &mut Vec<OpCostProfile>,
) {
    let op_ids = module.blocks[block_id].ops.clone();
    for op_id in op_ids {
        let mut saw_cycle = false;
        let profile = profile_single_op_with_visited(
            module,
            op_id,
            roofline,
            visited_funcs,
            callee_flops_cache,
            &mut saw_cycle,
        );
        ops.push(profile);
        let sub_regions = module.ops[op_id].regions.clone();
        for sub_reg in sub_regions {
            if let Some(reg) = module.regions.get(sub_reg) {
                let sub_blocks = reg.blocks.clone();
                for sub_blk in sub_blocks {
                    collect_block_op_profiles(
                        module,
                        sub_blk,
                        roofline,
                        visited_funcs,
                        callee_flops_cache,
                        ops,
                    );
                }
            }
        }
    }
}

fn sum_block_flops(
    module: &Module,
    block_id: BlockId,
    roofline: &HardwareRoofline,
    visited_funcs: &mut HashSet<OpId>,
    callee_flops_cache: &mut HashMap<OpId, u64>,
    saw_cycle: &mut bool,
) -> u64 {
    let mut flops = 0u64;
    let op_ids = module.blocks[block_id].ops.clone();
    for op_id in op_ids {
        let profile = profile_single_op_with_visited(
            module,
            op_id,
            roofline,
            visited_funcs,
            callee_flops_cache,
            saw_cycle,
        );
        flops = flops.saturating_add(profile.flops);
        let sub_regions = module.ops[op_id].regions.clone();
        for sub_reg in sub_regions {
            if let Some(reg) = module.regions.get(sub_reg) {
                let sub_blocks = reg.blocks.clone();
                for sub_blk in sub_blocks {
                    flops = flops.saturating_add(sum_block_flops(
                        module,
                        sub_blk,
                        roofline,
                        visited_funcs,
                        callee_flops_cache,
                        saw_cycle,
                    ));
                }
            }
        }
    }
    flops
}

/// Analyzes `module` using the default [`HardwareRoofline`].
pub fn analyze_module_cost(module: &Module) -> ModuleCostReport {
    analyze_module_cost_with_roofline(module, &HardwareRoofline::default())
}

/// Analyzes `module` FLOPs, memory traffic, and Roofline bottlenecks for `roofline`.
pub fn analyze_module_cost_with_roofline(
    module: &Module,
    roofline: &HardwareRoofline,
) -> ModuleCostReport {
    let mem_plan = build_memory_plan(module);
    let mut ops = Vec::new();
    let mut total_flops = 0u64;
    let mut total_bytes_read = 0u64;
    let mut total_bytes_written = 0u64;
    let mut estimated_latency_ns = 0.0f64;
    let mut compute_bound_ops = 0usize;
    let mut memory_bound_ops = 0usize;

    let all_funcs = module.functions();
    let entry_funcs: Vec<OpId> = all_funcs
        .iter()
        .copied()
        .filter(|&fid| !is_private_func(module, fid))
        .collect();
    let top_level_funcs = if entry_funcs.is_empty() {
        all_funcs
    } else {
        entry_funcs
    };

    let mut callee_flops_cache: HashMap<OpId, u64> = HashMap::new();
    for func_id in top_level_funcs {
        let mut visited_funcs = HashSet::new();
        visited_funcs.insert(func_id);
        let regions = module.ops[func_id].regions.clone();
        for reg_id in regions {
            if let Some(reg) = module.regions.get(reg_id) {
                let blocks = reg.blocks.clone();
                for block_id in blocks {
                    collect_block_op_profiles(
                        module,
                        block_id,
                        roofline,
                        &mut visited_funcs,
                        &mut callee_flops_cache,
                        &mut ops,
                    );
                }
            }
        }
    }

    for profile in &ops {
        total_flops = total_flops.saturating_add(profile.flops);
        total_bytes_read += profile.bytes_read;
        total_bytes_written += profile.bytes_written;
        estimated_latency_ns += profile.estimated_ns;
        match profile.bottleneck {
            BottleneckKind::ComputeBound => compute_bound_ops += 1,
            BottleneckKind::MemoryBound => memory_bound_ops += 1,
            BottleneckKind::MetadataOnly => {}
        }
    }

    let total_memory_traffic_bytes = total_bytes_read + total_bytes_written;
    let arithmetic_intensity = if total_memory_traffic_bytes > 0 {
        total_flops as f64 / total_memory_traffic_bytes as f64
    } else {
        0.0
    };
    let overall_bottleneck = if total_flops == 0 && total_memory_traffic_bytes == 0 {
        BottleneckKind::MetadataOnly
    } else if arithmetic_intensity >= roofline.ridge_point() {
        BottleneckKind::ComputeBound
    } else {
        BottleneckKind::MemoryBound
    };

    ModuleCostReport {
        roofline: *roofline,
        ops,
        total_flops,
        total_bytes_read,
        total_bytes_written,
        total_memory_traffic_bytes,
        arithmetic_intensity,
        overall_bottleneck,
        estimated_latency_ns,
        peak_activation_bytes: mem_plan.total_activation_bytes,
        naive_activation_bytes: mem_plan.naive_activation_bytes,
        total_constant_bytes: mem_plan.total_constant_bytes,
        compute_bound_ops,
        memory_bound_ops,
    }
}

fn value_bytes(module: &Module, val_id: ValueId) -> u64 {
    let Some(t) = module.values[val_id].ty.as_tensor() else {
        return 0;
    };
    let elems = t.num_elements().unwrap_or(1).max(1) as u64;
    (elems * t.dtype.bit_width() as u64).div_ceil(8)
}

fn value_elems(module: &Module, val_id: ValueId) -> u64 {
    module.values[val_id]
        .ty
        .as_tensor()
        .and_then(|t| t.num_elements())
        .unwrap_or(1)
        .max(1) as u64
}

fn static_dims(module: &Module, val_id: ValueId) -> Vec<u64> {
    module.values[val_id]
        .ty
        .as_tensor()
        .map(|t| {
            t.shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n > 0 => *n as u64,
                    _ => 1,
                })
                .collect()
        })
        .unwrap_or_default()
}

fn profile_single_op_with_visited(
    module: &Module,
    op_id: OpId,
    roofline: &HardwareRoofline,
    visited_funcs: &mut HashSet<OpId>,
    callee_flops_cache: &mut HashMap<OpId, u64>,
    saw_cycle: &mut bool,
) -> OpCostProfile {
    let op = &module.ops[op_id];
    let (full_name, short_str) = if op.name.name == "composite" {
        if let Some(Attribute::String(comp_name)) = op.attributes.get("name") {
            let short = comp_name
                .rsplit_once('.')
                .map(|(_, s)| s.to_string())
                .unwrap_or_else(|| comp_name.clone());
            (comp_name.clone(), short)
        } else {
            (op.name.full_name(), op.name.name.clone())
        }
    } else if op.is_op("func", "call") {
        let callee = match op.attributes.get("callee") {
            Some(Attribute::SymbolRef(s)) | Some(Attribute::String(s)) => {
                s.trim_start_matches('@').to_string()
            }
            _ => "callee".to_string(),
        };
        (format!("func.call(@{callee})"), "call".to_string())
    } else {
        (op.name.full_name(), op.name.name.clone())
    };
    let short = short_str.as_str();
    let result_name = op
        .results
        .first()
        .and_then(|&r| module.values[r].ssa_name.clone())
        .unwrap_or_else(|| "()".to_string());

    if short == "constant" || short == "return" {
        return OpCostProfile {
            op_name: full_name,
            result_name,
            flops: 0,
            bytes_read: 0,
            bytes_written: 0,
            arithmetic_intensity: 0.0,
            bottleneck: BottleneckKind::MetadataOnly,
            estimated_ns: 0.0,
        };
    }

    let active_operands: &[ValueId] = if short == "fused_matmul_epilogue" {
        let epilogue = match op.attributes.get("epilogue") {
            Some(Attribute::String(s)) => s.as_str(),
            _ => "bias",
        };
        if epilogue == "bias_relu" && op.operands.len() > 3 {
            &op.operands[..3]
        } else {
            &op.operands
        }
    } else {
        &op.operands
    };
    let bytes_read: u64 = active_operands
        .iter()
        .map(|&v| value_bytes(module, v))
        .sum();
    let bytes_written: u64 = op.results.iter().map(|&v| value_bytes(module, v)).sum();
    let out_elems = op
        .results
        .first()
        .map(|&r| value_elems(module, r))
        .unwrap_or(0);

    let flops = match short {
        "call" => {
            let callee_sym = match op.attributes.get("callee") {
                Some(Attribute::SymbolRef(s)) | Some(Attribute::String(s)) => {
                    s.trim_start_matches('@')
                }
                _ => "",
            };
            let mut callee_flops = 0u64;
            let mut found_body = false;
            let mut cycle_detected = false;
            for fn_id in module.functions() {
                if func_sym_name(module, fn_id) == callee_sym {
                    let has_body = module.ops[fn_id].regions.iter().any(|&r| {
                        module
                            .regions
                            .get(r)
                            .is_some_and(|reg| !reg.blocks.is_empty())
                    });
                    if !has_body {
                        continue;
                    }
                    found_body = true;
                    if let Some(&cached) = callee_flops_cache.get(&fn_id) {
                        callee_flops = cached;
                        break;
                    }
                    if !visited_funcs.insert(fn_id) {
                        cycle_detected = true;
                        *saw_cycle = true;
                        break;
                    }
                    let mut sub_cycle = false;
                    let regions = module.ops[fn_id].regions.clone();
                    for reg_id in regions {
                        if let Some(reg) = module.regions.get(reg_id) {
                            let blocks = reg.blocks.clone();
                            for blk in blocks {
                                callee_flops = callee_flops.saturating_add(sum_block_flops(
                                    module,
                                    blk,
                                    roofline,
                                    visited_funcs,
                                    callee_flops_cache,
                                    &mut sub_cycle,
                                ));
                            }
                        }
                    }
                    visited_funcs.remove(&fn_id);
                    if sub_cycle {
                        *saw_cycle = true;
                    } else {
                        callee_flops_cache.insert(fn_id, callee_flops);
                    }
                    break;
                }
            }
            if found_body || cycle_detected {
                callee_flops
            } else {
                out_elems
            }
        }
        "dot_general" | "fused_matmul_bias" | "fused_matmul_epilogue" | "fused_qmatmul" => {
            let lhs_dims = op
                .operands
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let k = lhs_dims.last().copied().unwrap_or(1);
            let mut gemm_flops = 2 * out_elems * k;
            if short == "fused_matmul_bias" {
                gemm_flops += out_elems;
            } else if short == "fused_matmul_epilogue" || short == "fused_qmatmul" {
                if op.operands.len() >= 3 {
                    gemm_flops += out_elems;
                }
                let epilogue = match op.attributes.get("epilogue") {
                    Some(Attribute::String(s)) => s.as_str(),
                    _ => "bias",
                };
                gemm_flops += match epilogue {
                    "bias_relu" | "bias_scale" => out_elems,
                    "bias_tanh" | "bias_silu" => 4 * out_elems,
                    "bias_gelu" => 8 * out_elems,
                    _ => 0,
                };
            }
            gemm_flops
        }
        "fused_gated_mlp" => {
            let lhs_dims = op
                .operands
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let k = lhs_dims.last().copied().unwrap_or(1);
            4 * out_elems * k + 5 * out_elems
        }
        "lora_linear" => {
            let x_dims = op
                .operands
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let a_dims = op
                .operands
                .get(2)
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let out_dims = op
                .results
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let m = x_dims.first().copied().unwrap_or(1);
            let k = x_dims.last().copied().unwrap_or(1);
            let r = a_dims.last().copied().unwrap_or(1);
            let n = out_dims.last().copied().unwrap_or(1);
            2 * m * n * k + 2 * m * k * r + 2 * m * r * n + m * n
        }
        "scaled_dot_product_attention" | "fused_attention" => {
            let q_dims = op
                .operands
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let (s, d) = match q_dims.as_slice() {
                [s, d] => (*s, *d),
                [b, s, d] => (b * *s, *d),
                _ => (out_elems, 1),
            };
            4 * s * s * d + 5 * s * s
        }
        "swiglu" | "fused_swiglu" | "fused_geglu" | "layer_norm" | "fused_layernorm" => {
            6 * out_elems
        }
        "rope" | "fused_rope" => 3 * out_elems,
        "gelu"
        | "fused_gelu"
        | "silu"
        | "sigmoid"
        | "logistic"
        | "tanh"
        | "exp"
        | "exponential"
        | "log"
        | "sine"
        | "cosine"
        | "rsqrt"
        | "sqrt"
        | "rms_norm"
        | "fused_rmsnorm"
        | "fused_residual_rmsnorm"
        | "fused_softmax"
        | "fused_log_softmax" => 4 * out_elems,
        "fma" | "fused_add_max" => 2 * out_elems,
        "fused_moe" => {
            let lhs_dims = op
                .operands
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let k = lhs_dims.last().copied().unwrap_or(1);
            4 * out_elems * k + 3 * out_elems
        }
        "fused_map_reduce" => {
            2 * op
                .operands
                .first()
                .map(|&v| value_elems(module, v))
                .unwrap_or(out_elems)
        }
        "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum" | "power" | "negate"
        | "abs" | "relu" | "clamp" | "compare" | "select" | "nan_guard" | "dequantize_int8"
        | "uniform_dequantize" => out_elems,
        "static_quantize" => 3 * out_elems,
        "reduce" | "reduce_sum" | "reduce_max" => op
            .operands
            .first()
            .map(|&v| value_elems(module, v))
            .unwrap_or(out_elems),
        "convolution" => {
            let rhs_dims = op
                .operands
                .get(1)
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let out_dims = op
                .results
                .first()
                .map(|&v| static_dims(module, v))
                .unwrap_or_default();
            let rhs_total: u64 = rhs_dims.iter().copied().product::<u64>().max(1);
            let c_out = out_dims
                .last()
                .copied()
                .filter(|&c| rhs_dims.last() == Some(&c))
                .or_else(|| rhs_dims.first().copied())
                .unwrap_or(1)
                .max(1);
            let k_total = (rhs_total / c_out).max(1);
            2 * out_elems * k_total
        }
        "im2col" => 0,
        _ => 0,
    };

    let total_bytes = bytes_read + bytes_written;
    let arithmetic_intensity = if total_bytes > 0 {
        flops as f64 / total_bytes as f64
    } else {
        0.0
    };
    let bottleneck = if arithmetic_intensity >= roofline.ridge_point() {
        BottleneckKind::ComputeBound
    } else {
        BottleneckKind::MemoryBound
    };
    let compute_ns = flops as f64 / roofline.peak_gflops;
    let mem_ns = total_bytes as f64 / roofline.peak_bandwidth_gbps;
    let estimated_ns = compute_ns.max(mem_ns);

    OpCostProfile {
        op_name: full_name,
        result_name,
        flops,
        bytes_read,
        bytes_written,
        arithmetic_intensity,
        bottleneck,
        estimated_ns,
    }
}

/// Loop permutation order for 2D Matrix Multiplication (`M`, `N`, `K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GemmLoopOrder {
    /// Classic inner-product reduction order (`for m { for n { for k } }`).
    #[default]
    Mnk,
    /// Broadcast-A / row-streaming outer-product order (`for m { for k { for n } }`),
    /// providing unit-stride `n` access across unpacked `B[k, n]` and `C[m, n]`.
    Mkn,
    /// Column-stationary order (`for n { for k { for m } }`).
    Nkm,
}

impl GemmLoopOrder {
    /// Strictly parses a loop order string (`"mnk"`, `"mkn"`, `"nkm"` and their aliases),
    /// returning an error with fuzzy suggestions on unrecognized names.
    pub fn try_parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mnk" | "ijk" => Ok(Self::Mnk),
            "mkn" | "ikj" | "broadcast-a" | "broadcast_a" => Ok(Self::Mkn),
            "nkm" | "jki" => Ok(Self::Nkm),
            other => {
                let suggestions = crate::suggest::closest_matches(other, ["mnk", "mkn", "nkm"], 3);
                let hint = crate::suggest::format_did_you_mean(&suggestions);
                anyhow::bail!("Unknown loop order `{other}` (expected: mnk, mkn, or nkm).{hint}");
            }
        }
    }

    /// Parses a loop order string (`"mnk"`, `"mkn"`, `"nkm"`), falling back to
    /// [`GemmLoopOrder::Mnk`] on unknown names. Prefer [`GemmLoopOrder::try_parse`] when strict
    /// validation is required.
    pub fn parse(s: &str) -> Self {
        Self::try_parse(s).unwrap_or_default()
    }

    /// Returns the canonical lowercase string (`"mnk"`, `"mkn"`, `"nkm"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mnk => "mnk",
            Self::Mkn => "mkn",
            Self::Nkm => "nkm",
        }
    }
}

/// Hardware SIMD instruction set architecture for explicit multi-arch intrinsic emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SimdIsa {
    /// Portable scalar / auto-vectorized loops (`#pragma omp simd`).
    #[default]
    Scalar,
    /// x86_64 AVX2 + FMA 256-bit (`8 x f32`) hardware intrinsics (`_mm256_fmadd_ps`).
    Avx2,
    /// x86_64 AVX-512F 512-bit (`16 x f32`) hardware intrinsics (`_mm512_fmadd_ps`).
    Avx512,
    /// ARM64 NEON 128-bit (`4 x f32`) hardware intrinsics (`vfmaq_f32`).
    Neon,
    /// ARM64 SVE/SVE2 scalable vector (`8 x f32`) hardware intrinsics (`svmla_f32_x`).
    Sve,
    /// RISC-V Vector 1.0 (`rv64gcv`, `8 x f32`) hardware intrinsics (`__riscv_vfmacc_vv_f32m1`).
    Rvv,
    /// WebAssembly SIMD128 (`wasm32`, `4 x f32`) hardware intrinsics (`f32x4_mul` + `f32x4_add`).
    WasmSimd128,
}

impl SimdIsa {
    /// Strictly parses a multi-architecture SIMD ISA identifier (`"scalar"`, `"avx2"`, `"avx512"`,
    /// `"neon"`, `"sve"`, `"rvv"`, `"wasm"` and their aliases), returning an error with fuzzy
    /// suggestions on unrecognized names.
    pub fn try_parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" | "none" => Ok(Self::Scalar),
            "avx2" | "fma" | "x86-avx2" | "x86_64-avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" | "avx512f" | "x86-avx512" | "x86_64-avx512" => Ok(Self::Avx512),
            "neon" | "asimd" | "aarch64-neon" | "arm64" => Ok(Self::Neon),
            "sve" | "sve2" | "armv9" | "aarch64-sve" => Ok(Self::Sve),
            "rvv" | "riscv" | "riscv-v" | "riscv64-rvv" => Ok(Self::Rvv),
            "wasm" | "wasm32" | "simd128" | "wasm-simd128" | "wasm_simd128" | "wasmsimd128"
            | "wasm32-simd128" => Ok(Self::WasmSimd128),
            other => {
                let suggestions = crate::suggest::closest_matches(
                    other,
                    ["scalar", "avx2", "avx512", "neon", "sve", "rvv", "wasm"],
                    3,
                );
                let hint = crate::suggest::format_did_you_mean(&suggestions);
                anyhow::bail!(
                    "Unknown SIMD ISA `{other}` \
                     (expected: scalar, avx2, avx512, neon, sve, rvv, or wasm).{hint}"
                );
            }
        }
    }

    /// Parses a multi-architecture SIMD ISA identifier (`"scalar"`, `"avx2"`, `"avx512"`,
    /// `"neon"`, `"sve"`, `"rvv"`, `"wasm"`), falling back to [`SimdIsa::Scalar`] on unknown
    /// names. Prefer [`SimdIsa::try_parse`] when strict validation is required.
    pub fn parse(s: &str) -> Self {
        Self::try_parse(s).unwrap_or_else(|_| match s.trim().to_ascii_lowercase().as_str() {
            "x86_64" => Self::Avx2,
            "aarch64" => Self::Neon,
            "riscv64" => Self::Rvv,
            _ => Self::default(),
        })
    }

    /// Canonical lowercase ISA identifier string.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
            Self::Sve => "sve",
            Self::Rvv => "rvv",
            Self::WasmSimd128 => "wasm_simd128",
        }
    }

    /// Default `f32` vector lane width for this architecture.
    pub fn default_lanes(&self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Avx512 => 16,
            Self::Avx2 | Self::Sve | Self::Rvv => 8,
            Self::Neon | Self::WasmSimd128 => 4,
        }
    }

    /// Primary FMA/MAC hardware intrinsic symbol for this ISA.
    pub fn intrinsic_name(&self) -> &'static str {
        match self {
            Self::Scalar => "scalar_fma",
            Self::Avx2 => "_mm256_fmadd_ps",
            Self::Avx512 => "_mm512_fmadd_ps",
            Self::Neon => "vfmaq_f32",
            Self::Sve => "svmla_f32_x",
            Self::Rvv => "__riscv_vfmacc_vv_f32m1",
            Self::WasmSimd128 => "f32x4_add_mul",
        }
    }
}

/// Maximum supported GPU workgroup / threadgroup / block thread count per dimension.
pub const MAX_GPU_WORKGROUP_SIZE: u32 = 1024;

/// Validates that a user-supplied GPU workgroup size is in `1..=MAX_GPU_WORKGROUP_SIZE`.
pub fn validate_workgroup_size(size: u32) -> Result<u32> {
    if size == 0 || size > MAX_GPU_WORKGROUP_SIZE {
        anyhow::bail!(
            "Invalid workgroup size {size}: expected an integer in 1..={MAX_GPU_WORKGROUP_SIZE} \
             (e.g., 32, 64, 128, 256)"
        );
    }
    Ok(size)
}

/// Validates that a user-supplied intra-op worker thread count is in `1..=i32::MAX`.
///
/// The upper bound guards C99 OpenMP `num_threads(int)` clauses against integer overflow/UB.
pub fn validate_thread_count(threads: usize) -> Result<usize> {
    if threads == 0 || i32::try_from(threads).is_err() {
        anyhow::bail!(
            "Invalid intra-op thread count {threads}: expected an integer in 1..={}",
            i32::MAX
        );
    }
    Ok(threads)
}

/// Default element-count threshold at or above which dense `f32` constant arrays use fast
/// bit-exact hexadecimal/bits literal emission instead of decimal formatting.
pub const DEFAULT_DENSE_CONST_FAST_THRESHOLD: usize = 64;

fn default_dense_const_fast_threshold() -> usize {
    DEFAULT_DENSE_CONST_FAST_THRESHOLD
}

fn is_default_dense_const_fast_threshold(v: &usize) -> bool {
    *v == DEFAULT_DENSE_CONST_FAST_THRESHOLD
}

/// Hardware target descriptor parameterizing cache tiling, loop permutation, unrolling,
/// SIMD vectorization, and GPU workgroup dimensions.
#[derive(Debug, Clone, Copy, Eq, Serialize, Deserialize)]
pub struct TargetConfig {
    /// Cache / register tile size along the M (row) dimension (`0` disables loop tiling).
    pub tile_m: usize,
    /// Cache / register tile size along the N (column) dimension (`0` disables loop tiling).
    pub tile_n: usize,
    /// Cache tile size along the K (reduction) dimension (`0` disables loop tiling).
    pub tile_k: usize,
    /// Target SIMD vector width in `f32` lanes (e.g., `8` for AVX2, `4` for NEON).
    pub simd_width: usize,
    /// WebGPU `@workgroup_size(X)` thread count per compute workgroup.
    pub wgsl_workgroup_size: u32,
    /// GEMM loop permutation order (`Mnk`, `Mkn`, `Nkm`).
    pub loop_order: GemmLoopOrder,
    /// Inner-loop unroll factor (`1` disables unrolling; `2`, `4`, `8` unroll with tail peeling).
    pub unroll_factor: usize,
    /// Emit explicit SIMD vectorization loops/pragmas with tail-loop peeling.
    pub vectorize: bool,
    /// Register micro-kernel row blocking factor (`mr` for Unroll-and-Jam; `0` or `1` = disabled).
    pub reg_tile_m: usize,
    /// Register micro-kernel col blocking factor (`nr` for Unroll-and-Jam; `0` or `1` = disabled).
    pub reg_tile_n: usize,
    /// Collapse/coalesce perfectly nested 2D loops into a single 1D loop.
    pub collapse_loops: bool,
    /// Emit multicore parallel outer-loop work-sharing (`#pragma omp parallel for`).
    pub parallel: bool,
    /// Whether OpenMP parallelism was explicitly requested by the caller (e.g. via
    /// `--parallel=true`, `--threads N >= 2`, `with_parallel(true)`, or FFI `parallel: true`).
    ///
    /// Default architecture profiles and autotuner candidates leave this `false` so hosts
    /// without OpenMP warn and fall back to single-threaded code without poisoning
    /// multi-threaded disk cache keys.
    #[serde(skip)]
    pub parallel_explicit: bool,
    /// Optional explicit intra-op worker thread limit (`None` = runtime default; `Some(1)` =
    /// single-threaded; `Some(N >= 2)` = OpenMP `num_threads(N)` clause).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intra_op_num_threads: Option<usize>,
    /// Outer L2/L3 cache tile size (`0` disables hierarchical 2-level L2->L1 cache blocking).
    pub l2_tile_size: usize,
    /// Software pipelining / hardware prefetch distance in iterations (`0` disables prefetching).
    pub prefetch_distance: usize,
    /// Split-K reduction partitioning factor (`1` disables Split-K; `> 1` partitions `k`).
    pub split_k: usize,
    /// Enable polyhedral wavefront loop skewing (`w = i + j` diagonal wavefront traversal).
    pub loop_skew: bool,
    /// Enable 2-stage software-pipelined ping-pong tile double-buffering across K tiles.
    pub double_buffer: bool,
    /// Hardware SIMD ISA for explicit intrinsic codegen (`Scalar`, `Avx2`, `Neon`).
    pub simd_isa: SimdIsa,
    /// Opt-in per-operator monotonic timer instrumentation for native Rust/C99 codegen.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub profile_ops: bool,
    /// Element-count threshold at or above which dense `f32` constant arrays use fast bit-exact
    /// hexadecimal/bits emission instead of decimal formatting (`usize::MAX` forces decimal
    /// everywhere; `0` enables fast emission for all dense arrays).
    #[serde(
        default = "default_dense_const_fast_threshold",
        skip_serializing_if = "is_default_dense_const_fast_threshold"
    )]
    pub dense_const_fast_threshold: usize,
}

impl PartialEq for TargetConfig {
    fn eq(&self, other: &Self) -> bool {
        // `parallel_explicit` is skipped during serialization and only controls fail-fast vs
        // warning behavior, so exclude it to keep JSON round-trips and TuningDatabase lookups
        // consistent.
        self.tile_m == other.tile_m
            && self.tile_n == other.tile_n
            && self.tile_k == other.tile_k
            && self.simd_width == other.simd_width
            && self.wgsl_workgroup_size == other.wgsl_workgroup_size
            && self.loop_order == other.loop_order
            && self.unroll_factor == other.unroll_factor
            && self.vectorize == other.vectorize
            && self.reg_tile_m == other.reg_tile_m
            && self.reg_tile_n == other.reg_tile_n
            && self.collapse_loops == other.collapse_loops
            && self.parallel == other.parallel
            && self.intra_op_num_threads == other.intra_op_num_threads
            && self.l2_tile_size == other.l2_tile_size
            && self.prefetch_distance == other.prefetch_distance
            && self.split_k == other.split_k
            && self.loop_skew == other.loop_skew
            && self.double_buffer == other.double_buffer
            && self.simd_isa == other.simd_isa
            && self.profile_ops == other.profile_ops
            && self.dense_const_fast_threshold == other.dense_const_fast_threshold
    }
}

impl Default for TargetConfig {
    fn default() -> Self {
        Self {
            tile_m: 0,
            tile_n: 0,
            tile_k: 0,
            simd_width: 8,
            wgsl_workgroup_size: 64,
            loop_order: GemmLoopOrder::Mnk,
            unroll_factor: 1,
            vectorize: false,
            reg_tile_m: 0,
            reg_tile_n: 0,
            collapse_loops: false,
            parallel: false,
            parallel_explicit: false,
            intra_op_num_threads: None,
            l2_tile_size: 0,
            prefetch_distance: 0,
            split_k: 1,
            loop_skew: false,
            double_buffer: false,
            simd_isa: SimdIsa::Scalar,
            profile_ops: false,
            dense_const_fast_threshold: DEFAULT_DENSE_CONST_FAST_THRESHOLD,
        }
    }
}

impl TargetConfig {
    /// Create a symmetric `(tile x tile x tile)` cache-blocked CPU configuration.
    pub fn cpu_tiled(tile: usize) -> Self {
        Self {
            tile_m: tile,
            tile_n: tile,
            tile_k: tile,
            ..Self::default()
        }
    }

    /// Create a WebGPU workgroup-tiled configuration with shared `var<workgroup>` tile memory.
    pub fn gpu_workgroup(tile: usize, workgroup_size: u32) -> Self {
        Self {
            tile_m: tile,
            tile_n: tile,
            tile_k: tile,
            wgsl_workgroup_size: workgroup_size.max(1),
            ..Self::default()
        }
    }

    /// Configure the GEMM loop permutation order (`Mnk`, `Mkn`, `Nkm`).
    pub fn with_loop_order(mut self, order: GemmLoopOrder) -> Self {
        self.loop_order = order;
        self
    }

    /// Configure the inner-loop unroll factor (`1` = disabled, `2`/`4`/`8` = unrolled + peeled).
    pub fn with_unroll(mut self, factor: usize) -> Self {
        self.unroll_factor = factor.max(1);
        self
    }

    /// Enable or disable explicit SIMD vectorization and tail peeling.
    pub fn with_vectorize(mut self, enabled: bool) -> Self {
        self.vectorize = enabled;
        self
    }

    /// Configure `(mr x nr)` outer-loop Unroll-and-Jam register micro-kernel blocking.
    pub fn with_register_tile(mut self, mr: usize, nr: usize) -> Self {
        self.reg_tile_m = mr;
        self.reg_tile_n = nr;
        self
    }

    /// Enable or disable 2D -> 1D loop coalescing / flattening.
    pub fn with_collapse_loops(mut self, enabled: bool) -> Self {
        self.collapse_loops = enabled;
        self
    }

    /// Enable or disable multicore parallel outer-loop work-sharing explicitly.
    pub fn with_parallel(mut self, enabled: bool) -> Self {
        self.parallel = enabled;
        self.parallel_explicit = enabled;
        self
    }

    fn with_default_parallel(mut self, enabled: bool) -> Self {
        self.parallel = enabled;
        self.parallel_explicit = false;
        self
    }

    /// Configure an explicit intra-op worker thread limit (`1..=i32::MAX`).
    ///
    /// Values outside `1..=i32::MAX` are clamped (use [`validate_thread_count`] for strict
    /// validation). Setting `1` disables OpenMP parallelization; values `>= 2` enable
    /// `parallel = true` and mark parallelism as explicitly requested.
    pub fn with_intra_op_num_threads(mut self, threads: usize) -> Self {
        let clamped = threads.clamp(1, i32::MAX as usize);
        self.intra_op_num_threads = Some(clamped);
        self.parallel = clamped > 1;
        self.parallel_explicit = clamped > 1;
        self
    }

    /// Returns `true` when OpenMP outer-loop parallelization is effectively enabled.
    pub fn uses_openmp_parallel(&self) -> bool {
        self.parallel && !matches!(self.intra_op_num_threads, Some(0 | 1))
    }

    /// Returns `true` when OpenMP multi-threading was explicitly requested
    /// (`intra_op_num_threads >= 2` or explicit `parallel = true`) and must fail fast if
    /// `-fopenmp` compilation fails.
    pub fn requires_openmp_parallel(&self) -> bool {
        self.uses_openmp_parallel()
            && (self.parallel_explicit || self.intra_op_num_threads.is_some_and(|n| n >= 2))
    }

    /// Configure the element-count threshold at or above which dense `f32` constant arrays use
    /// fast bit-exact hexadecimal/bits literal emission instead of decimal formatting.
    pub fn with_dense_const_fast_threshold(mut self, threshold: usize) -> Self {
        self.dense_const_fast_threshold = threshold;
        self
    }
    /// Configure hierarchical L2 cache tile size wrapping L1 `tile_m`/`tile_n`/`tile_k` blocks.
    pub fn with_l2_tile_size(mut self, l2_tile: usize) -> Self {
        self.l2_tile_size = l2_tile;
        self
    }

    /// Configure software pipelining / hardware prefetch lookahead distance along `k`.
    pub fn with_prefetch(mut self, distance: usize) -> Self {
        self.prefetch_distance = distance;
        self
    }

    /// Configure Split-K reduction partitioning across `splits` partial accumulators.
    pub fn with_split_k(mut self, splits: usize) -> Self {
        self.split_k = splits.max(1);
        self
    }

    /// Enable or disable polyhedral wavefront loop skewing (`w = i + j`).
    pub fn with_loop_skew(mut self, enabled: bool) -> Self {
        self.loop_skew = enabled;
        self
    }

    /// Enable or disable 2-stage software-pipelined ping-pong tile double-buffering.
    pub fn with_double_buffer(mut self, enabled: bool) -> Self {
        self.double_buffer = enabled;
        self
    }

    /// Select the target hardware SIMD instruction set (`Scalar`, `Avx2`, `Avx512`, `Neon`, `Sve`,
    /// `Rvv`, `WasmSimd128`).
    pub fn with_simd_isa(mut self, isa: SimdIsa) -> Self {
        self.simd_isa = isa;
        if isa != SimdIsa::Scalar {
            self.vectorize = true;
            self.simd_width = isa.default_lanes();
        }
        self
    }

    /// Enable or disable per-operator monotonic timer instrumentation in Rust/C99 codegen.
    pub fn with_profile_ops(mut self, enabled: bool) -> Self {
        self.profile_ops = enabled;
        self
    }

    /// Strictly creates a pre-tuned hardware [`TargetConfig`] for a named CPU or GPU architecture
    /// profile (`"scalar"`, `"x86_64-avx2"`, `"x86_64-avx512"`, `"aarch64-neon"`, `"aarch64-sve"`,
    /// `"riscv64-rvv"`, `"wasm32-simd128"`, `"cuda-sm80"`, `"rocm-gfx90a"`, `"metal-apple"`,
    /// `"opencl"`, `"webgpu"`, `"wgsl"`), returning an error with fuzzy suggestions on unknown
    /// profile names.
    pub fn try_for_arch(arch: &str) -> Result<Self> {
        match arch.trim().to_ascii_lowercase().as_str() {
            "scalar" | "generic" | "default" | "host" => Ok(Self::default()),
            "x86_64-avx512" | "avx512" | "avx-512" => Ok(Self::cpu_tiled(32)
                .with_simd_isa(SimdIsa::Avx512)
                .with_loop_order(GemmLoopOrder::Mkn)
                .with_unroll(4)
                .with_default_parallel(true)),
            "x86_64-avx2" | "x86_64" | "avx2" => Ok(Self::cpu_tiled(16)
                .with_simd_isa(SimdIsa::Avx2)
                .with_loop_order(GemmLoopOrder::Mkn)
                .with_unroll(4)
                .with_default_parallel(true)),
            "aarch64-sve" | "sve" | "sve2" | "armv9" => Ok(Self::cpu_tiled(16)
                .with_simd_isa(SimdIsa::Sve)
                .with_loop_order(GemmLoopOrder::Mkn)
                .with_unroll(4)
                .with_default_parallel(true)),
            "aarch64-neon" | "aarch64" | "arm64" | "neon" => Ok(Self::cpu_tiled(16)
                .with_simd_isa(SimdIsa::Neon)
                .with_loop_order(GemmLoopOrder::Mkn)
                .with_unroll(4)
                .with_default_parallel(true)),
            "riscv64-rvv" | "riscv64" | "rvv" => Ok(Self::cpu_tiled(16)
                .with_simd_isa(SimdIsa::Rvv)
                .with_loop_order(GemmLoopOrder::Mkn)
                .with_unroll(2)),
            "wasm32-simd128" | "wasm32" | "wasm" => Ok(Self::cpu_tiled(8)
                .with_simd_isa(SimdIsa::WasmSimd128)
                .with_loop_order(GemmLoopOrder::Mkn)),
            "cuda-sm80" | "nvidia-ampere" | "cuda" | "a100" | "sm80" | "nvidia-hopper"
            | "hopper" | "sm90" | "h100" | "nvidia-blackwell" | "blackwell" | "sm100" | "b200"
            | "rocm-gfx90a" | "amd-cdna3" | "hip" | "rocm" | "mi250" | "mi300" | "mi300x" => {
                Ok(Self::gpu_workgroup(16, 256))
            }
            "metal-apple" | "apple-m-series" | "metal" | "msl" | "m1" | "m2" | "m3" | "m3-max"
            | "m4" | "opencl" | "webgpu" | "wgsl" => Ok(Self::gpu_workgroup(16, 64)),
            other => {
                let mut candidates: Vec<&str> = vec![
                    "scalar", "generic", "default", "host", "opencl", "webgpu", "wgsl",
                ];
                for p in &crate::codegen::config::target_catalog().arch_profile {
                    candidates.push(p.arch.as_str());
                    for alias in &p.aliases {
                        candidates.push(alias.as_str());
                    }
                }
                let suggestions = crate::suggest::closest_matches(other, candidates, 3);
                let hint = crate::suggest::format_did_you_mean(&suggestions);
                anyhow::bail!("Unknown hardware architecture profile `{arch}`.{hint}");
            }
        }
    }

    /// Creates a pre-tuned hardware [`TargetConfig`] for a named CPU or GPU architecture profile
    /// (`"x86_64-avx2"`, `"x86_64-avx512"`, `"aarch64-neon"`, `"aarch64-sve"`, `"riscv64-rvv"`,
    /// `"wasm32-simd128"`, `"cuda-sm80"`, `"rocm-gfx90a"`, `"metal-apple"`, `"webgpu"`), falling
    /// back to [`TargetConfig::default`] on unknown names. Prefer [`TargetConfig::try_for_arch`]
    /// when strict validation is required.
    pub fn for_arch(arch: &str) -> Self {
        Self::try_for_arch(arch).unwrap_or_default()
    }

    /// Returns `true` when 2D/3D loop tiling is enabled.
    pub fn is_tiled(&self) -> bool {
        self.tile_m > 0 && self.tile_n > 0 && self.tile_k > 0
    }

    /// Returns `true` when `(mr x nr)` register micro-kernel Unroll-and-Jam is enabled.
    pub fn is_register_tiled(&self) -> bool {
        self.reg_tile_m > 1 && self.reg_tile_n > 1
    }

    /// Merges per-operation schedule attributes stamped by IR-to-IR loop passes
    /// (`schedule-loops`) into a copy of this [`TargetConfig`].
    pub fn with_op_attributes(&self, op: &crate::ir::Operation) -> Self {
        let attrs = &op.attributes;
        let mut cfg = *self;
        if let Some(Attribute::Int(v)) = attrs.get("loop_tile_m") {
            cfg.tile_m = (*v).clamp(0, 4096) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_tile_n") {
            cfg.tile_n = (*v).clamp(0, 4096) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_tile_k") {
            cfg.tile_k = (*v).clamp(0, 4096) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_l2_tile") {
            cfg.l2_tile_size = (*v).clamp(0, 16384) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_reg_m") {
            cfg.reg_tile_m = (*v).clamp(0, 32) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_reg_n") {
            cfg.reg_tile_n = (*v).clamp(0, 32) as usize;
        }
        if let Some(Attribute::String(s)) = attrs.get("loop_order") {
            cfg.loop_order = GemmLoopOrder::parse(s);
        }
        if let Some(Attribute::Bool(b)) = attrs.get("loop_collapse") {
            cfg.collapse_loops = *b;
        }
        if let Some(Attribute::Bool(b)) = attrs.get("loop_skew") {
            cfg.loop_skew = *b;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_unroll") {
            cfg.unroll_factor = (*v).clamp(1, 64) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_prefetch") {
            cfg.prefetch_distance = (*v).clamp(0, 1024) as usize;
        }
        if let Some(Attribute::Int(v)) = attrs.get("loop_split_k") {
            cfg.split_k = (*v).clamp(1, 64) as usize;
        }
        if let Some(Attribute::Bool(b)) = attrs.get("loop_double_buffer") {
            cfg.double_buffer = *b;
        }
        if let Some(Attribute::Bool(b)) = attrs.get("simd_vectorize") {
            cfg.vectorize = *b;
        }
        if let Some(Attribute::Int(v)) = attrs.get("simd_width") {
            cfg.simd_width = (*v).clamp(1, 64) as usize;
        }
        if let Some(Attribute::String(s)) = attrs.get("simd_isa") {
            cfg = cfg.with_simd_isa(SimdIsa::parse(s));
        }
        if let Some(Attribute::Bool(b)) = attrs.get("loop_parallel") {
            cfg.parallel = *b;
        }
        cfg
    }

    /// Scans `module` for any IR schedule attributes and returns an updated module-level
    /// [`TargetConfig`] (used for emitting top-level SIMD headers or module banners).
    pub fn with_module_attributes(&self, module: &Module) -> Self {
        let mut cfg = *self;
        for op_id in module.live_ops() {
            cfg = cfg.with_op_attributes(&module.ops[op_id]);
        }
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::{TargetConfig, validate_thread_count};

    #[test]
    fn test_validate_thread_count_and_clamp_bounds() {
        assert!(validate_thread_count(0).is_err());
        assert_eq!(validate_thread_count(1).ok(), Some(1));
        assert_eq!(
            validate_thread_count(i32::MAX as usize).ok(),
            Some(i32::MAX as usize)
        );
        assert!(validate_thread_count((i32::MAX as usize).saturating_add(1)).is_err());

        let low = TargetConfig::default().with_intra_op_num_threads(0);
        assert_eq!(low.intra_op_num_threads, Some(1));
        assert!(!low.parallel);

        let high = TargetConfig::default().with_intra_op_num_threads(usize::MAX);
        assert_eq!(high.intra_op_num_threads, Some(i32::MAX as usize));
        assert!(high.parallel);
        assert!(high.requires_openmp_parallel());
    }

    #[test]
    fn test_requires_openmp_parallel_distinguishes_explicit_vs_default() {
        let default_cfg = TargetConfig::default();
        assert!(!default_cfg.uses_openmp_parallel());
        assert!(!default_cfg.requires_openmp_parallel());

        let arch_cfg = TargetConfig::for_arch("x86_64-avx2");
        assert!(arch_cfg.uses_openmp_parallel());
        assert!(
            !arch_cfg.requires_openmp_parallel(),
            "arch profile default parallelism must not be marked explicit"
        );

        let explicit_par = TargetConfig::default().with_parallel(true);
        assert!(explicit_par.uses_openmp_parallel());
        assert!(explicit_par.requires_openmp_parallel());

        let explicit_threads = TargetConfig::default().with_intra_op_num_threads(4);
        assert!(explicit_threads.uses_openmp_parallel());
        assert!(explicit_threads.requires_openmp_parallel());

        let single_from_arch = TargetConfig::for_arch("x86_64-avx2").with_intra_op_num_threads(1);
        assert!(!single_from_arch.uses_openmp_parallel());
        assert!(!single_from_arch.requires_openmp_parallel());

        let literal_threads = TargetConfig {
            parallel: true,
            intra_op_num_threads: Some(2),
            ..TargetConfig::default()
        };
        assert!(literal_threads.requires_openmp_parallel());
    }

    #[test]
    fn test_target_config_serde_roundtrip_eq_ignores_parallel_explicit() {
        for cfg in [
            TargetConfig::default().with_parallel(true),
            TargetConfig::default().with_intra_op_num_threads(4),
        ] {
            let json = serde_json::to_string(&cfg).expect("serialize TargetConfig");
            let decoded: TargetConfig =
                serde_json::from_str(&json).expect("deserialize TargetConfig");
            assert!(!decoded.parallel_explicit);
            assert_eq!(cfg, decoded);
        }
    }
}
