//! C-like GPU Kernel Code Generators: NVIDIA CUDA (`.cu`), AMD ROCm HIP (`.hip.cpp`),
//! Apple Metal Shading Language (`.metal`), and Khronos OpenCL C (`.cl`).

use crate::codegen::targets::loop_emit::{
    LoopDialect, emit_c_family_loop_stmt_with_threshold, emit_half_conversion_helpers,
    estimate_loop_module_output_capacity, target_type_name, write_const_elem_lit,
};
use crate::codegen::{
    IndexExpr, LoopCond, LoopDType, LoopExpr, LoopKernel, LoopModule, LoopStmt, TargetConfig,
    try_lower_to_loop_ir, write_c_f32_hex_array,
};
use crate::ir::{ConstFillValues, GemmEpilogueAct, GemmRhsDequant, Module, TiledGemmStmt};
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub(crate) struct GpuStage<'a> {
    pub(crate) comments: Vec<String>,
    pub(crate) stmts: Vec<&'a LoopStmt>,
    pub(crate) extent: usize,
    pub(crate) referenced_bufs: Vec<&'a str>,
    pub(crate) referenced_arena_indices: Vec<usize>,
    pub(crate) referenced_const_indices: Vec<usize>,
}

pub(crate) struct HostConstBuf<'a> {
    pub(crate) name: String,
    pub(crate) dtype: LoopDType,
    pub(crate) len: usize,
    pub(crate) byte_offset: usize,
    pub(crate) values: &'a ConstFillValues,
}

pub(crate) struct GpuKernelPlan<'a> {
    pub(crate) arena_len: usize,
    pub(crate) arena_bufs: Vec<(String, usize, usize)>,
    pub(crate) non_arena_bufs: Vec<(String, usize)>,
    pub(crate) host_consts: Vec<HostConstBuf<'a>>,
    pub(crate) const_buf_bytes: usize,
    pub(crate) stages: Vec<GpuStage<'a>>,
}

fn collect_index_expr_bufs<'a>(expr: &'a IndexExpr, out: &mut HashSet<&'a str>) {
    match expr {
        IndexExpr::Const(_) | IndexExpr::Var(_) => {}
        IndexExpr::LoadToInt { buf, index } => {
            out.insert(buf.as_str());
            collect_index_expr_bufs(index, out);
        }
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Rem(a, b) => {
            collect_index_expr_bufs(a, out);
            collect_index_expr_bufs(b, out);
        }
        IndexExpr::Clamp { val, .. } => collect_index_expr_bufs(val, out),
    }
}

fn collect_loop_expr_bufs<'a>(expr: &'a LoopExpr, out: &mut HashSet<&'a str>) {
    match expr {
        LoopExpr::ConstF32(_) | LoopExpr::Var(_) => {}
        LoopExpr::IndexAsF32(idx) => collect_index_expr_bufs(idx, out),
        LoopExpr::Load { buf, index } => {
            out.insert(buf.as_str());
            collect_index_expr_bufs(index, out);
        }
        LoopExpr::Unary { arg, .. }
        | LoopExpr::IsNan(arg)
        | LoopExpr::DequantI8 { val: arg, .. } => {
            collect_loop_expr_bufs(arg, out);
        }
        LoopExpr::Binary { lhs, rhs, .. } | LoopExpr::Compare { lhs, rhs, .. } => {
            collect_loop_expr_bufs(lhs, out);
            collect_loop_expr_bufs(rhs, out);
        }
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => {
            collect_loop_expr_bufs(cond, out);
            collect_loop_expr_bufs(on_true, out);
            collect_loop_expr_bufs(on_false, out);
        }
    }
}

fn collect_loop_cond_bufs<'a>(cond: &'a LoopCond, out: &mut HashSet<&'a str>) {
    match cond {
        LoopCond::InBounds { expr, .. } => collect_index_expr_bufs(expr, out),
        LoopCond::And(a, b) => {
            collect_loop_cond_bufs(a, out);
            collect_loop_cond_bufs(b, out);
        }
        LoopCond::NonZero(expr) => collect_loop_expr_bufs(expr, out),
    }
}

fn collect_loop_stmt_bufs<'a>(stmt: &'a LoopStmt, out: &mut HashSet<&'a str>) {
    match stmt {
        LoopStmt::Comment(_) | LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, .. } => {
            out.insert(dst.as_str());
        }
        LoopStmt::LetScalar { init, .. } => collect_loop_expr_bufs(init, out),
        LoopStmt::SetScalar { expr, .. } => collect_loop_expr_bufs(expr, out),
        LoopStmt::For { body, .. } => {
            for inner in body {
                collect_loop_stmt_bufs(inner, out);
            }
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_loop_cond_bufs(cond, out);
            for inner in then_body {
                collect_loop_stmt_bufs(inner, out);
            }
            for inner in else_body {
                collect_loop_stmt_bufs(inner, out);
            }
        }
        LoopStmt::Assign { dst, index, expr } => {
            out.insert(dst.as_str());
            collect_index_expr_bufs(index, out);
            collect_loop_expr_bufs(expr, out);
        }
        LoopStmt::Call { dst, args, .. } => {
            out.insert(dst.as_str());
            for arg in args {
                out.insert(arg.as_str());
            }
        }
        LoopStmt::TiledGemm(g) => {
            out.insert(g.dst.as_str());
            out.insert(g.lhs.as_str());
            out.insert(g.rhs.as_str());
            if let Some(GemmRhsDequant::PerColScale { scale_buf }) = &g.rhs_dequant {
                out.insert(scale_buf.as_str());
            }
            if let Some(ep) = &g.epilogue {
                out.insert(ep.bias.as_str());
                if let GemmEpilogueAct::BiasScale { scale_buf } = &ep.activation {
                    out.insert(scale_buf.as_str());
                }
                if let Some(res) = &ep.residual {
                    out.insert(res.as_str());
                }
            }
        }
    }
}

pub(crate) fn find_tiled_gemm<'a>(stmts: &[&'a LoopStmt]) -> Option<&'a TiledGemmStmt> {
    stmts.iter().find_map(|s| match s {
        LoopStmt::TiledGemm(g) => Some(g.as_ref()),
        _ => None,
    })
}

pub(crate) fn find_tiled_gemm_in_slice(stmts: &[LoopStmt]) -> Option<&TiledGemmStmt> {
    stmts.iter().find_map(|s| match s {
        LoopStmt::TiledGemm(g) => Some(g.as_ref()),
        _ => None,
    })
}

fn collect_stage_referenced_bufs<'a>(
    stmts: &[&'a LoopStmt],
    canonical_order: &HashMap<&'a str, usize>,
    alias_to_pool: &HashMap<&'a str, &'static str>,
    arena_index: &HashMap<&str, usize>,
    const_index: &HashMap<&str, usize>,
) -> (Vec<&'a str>, Vec<usize>, Vec<usize>) {
    let mut refs: HashSet<&'a str> = HashSet::new();
    for stmt in stmts {
        collect_loop_stmt_bufs(stmt, &mut refs);
    }
    let mut ordered_set: HashSet<&'a str> = HashSet::new();
    let mut referenced_arena_indices: Vec<usize> = Vec::new();
    let mut referenced_const_indices: Vec<usize> = Vec::new();
    for name in refs {
        if let Some(&idx) = arena_index.get(name) {
            referenced_arena_indices.push(idx);
        } else if let Some(&idx) = const_index.get(name) {
            referenced_const_indices.push(idx);
        }
        let key = alias_to_pool.get(name).copied().unwrap_or(name);
        if canonical_order.contains_key(key) {
            ordered_set.insert(key);
        }
    }
    referenced_arena_indices.sort_unstable();
    referenced_const_indices.sort_unstable();
    let mut ordered: Vec<(usize, &'a str)> = ordered_set
        .into_iter()
        .filter_map(|name| canonical_order.get(name).map(|&rank| (rank, name)))
        .collect();
    ordered.sort_unstable_by_key(|(rank, _)| *rank);
    let referenced_bufs = ordered.into_iter().map(|(_, name)| name).collect();
    (
        referenced_bufs,
        referenced_arena_indices,
        referenced_const_indices,
    )
}

fn const_fill_len(values: &ConstFillValues) -> usize {
    match values {
        ConstFillValues::Splat { len, .. }
        | ConstFillValues::SplatF64 { len, .. }
        | ConstFillValues::SplatInt { len, .. } => *len,
        ConstFillValues::Dense(v) => v.len(),
        ConstFillValues::DenseF64(v) => v.len(),
        ConstFillValues::DenseInt(v) => v.len(),
    }
}

fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn is_zero_splat(values: &ConstFillValues) -> bool {
    match values {
        ConstFillValues::Splat { value, .. } => value.to_bits() == 0,
        ConstFillValues::SplatF64 { value, .. } => value.to_bits() == 0,
        ConstFillValues::SplatInt { value, .. } => *value == 0,
        ConstFillValues::Dense(_) | ConstFillValues::DenseF64(_) | ConstFillValues::DenseInt(_) => {
            false
        }
    }
}
#[cfg(test)]
pub(crate) fn split_gpu_stages(kernel: &LoopKernel) -> GpuKernelPlan<'_> {
    split_gpu_stages_with_options(kernel, false)
}

pub(crate) fn split_gpu_stages_with_options(
    kernel: &LoopKernel,
    hoist_consts: bool,
) -> GpuKernelPlan<'_> {
    let param_names: HashSet<&str> = kernel.params.iter().map(|(n, _)| n.as_str()).collect();
    let output_names: HashSet<&str> = kernel.outputs.iter().map(|(n, _)| n.as_str()).collect();
    let max_output_len = kernel.outputs.iter().map(|(_, l)| *l).max().unwrap_or(1);
    let mut workspace_bufs: Vec<(String, usize)> = Vec::new();
    let mut workspace_names: Vec<&str> = Vec::new();
    let mut seen_ws: HashSet<&str> = HashSet::new();
    let mut host_consts: Vec<HostConstBuf<'_>> = Vec::new();
    let mut hoisted_const_names: HashSet<&str> = HashSet::new();
    let mut const_buf_bytes = 0usize;
    let mut stages: Vec<GpuStage<'_>> = Vec::new();
    let mut pending_comments: Vec<String> = Vec::new();
    let mut pending_assigns: Vec<&LoopStmt> = Vec::new();
    let mut pending_extent = 0usize;

    for stmt in &kernel.body {
        match stmt {
            LoopStmt::Alloc { name, len } => {
                if !output_names.contains(name.as_str())
                    && !param_names.contains(name.as_str())
                    && seen_ws.insert(name.as_str())
                {
                    workspace_bufs.push((name.clone(), *len));
                    workspace_names.push(name.as_str());
                }
            }
            LoopStmt::Comment(c) => {
                pending_comments.push(c.clone());
            }
            LoopStmt::ConstFill { dst, values } => {
                if hoist_consts
                    && !output_names.contains(dst.as_str())
                    && !param_names.contains(dst.as_str())
                    && hoisted_const_names.insert(dst.as_str())
                {
                    let dtype = kernel.buffer_dtype(dst);
                    let len = const_fill_len(values);
                    let byte_offset = align_up(const_buf_bytes, 16);
                    const_buf_bytes = byte_offset + len.max(1) * dtype.byte_size();
                    host_consts.push(HostConstBuf {
                        name: dst.clone(),
                        dtype,
                        len,
                        byte_offset,
                        values,
                    });
                } else {
                    pending_extent = pending_extent.max(const_fill_len(values));
                    pending_assigns.push(stmt);
                }
            }
            LoopStmt::For { upper, .. } => {
                if !pending_assigns.is_empty() {
                    stages.push(GpuStage {
                        comments: Vec::new(),
                        stmts: std::mem::take(&mut pending_assigns),
                        extent: pending_extent.max(max_output_len).max(1),
                        referenced_bufs: Vec::new(),
                        referenced_arena_indices: Vec::new(),
                        referenced_const_indices: Vec::new(),
                    });
                    pending_extent = 0;
                }
                stages.push(GpuStage {
                    comments: std::mem::take(&mut pending_comments),
                    stmts: vec![stmt],
                    extent: (*upper).max(1),
                    referenced_bufs: Vec::new(),
                    referenced_arena_indices: Vec::new(),
                    referenced_const_indices: Vec::new(),
                });
            }
            LoopStmt::TiledGemm(g) => {
                if !pending_assigns.is_empty() {
                    stages.push(GpuStage {
                        comments: Vec::new(),
                        stmts: std::mem::take(&mut pending_assigns),
                        extent: pending_extent.max(max_output_len).max(1),
                        referenced_bufs: Vec::new(),
                        referenced_arena_indices: Vec::new(),
                        referenced_const_indices: Vec::new(),
                    });
                    pending_extent = 0;
                }
                stages.push(GpuStage {
                    comments: std::mem::take(&mut pending_comments),
                    stmts: vec![stmt],
                    extent: g.total_out(),
                    referenced_bufs: Vec::new(),
                    referenced_arena_indices: Vec::new(),
                    referenced_const_indices: Vec::new(),
                });
            }
            LoopStmt::Assign { .. }
            | LoopStmt::LetScalar { .. }
            | LoopStmt::SetScalar { .. }
            | LoopStmt::If { .. }
            | LoopStmt::Call { .. } => {
                pending_assigns.push(stmt);
            }
        }
    }

    if !pending_assigns.is_empty() || !pending_comments.is_empty() || stages.is_empty() {
        stages.push(GpuStage {
            comments: pending_comments,
            stmts: pending_assigns,
            extent: pending_extent.max(max_output_len).max(1),
            referenced_bufs: Vec::new(),
            referenced_arena_indices: Vec::new(),
            referenced_const_indices: Vec::new(),
        });
    }

    let mut arena_bufs = Vec::new();
    let mut non_arena_bufs = Vec::new();
    for (ws_name, ws_len) in &workspace_bufs {
        if hoisted_const_names.contains(ws_name.as_str()) {
            continue;
        }
        if kernel.arena_len > 0
            && let Some(&off) = kernel.arena_offsets.get(ws_name)
        {
            arena_bufs.push((ws_name.clone(), *ws_len, off));
        } else {
            non_arena_bufs.push((ws_name.clone(), *ws_len));
        }
    }
    let arena_len = if arena_bufs.is_empty() {
        0
    } else {
        kernel.arena_len
    };

    let mut alias_to_pool: HashMap<&str, &'static str> =
        HashMap::with_capacity(workspace_names.len() + hoisted_const_names.len());
    let mut canonical_order: HashMap<&str, usize> =
        HashMap::with_capacity(kernel.params.len() + workspace_names.len() + 3);
    let mut rank = 0usize;
    for (n, _) in &kernel.params {
        canonical_order.entry(n.as_str()).or_insert_with(|| {
            let r = rank;
            rank += 1;
            r
        });
    }
    if arena_len > 0 {
        canonical_order.entry("cf_arena").or_insert_with(|| {
            let r = rank;
            rank += 1;
            r
        });
    }
    if const_buf_bytes > 0 {
        canonical_order.entry("cf_consts").or_insert_with(|| {
            let r = rank;
            rank += 1;
            r
        });
    }
    for &hc_name in &hoisted_const_names {
        alias_to_pool.insert(hc_name, "cf_consts");
    }
    for &ws_name in &workspace_names {
        if hoisted_const_names.contains(ws_name) {
            continue;
        }
        if arena_len > 0 && kernel.arena_offsets.contains_key(ws_name) {
            alias_to_pool.insert(ws_name, "cf_arena");
        } else {
            canonical_order.entry(ws_name).or_insert_with(|| {
                let r = rank;
                rank += 1;
                r
            });
        }
    }
    for (out_name, _) in &kernel.outputs {
        canonical_order.entry(out_name.as_str()).or_insert_with(|| {
            let r = rank;
            rank += 1;
            r
        });
    }

    let arena_index: HashMap<&str, usize> = arena_bufs
        .iter()
        .enumerate()
        .map(|(idx, (name, _, _))| (name.as_str(), idx))
        .collect();
    let const_index: HashMap<&str, usize> = host_consts
        .iter()
        .enumerate()
        .map(|(idx, hc)| (hc.name.as_str(), idx))
        .collect();

    for stage in &mut stages {
        let (referenced_bufs, referenced_arena_indices, referenced_const_indices) =
            collect_stage_referenced_bufs(
                &stage.stmts,
                &canonical_order,
                &alias_to_pool,
                &arena_index,
                &const_index,
            );
        stage.referenced_bufs = referenced_bufs;
        stage.referenced_arena_indices = referenced_arena_indices;
        stage.referenced_const_indices = referenced_const_indices;
    }

    GpuKernelPlan {
        arena_len,
        arena_bufs,
        non_arena_bufs,
        host_consts,
        const_buf_bytes,
        stages,
    }
}

fn stage_kernel_name(base: &str, suffix: &str, idx: usize, total: usize) -> String {
    if idx + 1 >= total {
        format!("{base}_{suffix}_kernel")
    } else {
        format!("{base}_stage_{idx}_{suffix}_kernel")
    }
}

/// Emits CUDA C++ (`.cu`) GPU kernels (`__global__ void`) for `module`.
pub fn emit_cuda_module_with_config(module: &Module, base_config: &TargetConfig) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    let cfg = base_config.with_module_attributes(module);
    emit_cuda_from_loop_ir(&loop_mod, &cfg)
}

fn collect_kernel_profile_labels(stmts: &[LoopStmt]) -> Vec<String> {
    let mut labels = Vec::new();
    for stmt in stmts {
        if let LoopStmt::Comment(c) = stmt {
            if let Some(lbl) = c.strip_prefix("PROF_PUSH:") {
                labels.push(crate::codegen::sanitize_label(lbl));
            } else if let Some(rest) = c.strip_prefix("PROF_MARK:")
                && let Some((_, lbl)) = rest.split_once(':')
            {
                let clean = crate::codegen::sanitize_label(lbl);
                if !labels.contains(&clean) {
                    labels.push(clean);
                }
            }
        }
    }
    labels
}

#[derive(Clone, Copy)]
enum LaunchSyntax {
    TripleChevron,
    HipGgl,
}

#[derive(Clone, Copy)]
enum KernelWorkgroupAttr {
    None,
    MslMaxThreads,
    OpenClSizeHint,
}

#[derive(Clone, Copy)]
struct HostLauncherSpec {
    always_emit: bool,
    error_type: &'static str,
    get_last_error_fn: &'static str,
    malloc_fn: &'static str,
    memcpy_fn: &'static str,
    memcpy_h2d: &'static str,
    memset_fn: &'static str,
    success_code: &'static str,
    invalid_value_code: &'static str,
    free_call_prefix: &'static str,
    prof_guard: &'static str,
    prof_header: &'static str,
    prof_push_fn: &'static str,
    prof_pop_fn: &'static str,
    launch_syntax: LaunchSyntax,
}

struct GpuDialectSpec {
    dialect: LoopDialect,
    kernel_suffix: &'static str,
    header_lines: &'static [&'static str],
    emit_stdint_and_string_includes: bool,
    header_trailing_blank_line: bool,
    emit_f16_helpers: bool,
    addr_space_prefix: &'static str,
    ptr_qualifier: &'static str,
    indexed_buffer_attr: bool,
    extra_sig_param: Option<&'static str>,
    schedule_comment_delims: Option<(&'static str, &'static str)>,
    workgroup_attr: KernelWorkgroupAttr,
    kernel_prefix: &'static str,
    thread_decl: Option<&'static str>,
    tid_var: &'static str,
    use_grid_stride_for_top_level_for: bool,
    host_launcher: Option<HostLauncherSpec>,
}

const CUDA_SPEC: GpuDialectSpec = GpuDialectSpec {
    dialect: LoopDialect::Cuda,
    kernel_suffix: "cuda",
    header_lines: &[
        "// Auto-generated by CastForge CUDA Backend",
        "#include <cuda_runtime.h>",
        "#include <math.h>",
    ],
    emit_stdint_and_string_includes: true,
    header_trailing_blank_line: true,
    emit_f16_helpers: true,
    addr_space_prefix: "",
    ptr_qualifier: " __restrict__",
    indexed_buffer_attr: false,
    extra_sig_param: None,
    schedule_comment_delims: None,
    workgroup_attr: KernelWorkgroupAttr::None,
    kernel_prefix: "extern \"C\" __global__ void",
    thread_decl: Some("    const int tid = blockIdx.x * blockDim.x + threadIdx.x;"),
    tid_var: "tid",
    use_grid_stride_for_top_level_for: true,
    host_launcher: Some(HostLauncherSpec {
        always_emit: true,
        error_type: "cudaError_t",
        get_last_error_fn: "cudaGetLastError",
        malloc_fn: "cudaMalloc",
        memcpy_fn: "cudaMemcpy",
        memcpy_h2d: "cudaMemcpyHostToDevice",
        memset_fn: "cudaMemset",
        success_code: "cudaSuccess",
        invalid_value_code: "cudaErrorInvalidValue",
        free_call_prefix: "cudaFree",
        prof_guard: "CASTFORGE_ENABLE_NVTX",
        prof_header: "#include <nvToolsExt.h>",
        prof_push_fn: "nvtxRangePushA",
        prof_pop_fn: "nvtxRangePop",
        launch_syntax: LaunchSyntax::TripleChevron,
    }),
};

const HIP_SPEC: GpuDialectSpec = GpuDialectSpec {
    dialect: LoopDialect::Hip,
    kernel_suffix: "hip",
    header_lines: &[
        "// Auto-generated by CastForge AMD ROCm HIP Backend",
        "#include <hip/hip_runtime.h>",
        "#include <math.h>",
    ],
    emit_stdint_and_string_includes: true,
    header_trailing_blank_line: true,
    emit_f16_helpers: true,
    addr_space_prefix: "",
    ptr_qualifier: " __restrict__",
    indexed_buffer_attr: false,
    extra_sig_param: None,
    schedule_comment_delims: None,
    workgroup_attr: KernelWorkgroupAttr::None,
    kernel_prefix: "extern \"C\" __global__ void",
    thread_decl: Some("    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);"),
    tid_var: "tid",
    use_grid_stride_for_top_level_for: false,
    host_launcher: Some(HostLauncherSpec {
        always_emit: true,
        error_type: "hipError_t",
        get_last_error_fn: "hipGetLastError",
        malloc_fn: "hipMalloc",
        memcpy_fn: "hipMemcpy",
        memcpy_h2d: "hipMemcpyHostToDevice",
        memset_fn: "hipMemset",
        success_code: "hipSuccess",
        invalid_value_code: "hipErrorInvalidValue",
        free_call_prefix: "(void)hipFree",
        prof_guard: "CASTFORGE_ENABLE_ROCTX",
        prof_header: "#include <roctx.h>",
        prof_push_fn: "roctxRangePushA",
        prof_pop_fn: "roctxRangePop",
        launch_syntax: LaunchSyntax::HipGgl,
    }),
};

const MSL_SPEC: GpuDialectSpec = GpuDialectSpec {
    dialect: LoopDialect::Msl,
    kernel_suffix: "msl",
    header_lines: &[
        "// Auto-generated by CastForge Metal (MSL) Backend",
        "#include <metal_stdlib>",
        "using namespace metal;",
    ],
    emit_stdint_and_string_includes: false,
    header_trailing_blank_line: true,
    emit_f16_helpers: false,
    addr_space_prefix: "device ",
    ptr_qualifier: "",
    indexed_buffer_attr: true,
    extra_sig_param: Some("uint gid [[thread_position_in_grid]]"),
    schedule_comment_delims: Some(("// ", "")),
    workgroup_attr: KernelWorkgroupAttr::MslMaxThreads,
    kernel_prefix: "kernel void",
    thread_decl: None,
    tid_var: "gid",
    use_grid_stride_for_top_level_for: false,
    host_launcher: None,
};

const OPENCL_SPEC: GpuDialectSpec = GpuDialectSpec {
    dialect: LoopDialect::OpenCl,
    kernel_suffix: "opencl",
    header_lines: &["/* Auto-generated by CastForge OpenCL C Backend */"],
    emit_stdint_and_string_includes: false,
    header_trailing_blank_line: false,
    emit_f16_helpers: true,
    addr_space_prefix: "__global ",
    ptr_qualifier: " restrict",
    indexed_buffer_attr: false,
    extra_sig_param: None,
    schedule_comment_delims: Some(("/* ", " */")),
    workgroup_attr: KernelWorkgroupAttr::OpenClSizeHint,
    kernel_prefix: "__kernel void",
    thread_decl: Some("    const int gid = (int)get_global_id(0);"),
    tid_var: "gid",
    use_grid_stride_for_top_level_for: false,
    host_launcher: None,
};

fn emit_kernel_workgroup_attr(
    out: &mut String,
    attr: KernelWorkgroupAttr,
    block_dim: u32,
) -> Result<()> {
    match attr {
        KernelWorkgroupAttr::None => {}
        KernelWorkgroupAttr::MslMaxThreads => {
            if (1..=crate::codegen::MAX_GPU_WORKGROUP_SIZE).contains(&block_dim) {
                writeln!(out, "[[max_total_threads_per_threadgroup({block_dim})]]")?;
            }
        }
        KernelWorkgroupAttr::OpenClSizeHint => {
            writeln!(
                out,
                "__attribute__((work_group_size_hint({block_dim}, 1, 1)))"
            )?;
        }
    }
    Ok(())
}

fn emit_gpu_c_from_loop_ir(
    loop_mod: &LoopModule,
    block_dim: u32,
    dense_const_fast_threshold: usize,
    spec: &GpuDialectSpec,
) -> Result<String> {
    let has_prof = spec.host_launcher.is_some()
        && loop_mod
            .kernels
            .iter()
            .any(|k| !collect_kernel_profile_labels(&k.body).is_empty());
    let need_f16 = spec.emit_f16_helpers
        && loop_mod
            .kernels
            .iter()
            .any(|k| k.uses_dtype(LoopDType::F16));
    let need_bf16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::BF16));
    let need_stdint = spec.emit_stdint_and_string_includes
        && loop_mod.kernels.iter().any(|k| k.uses_int_or_half_types());

    let mut out = String::with_capacity(estimate_loop_module_output_capacity(loop_mod));
    for line in spec.header_lines {
        writeln!(out, "{line}")?;
    }
    if need_stdint {
        writeln!(out, "#include <stdint.h>")?;
    }
    if spec.emit_stdint_and_string_includes && (need_f16 || need_bf16) {
        writeln!(out, "#include <string.h>")?;
    }
    if has_prof && let Some(launcher) = &spec.host_launcher {
        writeln!(out, "#ifdef {}", launcher.prof_guard)?;
        writeln!(out, "{}", launcher.prof_header)?;
        writeln!(out, "#endif")?;
    }
    if spec.header_trailing_blank_line {
        writeln!(out)?;
    }
    emit_half_conversion_helpers(&mut out, spec.dialect, need_f16, need_bf16)?;
    super::loop_emit::emit_round_ties_even_helpers(&mut out, spec.dialect, loop_mod)?;

    for kernel in &loop_mod.kernels {
        let gpu_plan = split_gpu_stages_with_options(kernel, spec.host_launcher.is_some());
        let has_gpu_buffers = gpu_plan.arena_len > 0
            || gpu_plan.const_buf_bytes > 0
            || !gpu_plan.non_arena_bufs.is_empty();
        let multi_stage = gpu_plan.stages.len() > 1 || has_gpu_buffers;

        let param_names: HashSet<&str> = kernel.params.iter().map(|(n, _)| n.as_str()).collect();
        let fmt_param = |is_const: bool, ty: &str, name: &str, idx: usize| -> String {
            let const_kw = if is_const { "const " } else { "" };
            let attr = if spec.indexed_buffer_attr {
                format!(" [[buffer({idx})]]")
            } else {
                String::new()
            };
            format!(
                "{}{const_kw}{ty}*{} {name}{attr}",
                spec.addr_space_prefix, spec.ptr_qualifier
            )
        };

        let out_names: Vec<&str> = kernel.outputs.iter().map(|(n, _)| n.as_str()).collect();
        let emit_stmt = |out: &mut String, stmt: &LoopStmt| -> Result<()> {
            if let LoopStmt::TiledGemm(g) = stmt {
                return super::loop_gemm::emit_gpu_c_tiled_gemm(
                    out,
                    g,
                    spec.dialect,
                    block_dim,
                    1,
                    &kernel.buffer_dtypes,
                );
            }
            let grid_stride =
                spec.use_grid_stride_for_top_level_for && matches!(stmt, LoopStmt::For { .. });
            emit_c_family_loop_stmt_with_threshold(
                out,
                stmt,
                &out_names,
                spec.dialect,
                spec.tid_var,
                1,
                !grid_stride,
                grid_stride,
                &kernel.buffer_dtypes,
                None,
                dense_const_fast_threshold,
            )
        };

        if multi_stage {
            if let Some((prefix, suffix)) = spec.schedule_comment_delims {
                let mut ws_desc: Vec<String> = Vec::new();
                if gpu_plan.arena_len > 0 {
                    ws_desc.push(format!("cf_arena:{}xf32", gpu_plan.arena_len));
                }
                for (n, l) in &gpu_plan.non_arena_bufs {
                    ws_desc.push(format!("{n}:{l}x{}", kernel.buffer_dtype(n).ir_name()));
                }
                if spec.dialect == LoopDialect::Msl {
                    writeln!(
                        out,
                        "{prefix}Dispatch schedule for {}: workspaces=[{}], \
                         threads_per_threadgroup={block_dim}{suffix}",
                        kernel.name,
                        ws_desc.join(", ")
                    )?;
                } else {
                    writeln!(
                        out,
                        "{prefix}Dispatch schedule for {}: workspaces=[{}]{suffix}",
                        kernel.name,
                        ws_desc.join(", ")
                    )?;
                }
            }
            let total_stages = gpu_plan.stages.len();
            for (s_idx, stage) in gpu_plan.stages.iter().enumerate() {
                let mut stage_sig_params = Vec::with_capacity(stage.referenced_bufs.len() + 1);
                for (buf_idx, &buf_name) in stage.referenced_bufs.iter().enumerate() {
                    let is_const = param_names.contains(buf_name) || buf_name == "cf_consts";
                    let ty = if buf_name == "cf_arena" {
                        "float"
                    } else if buf_name == "cf_consts" {
                        "unsigned char"
                    } else {
                        target_type_name(kernel.buffer_dtype(buf_name), spec.dialect)
                    };
                    stage_sig_params.push(fmt_param(is_const, ty, buf_name, buf_idx));
                }
                let is_tiled_gemm = find_tiled_gemm(&stage.stmts).is_some();
                if spec.dialect == LoopDialect::Msl && is_tiled_gemm {
                    stage_sig_params.push(
                        "uint wgid [[threadgroup_position_in_grid]], \
                         uint lid [[thread_position_in_threadgroup]]"
                            .to_string(),
                    );
                } else if let Some(extra) = spec.extra_sig_param {
                    stage_sig_params.push(extra.to_string());
                }
                let stage_sig_joined = stage_sig_params.join(", ");
                let fn_name =
                    stage_kernel_name(&kernel.name, spec.kernel_suffix, s_idx, total_stages);
                emit_kernel_workgroup_attr(&mut out, spec.workgroup_attr, block_dim)?;
                writeln!(
                    out,
                    "{} {fn_name}({stage_sig_joined}) {{",
                    spec.kernel_prefix
                )?;
                if !is_tiled_gemm && let Some(decl) = spec.thread_decl {
                    writeln!(out, "{decl}")?;
                }
                for &idx in &stage.referenced_arena_indices {
                    let (name, _, off) = &gpu_plan.arena_bufs[idx];
                    writeln!(
                        out,
                        "    {}float* {name} = cf_arena + {off};",
                        spec.addr_space_prefix
                    )?;
                }
                for &idx in &stage.referenced_const_indices {
                    let hc = &gpu_plan.host_consts[idx];
                    let ty = target_type_name(hc.dtype, spec.dialect);
                    writeln!(
                        out,
                        "    const {ty}* {} = (const {ty}*)(cf_consts + {}u);",
                        hc.name, hc.byte_offset
                    )?;
                }
                for c in &stage.comments {
                    let safe = crate::codegen::sanitize_comment(c);
                    writeln!(out, "    // {safe}")?;
                }
                for stmt in &stage.stmts {
                    emit_stmt(&mut out, stmt)?;
                }
                writeln!(out, "}}\n")?;
            }
        } else {
            let mut sig_params = Vec::with_capacity(kernel.params.len() + 2);
            let mut buf_idx = 0usize;
            for (n, _) in &kernel.params {
                let ty = target_type_name(kernel.buffer_dtype(n), spec.dialect);
                sig_params.push(fmt_param(true, ty, n, buf_idx));
                buf_idx += 1;
            }
            for (out_name, _) in &kernel.outputs {
                let out_ty = target_type_name(kernel.buffer_dtype(out_name), spec.dialect);
                sig_params.push(fmt_param(false, out_ty, out_name, buf_idx));
                buf_idx += 1;
            }
            let is_tiled_gemm = find_tiled_gemm_in_slice(&kernel.body).is_some();
            if spec.dialect == LoopDialect::Msl && is_tiled_gemm {
                sig_params.push(
                    "uint wgid [[threadgroup_position_in_grid]], \
                     uint lid [[thread_position_in_threadgroup]]"
                        .to_string(),
                );
            } else if let Some(extra) = spec.extra_sig_param {
                sig_params.push(extra.to_string());
            }
            let sig_joined = sig_params.join(", ");
            if spec.dialect == LoopDialect::Msl {
                writeln!(
                    out,
                    "// Dispatch schedule for {}: threads_per_threadgroup={block_dim}",
                    kernel.name
                )?;
            }
            emit_kernel_workgroup_attr(&mut out, spec.workgroup_attr, block_dim)?;
            writeln!(
                out,
                "{} {}_{}_kernel({sig_joined}) {{",
                spec.kernel_prefix, kernel.name, spec.kernel_suffix
            )?;
            if !is_tiled_gemm && let Some(decl) = spec.thread_decl {
                writeln!(out, "{decl}")?;
            }
            for stmt in &kernel.body {
                emit_stmt(&mut out, stmt)?;
            }
            writeln!(out, "}}\n")?;
        }

        if let Some(launcher) = &spec.host_launcher {
            emit_host_launcher(
                &mut out,
                kernel,
                &gpu_plan,
                block_dim,
                dense_const_fast_threshold,
                spec,
                launcher,
            )?;
        }
    }
    Ok(out)
}

fn host_const_array_name(kernel_name: &str, idx: usize) -> String {
    format!("_cf_const_{kernel_name}_{idx}")
}

fn emit_host_dense_const_array(
    out: &mut String,
    kernel_name: &str,
    idx: usize,
    hc: &HostConstBuf<'_>,
    dialect: LoopDialect,
    dense_const_fast_threshold: usize,
) -> Result<()> {
    if hc.len == 0 {
        return Ok(());
    }
    let ty = target_type_name(hc.dtype, dialect);
    let arr_name = host_const_array_name(kernel_name, idx);
    match hc.values {
        ConstFillValues::Dense(vals) => {
            write!(out, "static const {ty} {arr_name}[{}] = {{ ", vals.len())?;
            if hc.dtype == LoopDType::F32 && vals.len() >= dense_const_fast_threshold {
                write_c_f32_hex_array(out, vals);
            } else {
                for (i, &v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_const_elem_lit(out, Some(v), None, None, hc.dtype, dialect)?;
                }
            }
            writeln!(out, " }};")?;
        }
        ConstFillValues::DenseF64(vals) => {
            write!(out, "static const {ty} {arr_name}[{}] = {{ ", vals.len())?;
            for (i, &v) in vals.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_const_elem_lit(out, None, Some(v), None, hc.dtype, dialect)?;
            }
            writeln!(out, " }};")?;
        }
        ConstFillValues::DenseInt(vals) => {
            write!(out, "static const {ty} {arr_name}[{}] = {{ ", vals.len())?;
            for (i, &v) in vals.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_const_elem_lit(out, None, None, Some(v), hc.dtype, dialect)?;
            }
            writeln!(out, " }};")?;
        }
        ConstFillValues::Splat { .. }
        | ConstFillValues::SplatF64 { .. }
        | ConstFillValues::SplatInt { .. } => {}
    }
    Ok(())
}

fn emit_host_const_upload(
    out: &mut String,
    kernel_name: &str,
    idx: usize,
    hc: &HostConstBuf<'_>,
    consts_ptr: &str,
    dialect: LoopDialect,
    launcher: &HostLauncherSpec,
) -> Result<()> {
    if hc.len == 0 {
        return Ok(());
    }
    let ty = target_type_name(hc.dtype, dialect);
    let off = hc.byte_offset;
    match hc.values {
        ConstFillValues::Dense(_) | ConstFillValues::DenseF64(_) | ConstFillValues::DenseInt(_) => {
            let arr_name = host_const_array_name(kernel_name, idx);
            writeln!(
                out,
                "    cf_err = {}({consts_ptr} + {off}u, {arr_name}, sizeof({arr_name}), {});",
                launcher.memcpy_fn, launcher.memcpy_h2d
            )?;
            writeln!(out, "    if (cf_err != {}) {{", launcher.success_code)?;
            writeln!(out, "        goto cf_cleanup;")?;
            writeln!(out, "    }}")?;
        }
        ConstFillValues::Splat { .. }
        | ConstFillValues::SplatF64 { .. }
        | ConstFillValues::SplatInt { .. }
            if is_zero_splat(hc.values) =>
        {
            writeln!(
                out,
                "    cf_err = {}({consts_ptr} + {off}u, 0, {}u * sizeof({ty}));",
                launcher.memset_fn, hc.len
            )?;
            writeln!(out, "    if (cf_err != {}) {{", launcher.success_code)?;
            writeln!(out, "        goto cf_cleanup;")?;
            writeln!(out, "    }}")?;
        }
        ConstFillValues::Splat { value, len } => {
            emit_host_splat_upload(out, consts_ptr, off, *len, ty, launcher, |buf| {
                write_const_elem_lit(buf, Some(*value), None, None, hc.dtype, dialect)
            })?;
        }
        ConstFillValues::SplatF64 { value, len } => {
            emit_host_splat_upload(out, consts_ptr, off, *len, ty, launcher, |buf| {
                write_const_elem_lit(buf, None, Some(*value), None, hc.dtype, dialect)
            })?;
        }
        ConstFillValues::SplatInt { value, len } => {
            emit_host_splat_upload(out, consts_ptr, off, *len, ty, launcher, |buf| {
                write_const_elem_lit(buf, None, None, Some(*value), hc.dtype, dialect)
            })?;
        }
    }
    Ok(())
}

fn emit_host_splat_upload<F>(
    out: &mut String,
    consts_ptr: &str,
    byte_offset: usize,
    len: usize,
    ty: &str,
    launcher: &HostLauncherSpec,
    write_lit: F,
) -> Result<()>
where
    F: FnOnce(&mut String) -> Result<()>,
{
    const HOST_SPLAT_CHUNK: usize = 256;
    writeln!(out, "    {{")?;
    if len <= HOST_SPLAT_CHUNK {
        writeln!(out, "        {ty} _cf_splat[{len}];")?;
        write!(
            out,
            "        for (size_t _ci = 0; _ci < {len}u; ++_ci) {{ _cf_splat[_ci] = "
        )?;
        write_lit(out)?;
        writeln!(out, "; }}")?;
        writeln!(
            out,
            "        cf_err = {}({consts_ptr} + {byte_offset}u, _cf_splat, sizeof(_cf_splat), {});",
            launcher.memcpy_fn, launcher.memcpy_h2d
        )?;
        writeln!(out, "        if (cf_err != {}) {{", launcher.success_code)?;
        writeln!(out, "            goto cf_cleanup;")?;
        writeln!(out, "        }}")?;
    } else {
        writeln!(out, "        {ty} _cf_splat[{HOST_SPLAT_CHUNK}];")?;
        write!(
            out,
            "        for (size_t _ci = 0; _ci < {HOST_SPLAT_CHUNK}u; ++_ci) {{ _cf_splat[_ci] = "
        )?;
        write_lit(out)?;
        writeln!(out, "; }}")?;
        writeln!(
            out,
            "        for (size_t _off = 0; _off < {len}u; _off += {HOST_SPLAT_CHUNK}u) {{"
        )?;
        writeln!(
            out,
            "            const size_t _cnt = ({len}u - _off) < {HOST_SPLAT_CHUNK}u \
             ? ({len}u - _off) : {HOST_SPLAT_CHUNK}u;"
        )?;
        writeln!(
            out,
            "            cf_err = {}({consts_ptr} + {byte_offset}u + _off * sizeof({ty}), \
             _cf_splat, _cnt * sizeof({ty}), {});",
            launcher.memcpy_fn, launcher.memcpy_h2d
        )?;
        writeln!(
            out,
            "            if (cf_err != {}) {{",
            launcher.success_code
        )?;
        writeln!(out, "                goto cf_cleanup;")?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
    }
    writeln!(out, "    }}")?;
    Ok(())
}

fn emit_host_launcher(
    out: &mut String,
    kernel: &LoopKernel,
    gpu_plan: &GpuKernelPlan<'_>,
    block_dim: u32,
    dense_const_fast_threshold: usize,
    spec: &GpuDialectSpec,
    launcher: &HostLauncherSpec,
) -> Result<()> {
    let has_gpu_buffers = gpu_plan.arena_len > 0
        || gpu_plan.const_buf_bytes > 0
        || !gpu_plan.non_arena_bufs.is_empty();
    let multi_stage = gpu_plan.stages.len() > 1 || has_gpu_buffers;
    let prof_labels = collect_kernel_profile_labels(&kernel.body);
    if !launcher.always_emit && prof_labels.is_empty() && !multi_stage {
        return Ok(());
    }

    for (idx, hc) in gpu_plan.host_consts.iter().enumerate() {
        emit_host_dense_const_array(
            out,
            &kernel.name,
            idx,
            hc,
            spec.dialect,
            dense_const_fast_threshold,
        )?;
    }

    let mut host_params: Vec<String> = kernel
        .params
        .iter()
        .map(|(n, _)| {
            let ty = target_type_name(kernel.buffer_dtype(n), spec.dialect);
            format!("const {ty}* {n}")
        })
        .collect();
    let mut host_arg_names: Vec<&str> = kernel.params.iter().map(|(n, _)| n.as_str()).collect();
    for (out_name, _) in &kernel.outputs {
        let out_ty = target_type_name(kernel.buffer_dtype(out_name), spec.dialect);
        host_params.push(format!("{out_ty}* {out_name}"));
        host_arg_names.push(out_name.as_str());
    }

    let mut dev_allocs: Vec<(String, String, String)> = Vec::new();
    if gpu_plan.arena_len > 0 {
        dev_allocs.push((
            "cf_arena".to_string(),
            "float".to_string(),
            format!("{}u * sizeof(float)", gpu_plan.arena_len),
        ));
    }
    if gpu_plan.const_buf_bytes > 0 {
        dev_allocs.push((
            "cf_consts".to_string(),
            "unsigned char".to_string(),
            format!("{}u", gpu_plan.const_buf_bytes),
        ));
    }
    for (ws_name, ws_len) in &gpu_plan.non_arena_bufs {
        let ws_ty = target_type_name(kernel.buffer_dtype(ws_name), spec.dialect);
        dev_allocs.push((
            ws_name.clone(),
            ws_ty.to_string(),
            format!("{}u * sizeof({ws_ty})", (*ws_len).max(1)),
        ));
    }

    let prefix = format!("{}_{}", kernel.name, spec.kernel_suffix);
    let handle_struct = format!("{prefix}_handle");
    let handle_type = format!("{prefix}_handle_t");

    writeln!(out, "typedef struct {handle_struct} {{")?;
    if dev_allocs.is_empty() {
        writeln!(out, "    int _cf_unused;")?;
    } else {
        for (name, ty, _) in &dev_allocs {
            writeln!(out, "    {ty}* {name};")?;
        }
    }
    writeln!(out, "}} {handle_type};\n")?;

    // Persistent handle destroy: frees all device allocations in reverse order.
    writeln!(
        out,
        "extern \"C\" void {prefix}_destroy({handle_type}* handle) {{"
    )?;
    if dev_allocs.is_empty() {
        writeln!(out, "    (void)handle;")?;
    } else {
        writeln!(out, "    if (!handle) {{")?;
        writeln!(out, "        return;")?;
        writeln!(out, "    }}")?;
        for (name, ty, _) in dev_allocs.iter().rev() {
            writeln!(out, "    {ty}* {name} = handle->{name};")?;
            writeln!(out, "    handle->{name} = nullptr;")?;
            writeln!(
                out,
                "    if ({name}) {}({name});",
                launcher.free_call_prefix
            )?;
        }
    }
    writeln!(out, "}}\n")?;

    // Persistent handle create: allocates device buffers once and uploads host constants once.
    writeln!(
        out,
        "extern \"C\" {} {prefix}_create({handle_type}* handle) {{",
        launcher.error_type
    )?;
    writeln!(
        out,
        "    {} cf_err = {};",
        launcher.error_type, launcher.success_code
    )?;
    writeln!(out, "    if (!handle) {{")?;
    writeln!(out, "        return {};", launcher.invalid_value_code)?;
    writeln!(out, "    }}")?;
    if dev_allocs.is_empty() {
        writeln!(out, "    handle->_cf_unused = 0;")?;
        writeln!(out, "    return cf_err;")?;
    } else {
        for (name, ty, _) in &dev_allocs {
            writeln!(out, "    {ty}* {name} = nullptr;")?;
        }
        for (name, _, size_expr) in &dev_allocs {
            writeln!(
                out,
                "    cf_err = {}((void**)&{name}, {size_expr});",
                launcher.malloc_fn
            )?;
            writeln!(out, "    if (cf_err != {}) {{", launcher.success_code)?;
            writeln!(out, "        goto cf_cleanup;")?;
            writeln!(out, "    }}")?;
        }
        for (idx, hc) in gpu_plan.host_consts.iter().enumerate() {
            emit_host_const_upload(
                out,
                &kernel.name,
                idx,
                hc,
                "cf_consts",
                spec.dialect,
                launcher,
            )?;
        }
        for (name, _, _) in &dev_allocs {
            writeln!(out, "    handle->{name} = {name};")?;
        }
        writeln!(out, "    return cf_err;")?;
        writeln!(out, "cf_cleanup:")?;
        for (name, _, _) in &dev_allocs {
            writeln!(out, "    handle->{name} = {name};")?;
        }
        writeln!(out, "    {prefix}_destroy(handle);")?;
        writeln!(out, "    return cf_err;")?;
    }
    writeln!(out, "}}\n")?;

    // Persistent handle run: steady-state execution with zero malloc/memcpy/free calls.
    writeln!(
        out,
        "// Steady-state execution using a persistent handle (zero alloc/copy/free)."
    )?;
    writeln!(
        out,
        "// Not thread-safe on the same handle: kernels mutate device scratch buffers"
    )?;
    writeln!(
        out,
        "// (e.g. cf_arena / non-arena workspaces); synchronize or use one handle per stream."
    )?;
    let run_sig_params = if host_params.is_empty() {
        format!("{handle_type}* handle")
    } else {
        format!("{handle_type}* handle, {}", host_params.join(", "))
    };
    writeln!(
        out,
        "extern \"C\" {} {prefix}_run({run_sig_params}) {{",
        launcher.error_type
    )?;
    writeln!(
        out,
        "    {} cf_err = {};",
        launcher.error_type, launcher.success_code
    )?;
    writeln!(out, "    if (!handle) {{")?;
    writeln!(out, "        return {};", launcher.invalid_value_code)?;
    writeln!(out, "    }}")?;
    for (name, ty, _) in &dev_allocs {
        writeln!(out, "    {ty}* {name} = handle->{name};")?;
        writeln!(out, "    if (!{name}) {{")?;
        writeln!(out, "        return {};", launcher.invalid_value_code)?;
        writeln!(out, "    }}")?;
    }

    let pad = "    ";
    if !prof_labels.is_empty() {
        let range_label = format!("{}:{}", kernel.name, prof_labels.join("+"));
        writeln!(out, "#ifdef {}", launcher.prof_guard)?;
        writeln!(out, "{pad}{}(\"{range_label}\");", launcher.prof_push_fn)?;
        writeln!(out, "#endif")?;
    }
    writeln!(out, "{pad}const unsigned int threads = {block_dim}u;")?;
    let emit_launch =
        |out: &mut String, indent: &str, fn_name: &str, grid: &str, args: &str| -> Result<()> {
            match launcher.launch_syntax {
                LaunchSyntax::TripleChevron => {
                    writeln!(out, "{indent}{fn_name}<<<{grid}, threads>>>({args});")?;
                }
                LaunchSyntax::HipGgl => {
                    if args.is_empty() {
                        writeln!(
                            out,
                            "{indent}hipLaunchKernelGGL({fn_name}, dim3({grid}), dim3(threads), \
                             0, 0);"
                        )?;
                    } else {
                        writeln!(
                            out,
                            "{indent}hipLaunchKernelGGL({fn_name}, dim3({grid}), dim3(threads), \
                             0, 0, {args});"
                        )?;
                    }
                }
            }
            writeln!(out, "{indent}cf_err = {}();", launcher.get_last_error_fn)?;
            Ok(())
        };
    if multi_stage {
        let total_stages = gpu_plan.stages.len();
        if total_stages > 1 {
            let stage_pad = format!("{pad}    ");
            writeln!(out, "{pad}do {{")?;
            for (s_idx, stage) in gpu_plan.stages.iter().enumerate() {
                let fn_name =
                    stage_kernel_name(&kernel.name, spec.kernel_suffix, s_idx, total_stages);
                let grid = if let Some(g) = find_tiled_gemm(&stage.stmts) {
                    let wg_x = super::loop_gemm::gpu_gemm_workgroups_x(g, block_dim, spec.dialect)?;
                    format!("{wg_x}u")
                } else {
                    let stage_elems = u32::try_from(stage.extent.max(1)).map_err(|_| {
                        anyhow::anyhow!(
                            "GPU stage {s_idx} extent {} overflows u32 in kernel `{}`",
                            stage.extent,
                            kernel.name
                        )
                    })?;
                    format!("({stage_elems}u - 1u) / threads + 1u")
                };
                let stage_args = stage.referenced_bufs.join(", ");
                emit_launch(out, &stage_pad, &fn_name, &grid, &stage_args)?;
                writeln!(
                    out,
                    "{stage_pad}if (cf_err != {}) {{",
                    launcher.success_code
                )?;
                writeln!(out, "{stage_pad}    break;")?;
                writeln!(out, "{stage_pad}}}")?;
            }
            writeln!(out, "{pad}}} while (0);")?;
        } else if let Some(stage) = gpu_plan.stages.first() {
            let fn_name = stage_kernel_name(&kernel.name, spec.kernel_suffix, 0, total_stages);
            let grid = if let Some(g) = find_tiled_gemm(&stage.stmts) {
                let wg_x = super::loop_gemm::gpu_gemm_workgroups_x(g, block_dim, spec.dialect)?;
                format!("{wg_x}u")
            } else {
                let stage_elems = u32::try_from(stage.extent.max(1)).map_err(|_| {
                    anyhow::anyhow!(
                        "GPU stage 0 extent {} overflows u32 in kernel `{}`",
                        stage.extent,
                        kernel.name
                    )
                })?;
                format!("({stage_elems}u - 1u) / threads + 1u")
            };
            let stage_args = stage.referenced_bufs.join(", ");
            emit_launch(out, pad, &fn_name, &grid, &stage_args)?;
        }
    } else {
        if let Some(g) = find_tiled_gemm_in_slice(&kernel.body) {
            let wg_x = super::loop_gemm::gpu_gemm_workgroups_x(g, block_dim, spec.dialect)?;
            writeln!(out, "{pad}const unsigned int blocks = {wg_x}u;")?;
        } else {
            let total_raw = kernel
                .outputs
                .iter()
                .map(|(_, l)| *l)
                .max()
                .unwrap_or(1)
                .max(1);
            let total = u32::try_from(total_raw).map_err(|_| {
                anyhow::anyhow!(
                    "GPU launch extent {total_raw} overflows u32 in kernel `{}`",
                    kernel.name
                )
            })?;
            writeln!(
                out,
                "{pad}const unsigned int blocks = ({total}u - 1u) / threads + 1u;"
            )?;
        }
        let fn_name = format!("{prefix}_kernel");
        let single_args: Vec<&str> = kernel
            .params
            .iter()
            .map(|(n, _)| n.as_str())
            .chain(kernel.outputs.iter().map(|(n, _)| n.as_str()))
            .collect();
        emit_launch(out, pad, &fn_name, "blocks", &single_args.join(", "))?;
    }
    if !prof_labels.is_empty() {
        writeln!(out, "#ifdef {}", launcher.prof_guard)?;
        writeln!(out, "{pad}{}();", launcher.prof_pop_fn)?;
        writeln!(out, "#endif")?;
    }
    writeln!(out, "    return cf_err;")?;
    writeln!(out, "}}\n")?;

    // Compatibility single-call wrapper delegating to create, run, and destroy.
    writeln!(
        out,
        "extern \"C\" {} {prefix}_launch({}) {{",
        launcher.error_type,
        host_params.join(", ")
    )?;
    writeln!(out, "    {handle_type} cf_handle = {{}};")?;
    writeln!(
        out,
        "    {} cf_err = {prefix}_create(&cf_handle);",
        launcher.error_type
    )?;
    writeln!(out, "    if (cf_err != {}) {{", launcher.success_code)?;
    writeln!(out, "        return cf_err;")?;
    writeln!(out, "    }}")?;
    let run_call_args = if host_arg_names.is_empty() {
        "&cf_handle".to_string()
    } else {
        format!("&cf_handle, {}", host_arg_names.join(", "))
    };
    writeln!(out, "    cf_err = {prefix}_run({run_call_args});")?;
    writeln!(out, "    {prefix}_destroy(&cf_handle);")?;
    writeln!(out, "    return cf_err;")?;
    writeln!(out, "}}\n")?;
    Ok(())
}

/// Emits CUDA C++ (`.cu`) GPU kernels (`__global__ void`) from a lowered [`LoopModule`].
pub fn emit_cuda_from_loop_ir(loop_mod: &LoopModule, cfg: &TargetConfig) -> Result<String> {
    emit_gpu_c_from_loop_ir(
        loop_mod,
        cfg.wgsl_workgroup_size.max(1),
        cfg.dense_const_fast_threshold,
        &CUDA_SPEC,
    )
}

/// Emits AMD ROCm HIP C++ (`.hip.cpp`) GPU kernels for `module`.
pub fn emit_hip_module_with_config(module: &Module, base_config: &TargetConfig) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    let cfg = base_config.with_module_attributes(module);
    emit_hip_from_loop_ir(&loop_mod, &cfg)
}

/// Emits AMD ROCm HIP C++ (`.hip.cpp`) GPU kernels from a lowered [`LoopModule`].
pub fn emit_hip_from_loop_ir(loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
    emit_gpu_c_from_loop_ir(
        loop_mod,
        config.wgsl_workgroup_size.max(1),
        config.dense_const_fast_threshold,
        &HIP_SPEC,
    )
}

/// Emits Apple Metal Shading Language (`.metal`) GPU compute kernels for `module`.
pub fn emit_msl_module_with_config(module: &Module, base_config: &TargetConfig) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    let cfg = base_config.with_module_attributes(module);
    emit_msl_from_loop_ir_with_config(&loop_mod, &cfg)
}

/// Emits Apple Metal Shading Language (`.metal`) GPU compute kernels from a lowered [`LoopModule`]
/// using default [`TargetConfig`] settings.
pub fn emit_msl_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_msl_from_loop_ir_with_config(loop_mod, &TargetConfig::default())
}

/// Emits Apple Metal Shading Language (`.metal`) GPU compute kernels from a lowered [`LoopModule`]
/// parameterized by [`TargetConfig`].
pub fn emit_msl_from_loop_ir_with_config(
    loop_mod: &LoopModule,
    config: &TargetConfig,
) -> Result<String> {
    emit_gpu_c_from_loop_ir(
        loop_mod,
        config.wgsl_workgroup_size.max(1),
        config.dense_const_fast_threshold,
        &MSL_SPEC,
    )
}

/// Emits Khronos OpenCL C (`.cl`) compute kernels for `module`.
pub fn emit_opencl_module_with_config(
    module: &Module,
    base_config: &TargetConfig,
) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    let cfg = base_config.with_module_attributes(module);
    emit_opencl_from_loop_ir_with_config(&loop_mod, &cfg)
}

/// Emits Khronos OpenCL C (`.cl`) compute kernels from a lowered [`LoopModule`] using default
/// [`TargetConfig`] settings.
pub fn emit_opencl_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_opencl_from_loop_ir_with_config(loop_mod, &TargetConfig::default())
}

/// Emits Khronos OpenCL C (`.cl`) compute kernels from a lowered [`LoopModule`] parameterized by
/// [`TargetConfig`].
pub fn emit_opencl_from_loop_ir_with_config(
    loop_mod: &LoopModule,
    config: &TargetConfig,
) -> Result<String> {
    emit_gpu_c_from_loop_ir(
        loop_mod,
        config.wgsl_workgroup_size.max(1),
        config.dense_const_fast_threshold,
        &OPENCL_SPEC,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn split_gpu_stages_reports_collapsed_extents_for_conv2d_and_matmul() {
        let cfg = TargetConfig::default();

        // Batch-1 4D NHWC conv2d: 1x6x5x3 conv 3x3x3x4 -> 1x4x3x4 (extent = 48, not 1)
        let conv_b1 = parse_mlir(
            r#"
module @conv_b1 {
  func.func @forward(%x: tensor<1x6x5x3xf32>, %w: tensor<3x3x3x4xf32>) -> tensor<1x4x3x4xf32> {
    %y = stablehlo.convolution %x, %w
      : (tensor<1x6x5x3xf32>, tensor<3x3x3x4xf32>) -> tensor<1x4x3x4xf32>
    func.return %y : tensor<1x4x3x4xf32>
  }
}
"#,
        )
        .expect("parse conv_b1");
        let conv_b1_loop = try_lower_to_loop_ir(&conv_b1, &cfg).expect("lower conv_b1");
        let conv_b1_plan = split_gpu_stages(&conv_b1_loop.kernels[0]);
        assert_eq!(conv_b1_plan.stages.len(), 1);
        assert_eq!(
            conv_b1_plan.stages[0].extent, 48,
            "batch-1 conv2d must launch batch*h_out*w_out*c_out threads, not 1"
        );

        // Multi-batch 4D NHWC conv2d: 2x5x4x2 conv 3x3x2x5 -> 2x3x2x5 (extent = 60)
        let conv_b2 = parse_mlir(
            r#"
module @conv_b2 {
  func.func @forward(%x: tensor<2x5x4x2xf32>, %w: tensor<3x3x2x5xf32>) -> tensor<2x3x2x5xf32> {
    %y = stablehlo.convolution %x, %w
      : (tensor<2x5x4x2xf32>, tensor<3x3x2x5xf32>) -> tensor<2x3x2x5xf32>
    func.return %y : tensor<2x3x2x5xf32>
  }
}
"#,
        )
        .expect("parse conv_b2");
        let conv_b2_loop = try_lower_to_loop_ir(&conv_b2, &cfg).expect("lower conv_b2");
        let conv_b2_plan = split_gpu_stages(&conv_b2_loop.kernels[0]);
        assert_eq!(conv_b2_plan.stages.len(), 1);
        assert_eq!(conv_b2_plan.stages[0].extent, 60);

        // 2D GEMV (m == 1): 1x8 @ 8x16 -> 1x16 (extent = 16, not 1)
        let gemv = parse_mlir(
            r#"
module @gemv {
  func.func @forward(%a: tensor<1x8xf32>, %b: tensor<8x16xf32>) -> tensor<1x16xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<1x8xf32>, tensor<8x16xf32>) -> tensor<1x16xf32>
    func.return %c : tensor<1x16xf32>
  }
}
"#,
        )
        .expect("parse gemv");
        let gemv_loop = try_lower_to_loop_ir(&gemv, &cfg).expect("lower gemv");
        let gemv_plan = split_gpu_stages(&gemv_loop.kernels[0]);
        assert_eq!(gemv_plan.stages.len(), 1);
        assert_eq!(
            gemv_plan.stages[0].extent, 16,
            "GEMV (m==1) must launch m*n threads, not 1"
        );

        // Batched matmul (batch == 1 and batch == 3):
        let bmm_b1 = parse_mlir(
            r#"
module @bmm_b1 {
  func.func @forward(%a: tensor<1x4x8xf32>, %b: tensor<1x8x6xf32>) -> tensor<1x4x6xf32> {
    %c = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [1]
      : (tensor<1x4x8xf32>, tensor<1x8x6xf32>) -> tensor<1x4x6xf32>
    func.return %c : tensor<1x4x6xf32>
  }
}
"#,
        )
        .expect("parse bmm_b1");
        let bmm_b1_loop = try_lower_to_loop_ir(&bmm_b1, &cfg).expect("lower bmm_b1");
        let bmm_b1_plan = split_gpu_stages(&bmm_b1_loop.kernels[0]);
        assert_eq!(bmm_b1_plan.stages.len(), 1);
        assert_eq!(bmm_b1_plan.stages[0].extent, 24);

        let bmm_b3 = parse_mlir(
            r#"
module @bmm_b3 {
  func.func @forward(%a: tensor<3x4x8xf32>, %b: tensor<3x8x6xf32>) -> tensor<3x4x6xf32> {
    %c = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [1]
      : (tensor<3x4x8xf32>, tensor<3x8x6xf32>) -> tensor<3x4x6xf32>
    func.return %c : tensor<3x4x6xf32>
  }
}
"#,
        )
        .expect("parse bmm_b3");
        let bmm_b3_loop = try_lower_to_loop_ir(&bmm_b3, &cfg).expect("lower bmm_b3");
        let bmm_b3_plan = split_gpu_stages(&bmm_b3_loop.kernels[0]);
        assert_eq!(bmm_b3_plan.stages.len(), 1);
        assert_eq!(bmm_b3_plan.stages[0].extent, 72);
    }
}
