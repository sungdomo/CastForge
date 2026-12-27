//! C-like GPU Kernel Code Generators: NVIDIA CUDA (`.cu`), AMD ROCm HIP (`.hip.cpp`),
//! Apple Metal Shading Language (`.metal`), and Khronos OpenCL C (`.cl`).

use crate::codegen::targets::loop_emit::{
    LoopDialect, emit_c_family_loop_stmt, emit_half_conversion_helpers,
    estimate_loop_module_output_capacity, target_type_name,
};
use crate::codegen::{
    IndexExpr, LoopCond, LoopDType, LoopExpr, LoopKernel, LoopModule, LoopStmt, TargetConfig,
    try_lower_to_loop_ir,
};
use crate::ir::Module;
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub(crate) struct GpuStage<'a> {
    pub(crate) comments: Vec<String>,
    pub(crate) stmts: Vec<&'a LoopStmt>,
    pub(crate) extent: usize,
    pub(crate) referenced_bufs: Vec<&'a str>,
}

pub(crate) struct GpuKernelPlan<'a> {
    pub(crate) workspace_bufs: Vec<(String, usize)>,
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
    }
}

fn collect_stage_referenced_bufs<'a>(
    stmts: &[&'a LoopStmt],
    canonical_order: &HashMap<&'a str, usize>,
) -> Vec<&'a str> {
    let mut refs: HashSet<&'a str> = HashSet::new();
    for stmt in stmts {
        collect_loop_stmt_bufs(stmt, &mut refs);
    }
    let mut ordered: Vec<(usize, &'a str)> = refs
        .into_iter()
        .filter_map(|name| canonical_order.get(name).map(|&rank| (rank, name)))
        .collect();
    ordered.sort_unstable_by_key(|(rank, _)| *rank);
    ordered.into_iter().map(|(_, name)| name).collect()
}

pub(crate) fn split_gpu_stages(kernel: &LoopKernel) -> GpuKernelPlan<'_> {
    let param_names: HashSet<&str> = kernel.params.iter().map(|(n, _)| n.as_str()).collect();
    let mut workspace_bufs: Vec<(String, usize)> = Vec::new();
    let mut workspace_names: Vec<&str> = Vec::new();
    let mut seen_ws: HashSet<&str> = HashSet::new();
    let mut stages: Vec<GpuStage<'_>> = Vec::new();
    let mut pending_comments: Vec<String> = Vec::new();
    let mut pending_assigns: Vec<&LoopStmt> = Vec::new();

    for stmt in &kernel.body {
        match stmt {
            LoopStmt::Alloc { name, len } => {
                if name != &kernel.output.0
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
            LoopStmt::For { upper, .. } => {
                if !pending_assigns.is_empty() {
                    stages.push(GpuStage {
                        comments: Vec::new(),
                        stmts: std::mem::take(&mut pending_assigns),
                        extent: kernel.output.1.max(1),
                        referenced_bufs: Vec::new(),
                    });
                }
                stages.push(GpuStage {
                    comments: std::mem::take(&mut pending_comments),
                    stmts: vec![stmt],
                    extent: (*upper).max(1),
                    referenced_bufs: Vec::new(),
                });
            }
            LoopStmt::Assign { .. }
            | LoopStmt::ConstFill { .. }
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
            extent: kernel.output.1.max(1),
            referenced_bufs: Vec::new(),
        });
    }

    let mut canonical_order: HashMap<&str, usize> =
        HashMap::with_capacity(kernel.params.len() + workspace_names.len() + 1);
    let mut rank = 0usize;
    for (n, _) in &kernel.params {
        canonical_order.entry(n.as_str()).or_insert_with(|| {
            let r = rank;
            rank += 1;
            r
        });
    }
    for &ws_name in &workspace_names {
        canonical_order.entry(ws_name).or_insert_with(|| {
            let r = rank;
            rank += 1;
            r
        });
    }
    canonical_order
        .entry(kernel.output.0.as_str())
        .or_insert(rank);

    for stage in &mut stages {
        stage.referenced_bufs = collect_stage_referenced_bufs(&stage.stmts, &canonical_order);
    }

    GpuKernelPlan {
        workspace_bufs,
        stages,
    }
}

pub(crate) fn stage_kernel_name(base: &str, suffix: &str, idx: usize, total: usize) -> String {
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
struct HostLauncherSpec {
    always_emit: bool,
    malloc_fn: &'static str,
    success_code: &'static str,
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
    kernel_prefix: "extern \"C\" __global__ void",
    thread_decl: Some("    const int tid = blockIdx.x * blockDim.x + threadIdx.x;"),
    tid_var: "tid",
    use_grid_stride_for_top_level_for: true,
    host_launcher: Some(HostLauncherSpec {
        always_emit: false,
        malloc_fn: "cudaMalloc",
        success_code: "cudaSuccess",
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
    kernel_prefix: "extern \"C\" __global__ void",
    thread_decl: Some("    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);"),
    tid_var: "tid",
    use_grid_stride_for_top_level_for: false,
    host_launcher: Some(HostLauncherSpec {
        always_emit: true,
        malloc_fn: "hipMalloc",
        success_code: "hipSuccess",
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
    kernel_prefix: "__kernel void",
    thread_decl: Some("    const int gid = (int)get_global_id(0);"),
    tid_var: "gid",
    use_grid_stride_for_top_level_for: false,
    host_launcher: None,
};

fn emit_gpu_c_from_loop_ir(
    loop_mod: &LoopModule,
    block_dim: u32,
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

    for kernel in &loop_mod.kernels {
        let gpu_plan = split_gpu_stages(kernel);
        let multi_stage = gpu_plan.stages.len() > 1 || !gpu_plan.workspace_bufs.is_empty();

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

        let emit_stmt = |out: &mut String, stmt: &LoopStmt| -> Result<()> {
            let grid_stride =
                spec.use_grid_stride_for_top_level_for && matches!(stmt, LoopStmt::For { .. });
            emit_c_family_loop_stmt(
                out,
                stmt,
                &kernel.output.0,
                spec.dialect,
                spec.tid_var,
                1,
                !grid_stride,
                grid_stride,
                &kernel.buffer_dtypes,
                None,
            )
        };

        if multi_stage {
            if let Some((prefix, suffix)) = spec.schedule_comment_delims {
                let ws_desc: Vec<String> = gpu_plan
                    .workspace_bufs
                    .iter()
                    .map(|(n, l)| format!("{n}:{l}x{}", kernel.buffer_dtype(n).ir_name()))
                    .collect();
                writeln!(
                    out,
                    "{prefix}Dispatch schedule for {}: workspaces=[{}]{suffix}",
                    kernel.name,
                    ws_desc.join(", ")
                )?;
            }
            let total_stages = gpu_plan.stages.len();
            for (s_idx, stage) in gpu_plan.stages.iter().enumerate() {
                let mut stage_sig_params = Vec::with_capacity(stage.referenced_bufs.len() + 1);
                for (buf_idx, &buf_name) in stage.referenced_bufs.iter().enumerate() {
                    let is_const = param_names.contains(buf_name);
                    let ty = target_type_name(kernel.buffer_dtype(buf_name), spec.dialect);
                    stage_sig_params.push(fmt_param(is_const, ty, buf_name, buf_idx));
                }
                if let Some(extra) = spec.extra_sig_param {
                    stage_sig_params.push(extra.to_string());
                }
                let stage_sig_joined = stage_sig_params.join(", ");
                let fn_name =
                    stage_kernel_name(&kernel.name, spec.kernel_suffix, s_idx, total_stages);
                writeln!(
                    out,
                    "{} {fn_name}({stage_sig_joined}) {{",
                    spec.kernel_prefix
                )?;
                if let Some(decl) = spec.thread_decl {
                    writeln!(out, "{decl}")?;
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
            let out_ty = target_type_name(kernel.buffer_dtype(&kernel.output.0), spec.dialect);
            sig_params.push(fmt_param(false, out_ty, &kernel.output.0, buf_idx));
            if let Some(extra) = spec.extra_sig_param {
                sig_params.push(extra.to_string());
            }
            let sig_joined = sig_params.join(", ");
            writeln!(
                out,
                "{} {}_{}_kernel({sig_joined}) {{",
                spec.kernel_prefix, kernel.name, spec.kernel_suffix
            )?;
            if let Some(decl) = spec.thread_decl {
                writeln!(out, "{decl}")?;
            }
            for stmt in &kernel.body {
                emit_stmt(&mut out, stmt)?;
            }
            writeln!(out, "}}\n")?;
        }

        if let Some(launcher) = &spec.host_launcher {
            emit_host_launcher(&mut out, kernel, &gpu_plan, block_dim, spec, launcher)?;
        }
    }
    Ok(out)
}

fn emit_host_launcher(
    out: &mut String,
    kernel: &LoopKernel,
    gpu_plan: &GpuKernelPlan<'_>,
    block_dim: u32,
    spec: &GpuDialectSpec,
    launcher: &HostLauncherSpec,
) -> Result<()> {
    let multi_stage = gpu_plan.stages.len() > 1 || !gpu_plan.workspace_bufs.is_empty();
    let prof_labels = collect_kernel_profile_labels(&kernel.body);
    if !launcher.always_emit && prof_labels.is_empty() && !multi_stage {
        return Ok(());
    }

    let out_ty = target_type_name(kernel.buffer_dtype(&kernel.output.0), spec.dialect);
    let mut host_params: Vec<String> = kernel
        .params
        .iter()
        .map(|(n, _)| {
            let ty = target_type_name(kernel.buffer_dtype(n), spec.dialect);
            format!("const {ty}* {n}")
        })
        .collect();
    host_params.push(format!("{out_ty}* {}", kernel.output.0));

    writeln!(
        out,
        "extern \"C\" void {}_{}_launch({}) {{",
        kernel.name,
        spec.kernel_suffix,
        host_params.join(", ")
    )?;
    let has_workspaces = !gpu_plan.workspace_bufs.is_empty();
    let indent = if has_workspaces { "        " } else { "    " };
    if has_workspaces {
        for (ws_name, _) in &gpu_plan.workspace_bufs {
            let ws_ty = target_type_name(kernel.buffer_dtype(ws_name), spec.dialect);
            writeln!(out, "    {ws_ty}* {ws_name} = nullptr;")?;
        }
        writeln!(out, "    do {{")?;
        for (ws_name, ws_len) in &gpu_plan.workspace_bufs {
            let ws_ty = target_type_name(kernel.buffer_dtype(ws_name), spec.dialect);
            writeln!(
                out,
                "{indent}if ({}((void**)&{ws_name}, {}u * sizeof({ws_ty})) != {}) {{",
                launcher.malloc_fn,
                (*ws_len).max(1),
                launcher.success_code
            )?;
            writeln!(out, "{indent}    break;")?;
            writeln!(out, "{indent}}}")?;
        }
    }
    if !prof_labels.is_empty() {
        let range_label = format!("{}:{}", kernel.name, prof_labels.join("+"));
        writeln!(out, "#ifdef {}", launcher.prof_guard)?;
        writeln!(out, "{indent}{}(\"{range_label}\");", launcher.prof_push_fn)?;
        writeln!(out, "#endif")?;
    }
    writeln!(out, "{indent}const unsigned int threads = {block_dim}u;")?;
    let emit_launch = |out: &mut String, fn_name: &str, grid: &str, args: &str| -> Result<()> {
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
        Ok(())
    };
    if multi_stage {
        let total_stages = gpu_plan.stages.len();
        for (s_idx, stage) in gpu_plan.stages.iter().enumerate() {
            let fn_name = stage_kernel_name(&kernel.name, spec.kernel_suffix, s_idx, total_stages);
            let stage_elems = stage.extent.max(1);
            let grid = format!("({stage_elems}u + threads - 1u) / threads");
            let stage_args = stage.referenced_bufs.join(", ");
            emit_launch(out, &fn_name, &grid, &stage_args)?;
        }
    } else {
        let total = kernel.output.1.max(1);
        writeln!(
            out,
            "{indent}const unsigned int blocks = ({total}u + threads - 1u) / threads;"
        )?;
        let fn_name = format!("{}_{}_kernel", kernel.name, spec.kernel_suffix);
        let single_args: Vec<&str> = kernel
            .params
            .iter()
            .map(|(n, _)| n.as_str())
            .chain(std::iter::once(kernel.output.0.as_str()))
            .collect();
        emit_launch(out, &fn_name, "blocks", &single_args.join(", "))?;
    }
    if !prof_labels.is_empty() {
        writeln!(out, "#ifdef {}", launcher.prof_guard)?;
        writeln!(out, "{indent}{}();", launcher.prof_pop_fn)?;
        writeln!(out, "#endif")?;
    }
    if has_workspaces {
        writeln!(out, "    }} while (0);")?;
        for (ws_name, _) in &gpu_plan.workspace_bufs {
            writeln!(
                out,
                "    if ({ws_name}) {}({ws_name});",
                launcher.free_call_prefix
            )?;
        }
    }
    writeln!(out, "}}\n")?;
    Ok(())
}

/// Emits CUDA C++ (`.cu`) GPU kernels (`__global__ void`) from a lowered [`LoopModule`].
pub fn emit_cuda_from_loop_ir(loop_mod: &LoopModule, cfg: &TargetConfig) -> Result<String> {
    emit_gpu_c_from_loop_ir(loop_mod, cfg.wgsl_workgroup_size.max(64), &CUDA_SPEC)
}

/// Emits AMD ROCm HIP C++ (`.hip.cpp`) GPU kernels for `module`.
pub fn emit_hip_module_with_config(module: &Module, base_config: &TargetConfig) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    let cfg = base_config.with_module_attributes(module);
    emit_hip_from_loop_ir(&loop_mod, &cfg)
}

/// Emits AMD ROCm HIP C++ (`.hip.cpp`) GPU kernels from a lowered [`LoopModule`].
pub fn emit_hip_from_loop_ir(loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
    emit_gpu_c_from_loop_ir(loop_mod, config.wgsl_workgroup_size.max(64), &HIP_SPEC)
}

/// Emits Apple Metal Shading Language (`.metal`) GPU compute kernels for `module`.
pub fn emit_msl_module_with_config(module: &Module, base_config: &TargetConfig) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    emit_msl_from_loop_ir(&loop_mod)
}

/// Emits Apple Metal Shading Language (`.metal`) GPU compute kernels from a lowered [`LoopModule`].
pub fn emit_msl_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_gpu_c_from_loop_ir(loop_mod, 64, &MSL_SPEC)
}

/// Emits Khronos OpenCL C (`.cl`) compute kernels for `module`.
pub fn emit_opencl_module_with_config(
    module: &Module,
    base_config: &TargetConfig,
) -> Result<String> {
    let loop_mod = try_lower_to_loop_ir(module, base_config)?;
    emit_opencl_from_loop_ir(&loop_mod)
}

/// Emits Khronos OpenCL C (`.cl`) compute kernels from a lowered [`LoopModule`].
pub fn emit_opencl_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_gpu_c_from_loop_ir(loop_mod, 64, &OPENCL_SPEC)
}
