//! WebGPU WGSL Compute Shader Code Generator (`CodegenTarget::Wgsl`).

use crate::codegen::targets::loop_emit::{
    LoopDialect, WgslBufferRemap, WgslConstRef, emit_wgsl_loop_stmt_with_threshold,
    estimate_loop_module_output_capacity, target_type_name,
};
use crate::codegen::{
    ConcatenateInput, DEFAULT_DENSE_CONST_FAST_THRESHOLD, FusedAttentionParams,
    FusedGatedMlpParams, LoopDType, LoopModule, MAX_INLINE_CONST_ELEMS, QMatmulParams, SlicePlan,
    TargetConfig, build_memory_plan, concatenate_plan, estimate_module_output_capacity,
    format_wgsl_f32, fused_attention_params, fused_gated_mlp_params, gather_index_plan,
    matmul_dims_ex, norm_params, parse_fused_loop_chain_steps, qmatmul_params,
    resolve_fused_loop_args, rowwise_shape, sanitize_ident, slice_plan, tensor_len,
    tensor_shape_dims, value_ident, write_wgsl_f32, write_wgsl_f32_hex_array,
};
use crate::ir::{
    Attribute, ConstFillValues, DType, IndexExpr, LoopCond, LoopExpr, LoopKernel, LoopStmt, Module,
    OpId, Operation, ValueId,
};
use crate::stablehlo::StableHloOp;
use anyhow::{Result, bail};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

/// Scalar element type stored in a WGSL `var<storage>` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgslStorageType {
    /// 32-bit IEEE 754 floating-point (`array<f32>`).
    F32,
    /// 32-bit signed integer (`array<i32>`).
    I32,
    /// 32-bit unsigned integer (`array<u32>`).
    U32,
}

impl WgslStorageType {
    /// Maps a [`LoopDType`] to the corresponding 4-byte WGSL storage element type.
    pub fn from_loop_dtype(dt: LoopDType) -> Self {
        match dt {
            LoopDType::F32 | LoopDType::F64 | LoopDType::F16 | LoopDType::BF16 => Self::F32,
            LoopDType::I8 | LoopDType::I16 | LoopDType::I32 | LoopDType::I64 => Self::I32,
            LoopDType::U8 | LoopDType::U16 | LoopDType::U32 | LoopDType::U64 | LoopDType::Bool => {
                Self::U32
            }
        }
    }

    /// Size of one storage element in bytes.
    pub fn byte_size(self) -> usize {
        4
    }
}

/// Logical role of a WGSL storage buffer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgslBindingKind {
    /// Read-only function input tensor at `param_index`.
    Input {
        /// Zero-based function parameter index.
        param_index: usize,
    },
    /// Read-only packed constant buffer uploaded once at module compile time.
    Constants,
    /// Shared read-write `cf_arena` activation workspace (`array<f32>`).
    Arena,
    /// Dedicated read-write non-arena workspace buffer.
    Workspace,
    /// Read-write function output tensor buffer at `output_index`.
    Output {
        /// Zero-based function output index.
        output_index: usize,
    },
}

/// Structured descriptor for one output tensor in a [`WgslKernelDispatchPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslOutputDesc {
    /// Buffer identifier emitted in the WGSL shader.
    pub name: String,
    /// Output tensor logical element count.
    pub elem_count: usize,
    /// Output tensor WGSL storage element type.
    pub storage_type: WgslStorageType,
    /// Allocation size in bytes (at least 4 bytes for WebGPU validity).
    pub byte_size: u64,
}

/// Structured descriptor for a single `@group(g) @binding(b)` WGSL storage buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslBindingDesc {
    /// Bind group index (`@group(...)`).
    pub group: u32,
    /// Binding index within `group` (`@binding(...)`).
    pub binding: u32,
    /// Buffer identifier emitted in the WGSL shader.
    pub name: String,
    /// Role of the buffer in kernel execution.
    pub kind: WgslBindingKind,
    /// WGSL element type stored in this buffer.
    pub storage_type: WgslStorageType,
    /// Logical element count of the buffer.
    pub elem_count: usize,
    /// Allocation size in bytes (at least 4 bytes for WebGPU validity).
    pub byte_size: u64,
    /// Whether the binding is declared `var<storage, read>`.
    pub read_only: bool,
    /// Whether the runtime must zero-initialize this buffer before dispatch.
    pub needs_zero_init: bool,
}

/// Structured dispatch descriptor for one ordered `@compute` stage entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslStageDispatch {
    /// WGSL `@compute` entry point function name.
    pub entry_point: String,
    /// Logical 1-D thread extent required for this stage.
    pub extent: usize,
    /// Number of X-dimension workgroups (`ceil(extent / workgroup_size)`).
    pub workgroups_x: u32,
}

/// Complete WGSL dispatch metadata for a single lowered kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslKernelDispatchPlan {
    /// Sanitized kernel / function name.
    pub kernel_name: String,
    /// Bind group index used by this kernel's storage bindings.
    pub group: u32,
    /// Configured `@workgroup_size(X)` thread count.
    pub workgroup_size: u32,
    /// Ordered storage buffer bindings for this kernel.
    pub bindings: Vec<WgslBindingDesc>,
    /// Shared `cf_arena` workspace length in `f32` elements (`0` if unused).
    pub arena_elems: usize,
    /// Dedicated non-arena workspaces as `(name, elem_count, storage_type)`.
    pub non_arena_workspaces: Vec<(String, usize, WgslStorageType)>,
    /// Packed little-endian bytes for the read-only `Constants` binding (empty if unused).
    pub const_buffer_data: Vec<u8>,
    /// Ordered output tensor descriptors for this kernel.
    pub outputs: Vec<WgslOutputDesc>,
    /// Ordered compute stages to dispatch sequentially.
    pub stages: Vec<WgslStageDispatch>,
}

/// Emitted WGSL shader source paired with structured per-kernel dispatch metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslCompiledModule {
    /// Complete WGSL shader source text.
    pub shader_source: String,
    /// Dispatch plans for each kernel emitted in `shader_source`.
    pub kernels: Vec<WgslKernelDispatchPlan>,
}

fn storage_buffer_byte_size(elem_count: usize, storage_type: WgslStorageType) -> Result<u64> {
    let elems = elem_count.max(1) as u64;
    elems
        .checked_mul(storage_type.byte_size() as u64)
        .ok_or_else(|| anyhow::anyhow!("WGSL storage buffer byte size overflow"))
}

fn compute_workgroups_x(extent: usize, wg_size: u32) -> Result<u32> {
    let wg = usize::try_from(wg_size.max(1))
        .map_err(|_| anyhow::anyhow!("Workgroup size {wg_size} overflows usize"))?;
    let groups = extent.max(1).div_ceil(wg);
    u32::try_from(groups).map_err(|_| {
        anyhow::anyhow!(
            "WGSL dispatch workgroup count {groups} (extent={extent}, wg_size={wg_size}) \
             overflows u32"
        )
    })
}

/// WebGPU WGSL Compute Shader Generator (`CodegenTarget::Wgsl`).
pub fn emit_wgsl_module(module: &Module) -> Result<String> {
    emit_wgsl_module_with_config(module, &TargetConfig::default())
}

/// WebGPU WGSL Compute Shader Generator parameterized by [`TargetConfig`].
pub fn emit_wgsl_module_with_config(module: &Module, config: &TargetConfig) -> Result<String> {
    emit_wgsl_module_with_metadata(module, config).map(|compiled| compiled.shader_source)
}

/// Emits WebGPU WGSL compute shader code together with structured [`WgslCompiledModule`]
/// dispatch metadata.
pub fn emit_wgsl_module_with_metadata(
    module: &Module,
    config: &TargetConfig,
) -> Result<WgslCompiledModule> {
    crate::codegen::ensure_static_tensor_shapes(module, "WGSL")?;
    let effective_cfg = config.with_module_attributes(module);
    let config = &effective_cfg;
    let funcs = module.functions();
    let has_calls = module.ops.values().any(|op| op.is_op("func", "call"));
    if crate::codegen::module_has_native_non_f32_signature(module)
        || (funcs.len() == 1 && !has_calls)
    {
        if let Ok(loop_mod) = crate::codegen::try_lower_to_loop_ir(module, config) {
            return emit_wgsl_with_metadata_from_loop_ir_inner(
                &loop_mod,
                config.wgsl_workgroup_size,
                config.dense_const_fast_threshold,
            );
        }
        if crate::codegen::module_has_native_non_f32_signature(module) {
            let loop_mod = crate::codegen::try_lower_to_loop_ir(module, config)?;
            return emit_wgsl_with_metadata_from_loop_ir_inner(
                &loop_mod,
                config.wgsl_workgroup_size,
                config.dense_const_fast_threshold,
            );
        }
    }
    let plan = build_memory_plan(module);
    let mut out = String::with_capacity(estimate_module_output_capacity(module));
    writeln!(
        out,
        "// Auto-generated by CastForge Codegen (Target: WebGPU WGSL)"
    )?;
    writeln!(
        out,
        "// Constant Weights: {} B | Activation Workspace: {} B \
         (Naive: {} B, Saved: {} B across {} arena slots)",
        plan.total_constant_bytes,
        plan.total_activation_bytes,
        plan.naive_activation_bytes,
        plan.saved_activation_bytes(),
        plan.reusable_slot_count
    )?;

    let mut kernels = Vec::new();
    let funcs = module.functions();
    if !funcs.is_empty() {
        let is_private = |fid: OpId| {
            module.ops[fid]
                .attributes
                .get("sym_visibility")
                .and_then(|a| a.as_str())
                == Some("private")
        };
        let entry_id = funcs
            .iter()
            .copied()
            .rfind(|&fid| !is_private(fid))
            .unwrap_or(funcs[0]);
        let mut helper_fns: HashMap<String, String> = HashMap::new();
        for &fid in &funcs {
            if fid != entry_id
                && let Some(sym) = module.ops[fid]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
            {
                helper_fns.insert(sym.to_string(), sanitize_ident(sym));
            }
        }
        for &fid in &funcs {
            if fid != entry_id {
                emit_wgsl_helper_func(module, fid, config, &helper_fns, &mut out)?;
            }
        }
        let kernel_plan = emit_wgsl_func(module, entry_id, config, &helper_fns, &mut out)?;
        kernels.push(kernel_plan);
    }

    Ok(WgslCompiledModule {
        shader_source: out,
        kernels,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_wgsl_const_decl(
    module: &Module,
    op: &Operation,
    res_val: ValueId,
    res_name: &str,
    res_len: usize,
    module_scope: bool,
    dense_const_fast_threshold: usize,
    out: &mut String,
) -> Result<()> {
    let Some(t_ty) = module.values[res_val].ty.as_tensor() else {
        return Ok(());
    };
    if res_len > MAX_INLINE_CONST_ELEMS {
        bail!(
            "Constant `{res_name}` ({res_len} elements) exceeds inline WGSL codegen \
             limit ({MAX_INLINE_CONST_ELEMS})"
        );
    }
    let indent = if module_scope { "" } else { "    " };
    let kw = if module_scope { "const" } else { "let" };
    let val_attr = op.attributes.get("value");
    if let DType::QuantUniform { .. } = &t_ty.dtype {
        let q_vals = super::resolve_const_i8_values(&module.tensor_store, val_attr, res_len)?;
        write!(
            out,
            "{indent}{kw} {res_name}: array<i32, {res_len}> = array<i32, {res_len}>("
        )?;
        for (i, &v) in q_vals.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write!(out, "{v}i")?;
        }
        writeln!(out, ");")?;
    } else {
        let vals = super::resolve_const_f32_values(&module.tensor_store, val_attr, res_len)?;
        write!(
            out,
            "{indent}{kw} {res_name}: array<f32, {res_len}> = array<f32, {res_len}>("
        )?;
        if vals.len() >= dense_const_fast_threshold {
            write_wgsl_f32_hex_array(out, &vals);
        } else {
            for (i, &v) in vals.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_wgsl_f32(out, v)?;
            }
        }
        writeln!(out, ");")?;
    }
    Ok(())
}

fn wgsl_idx(module: &Module, vid: ValueId, res_len: usize, name: &str, idx_var: &str) -> String {
    let len = tensor_len(module, vid).max(1);
    if len == 1 {
        format!("{name}[0u]")
    } else if len < res_len {
        format!("{name}[{idx_var} % {len}u]")
    } else {
        format!("{name}[{idx_var}]")
    }
}

fn emit_wgsl_helper_func(
    module: &Module,
    fn_op_id: OpId,
    config: &TargetConfig,
    helper_fns: &HashMap<String, String>,
    out: &mut String,
) -> Result<()> {
    let fn_op = &module.ops[fn_op_id];
    let fn_name = sanitize_ident(
        fn_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("helper"),
    );
    let region_id = fn_op.regions[0];
    let block_id = module.regions[region_id].blocks[0];
    let block = &module.blocks[block_id];
    let mut names: HashMap<ValueId, String> = HashMap::new();
    let mut counter = 0usize;
    let mut params = Vec::new();
    for &arg_id in &block.arguments {
        let name = value_ident(module, arg_id, &mut names, &mut counter);
        let len = tensor_len(module, arg_id);
        params.push(format!("{name}: array<f32, {len}>"));
    }
    let ret_len = block
        .ops
        .iter()
        .filter_map(|&oid| {
            let op = &module.ops[oid];
            if op.is_op("func", "return") {
                op.operands.first().map(|&v| tensor_len(module, v))
            } else {
                None
            }
        })
        .next()
        .unwrap_or(1);

    writeln!(
        out,
        "fn {fn_name}({}) -> array<f32, {ret_len}> {{",
        params.join(", ")
    )?;
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("stablehlo", "constant") {
            if let Some(&res_val) = op.results.first() {
                let res_name = value_ident(module, res_val, &mut names, &mut counter);
                let res_len = tensor_len(module, res_val);
                emit_wgsl_const_decl(
                    module,
                    op,
                    res_val,
                    &res_name,
                    res_len,
                    false,
                    config.dense_const_fast_threshold,
                    out,
                )?;
            }
            continue;
        }
        if op.is_op("func", "return") {
            if let Some(&ret_val) = op.operands.first() {
                let r_name = value_ident(module, ret_val, &mut names, &mut counter);
                writeln!(out, "    return {r_name};")?;
            }
            continue;
        }
        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let res_name = value_ident(module, res_val, &mut names, &mut counter);
        let res_len = tensor_len(module, res_val);
        emit_wgsl_op_stmt(
            module,
            &block.arguments,
            op,
            res_val,
            &res_name,
            res_len,
            helper_fns,
            false,
            &mut names,
            &mut counter,
            out,
        )?;
    }
    writeln!(out, "}}\n")?;
    Ok(())
}

fn emit_wgsl_func(
    module: &Module,
    fn_op_id: OpId,
    config: &TargetConfig,
    helper_fns: &HashMap<String, String>,
    out: &mut String,
) -> Result<WgslKernelDispatchPlan> {
    let fn_op = &module.ops[fn_op_id];
    let kernel_name = sanitize_ident(
        fn_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("forward"),
    );
    let region_id = fn_op.regions[0];
    let block_id = module.regions[region_id].blocks[0];
    let block = &module.blocks[block_id];

    let mut names: HashMap<ValueId, String> = HashMap::new();
    let mut counter = 0usize;
    let mut bindings = Vec::with_capacity(block.arguments.len() + 1);

    for (b_idx, &arg_id) in block.arguments.iter().enumerate() {
        let name = format!("input_{b_idx}");
        let elem_count = tensor_len(module, arg_id);
        let binding = u32::try_from(b_idx)
            .map_err(|_| anyhow::anyhow!("WGSL binding index {b_idx} overflows u32"))?;
        bindings.push(WgslBindingDesc {
            group: 0,
            binding,
            name: name.clone(),
            kind: WgslBindingKind::Input { param_index: b_idx },
            storage_type: WgslStorageType::F32,
            elem_count,
            byte_size: storage_buffer_byte_size(elem_count, WgslStorageType::F32)?,
            read_only: true,
            needs_zero_init: false,
        });
        names.insert(arg_id, name.clone());
        writeln!(
            out,
            "@group(0) @binding({b_idx}) var<storage, read> {name}: array<f32>;"
        )?;
    }
    let ret_vals: Vec<ValueId> = block
        .ops
        .iter()
        .copied()
        .find(|&op_id| module.ops[op_id].is_op("func", "return"))
        .map(|op_id| module.ops[op_id].operands.to_vec())
        .unwrap_or_default();
    let out_specs: Vec<usize> = if ret_vals.is_empty() {
        vec![1]
    } else {
        ret_vals
            .iter()
            .map(|&vid| tensor_len(module, vid))
            .collect()
    };
    let mut outputs = Vec::with_capacity(out_specs.len());
    for (out_idx, &out_elems) in out_specs.iter().enumerate() {
        let out_binding = block.arguments.len() + out_idx;
        let out_binding_u32 = u32::try_from(out_binding).map_err(|_| {
            anyhow::anyhow!("WGSL output binding index {out_binding} overflows u32")
        })?;
        let out_name = format!("output_{out_idx}");
        let byte_size = storage_buffer_byte_size(out_elems, WgslStorageType::F32)?;
        bindings.push(WgslBindingDesc {
            group: 0,
            binding: out_binding_u32,
            name: out_name.clone(),
            kind: WgslBindingKind::Output {
                output_index: out_idx,
            },
            storage_type: WgslStorageType::F32,
            elem_count: out_elems,
            byte_size,
            read_only: false,
            needs_zero_init: true,
        });
        outputs.push(WgslOutputDesc {
            name: out_name.clone(),
            elem_count: out_elems,
            storage_type: WgslStorageType::F32,
            byte_size,
        });
        writeln!(
            out,
            "@group(0) @binding({out_binding}) var<storage, read_write> {out_name}: array<f32>;"
        )?;
    }
    writeln!(out)?;

    // Emit module-scope constant arrays
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if !op.is_op("stablehlo", "constant") {
            continue;
        }
        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let res_name = value_ident(module, res_val, &mut names, &mut counter);
        let res_len = tensor_len(module, res_val);
        emit_wgsl_const_decl(
            module,
            op,
            res_val,
            &res_name,
            res_len,
            true,
            config.dense_const_fast_threshold,
            out,
        )?;
    }

    let wg_size = config.wgsl_workgroup_size.max(1);
    if config.is_tiled() {
        let tile_elems = (config.tile_m * config.tile_k).max(1);
        writeln!(out, "var<workgroup> wg_tile_a: array<f32, {tile_elems}>;")?;
        writeln!(out, "var<workgroup> wg_tile_b: array<f32, {tile_elems}>;")?;
    }
    writeln!(out, "\n@compute @workgroup_size({wg_size})")?;
    writeln!(
        out,
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{"
    )?;
    writeln!(out, "    let idx = gid.x;")?;
    if outputs.len() == 1 {
        writeln!(out, "    if (idx >= arrayLength(&output_0)) {{ return; }}")?;
    } else {
        let max_len = outputs
            .iter()
            .map(|o| o.elem_count)
            .max()
            .unwrap_or(1)
            .max(1);
        writeln!(out, "    if (idx >= {max_len}u) {{ return; }}")?;
    }

    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("stablehlo", "constant") {
            continue;
        }
        if op.is_op("func", "return") {
            for (out_idx, &ret_val) in op.operands.iter().enumerate() {
                let r_name = value_ident(module, ret_val, &mut names, &mut counter);
                if outputs.len() == 1 {
                    writeln!(out, "    output_0[idx] = {r_name}[idx];")?;
                } else {
                    writeln!(
                        out,
                        "    if (idx < arrayLength(&output_{out_idx})) {{ \
                         output_{out_idx}[idx] = {r_name}[idx]; }}"
                    )?;
                }
            }
            continue;
        }

        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let res_name = value_ident(module, res_val, &mut names, &mut counter);
        let res_len = tensor_len(module, res_val);
        emit_wgsl_op_stmt(
            module,
            &block.arguments,
            op,
            res_val,
            &res_name,
            res_len,
            helper_fns,
            true,
            &mut names,
            &mut counter,
            out,
        )?;
    }

    writeln!(out, "}}")?;
    let extent = outputs
        .iter()
        .map(|o| o.elem_count)
        .max()
        .unwrap_or(1)
        .max(1);
    Ok(WgslKernelDispatchPlan {
        kernel_name,
        group: 0,
        workgroup_size: wg_size,
        bindings,
        arena_elems: 0,
        non_arena_workspaces: Vec::new(),
        const_buffer_data: Vec::new(),
        outputs,
        stages: vec![WgslStageDispatch {
            entry_point: "main".to_string(),
            extent,
            workgroups_x: compute_workgroups_x(extent, wg_size)?,
        }],
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_wgsl_op_stmt(
    module: &Module,
    block_args: &[ValueId],
    op: &Operation,
    res_val: ValueId,
    res_name: &str,
    res_len: usize,
    helper_fns: &HashMap<String, String>,
    storage_block_args: bool,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    if op.is_op("stablehlo", "uniform_dequantize") {
        let src_val = op.operands[0];
        let src_name = value_ident(module, src_val, names, counter);
        let (scale, zp) = match module.values[src_val].ty.as_tensor().map(|t| &t.dtype) {
            Some(DType::QuantUniform {
                scale, zero_point, ..
            }) => (scale.parse::<f32>().unwrap_or(1.0), *zero_point),
            _ => (1.0, 0),
        };
        let sc_s = format_wgsl_f32(scale);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(
            out,
            "        {res_name}[i] = f32({src_name}[i] - {zp}i) * {sc_s};"
        )?;
        writeln!(out, "    }}")?;
        return Ok(());
    }

    if op.is_op("func", "call") {
        let raw_callee = match op.attributes.get("callee") {
            Some(Attribute::SymbolRef(s)) | Some(Attribute::String(s)) => {
                s.trim_start_matches('@').to_string()
            }
            _ => "outlined_fn".to_string(),
        };
        let comment_callee = crate::codegen::sanitize_comment(&raw_callee);
        writeln!(
            out,
            "    // func.call @{comment_callee} ({} args)",
            op.operands.len()
        )?;
        if let Some(helper_ident) = helper_fns.get(&raw_callee) {
            let mut call_args = Vec::with_capacity(op.operands.len());
            for (arg_i, &arg_id) in op.operands.iter().enumerate() {
                let a_name = value_ident(module, arg_id, names, counter);
                if storage_block_args && block_args.contains(&arg_id) {
                    let tmp = format!("{res_name}_arg{arg_i}");
                    let a_len = tensor_len(module, arg_id);
                    writeln!(out, "    var {tmp}: array<f32, {a_len}>;")?;
                    writeln!(
                        out,
                        "    for (var j = 0u; j < {a_len}u; j = j + 1u) {{ \
                             {tmp}[j] = {a_name}[j]; }}"
                    )?;
                    call_args.push(tmp);
                } else {
                    call_args.push(a_name);
                }
            }
            writeln!(
                out,
                "    var {res_name}: array<f32, {res_len}> = {helper_ident}({});",
                call_args.join(", ")
            )?;
        } else {
            writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
            if let Some(&arg0) = op.operands.first() {
                let a = value_ident(module, arg0, names, counter);
                let a_len = tensor_len(module, arg0).max(1);
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {a}[i % {a_len}u];")?;
                writeln!(out, "    }}")?;
            }
        }
        return Ok(());
    }

    if let Some(hlo) = StableHloOp::from_op(op) {
        match hlo {
            StableHloOp::Add { lhs, rhs, .. }
            | StableHloOp::Subtract { lhs, rhs, .. }
            | StableHloOp::Multiply { lhs, rhs, .. }
            | StableHloOp::Divide { lhs, rhs, .. }
            | StableHloOp::Maximum { lhs, rhs, .. }
            | StableHloOp::Minimum { lhs, rhs, .. }
            | StableHloOp::Power { lhs, rhs, .. }
            | StableHloOp::And { lhs, rhs, .. }
            | StableHloOp::Or { lhs, rhs, .. }
            | StableHloOp::Xor { lhs, rhs, .. } => {
                let a_name = value_ident(module, lhs, names, counter);
                let b_name = value_ident(module, rhs, names, counter);
                let a = wgsl_idx(module, lhs, res_len, &a_name, "i");
                let b = wgsl_idx(module, rhs, res_len, &b_name, "i");
                let is_bool = matches!(
                    module.values[res_val].ty.as_tensor().map(|t| &t.dtype),
                    Some(DType::I1)
                );
                let expr = match op.name.name.as_str() {
                    "add" => format!("{a} + {b}"),
                    "subtract" => format!("{a} - {b}"),
                    "multiply" => format!("{a} * {b}"),
                    "divide" => format!("{a} / {b}"),
                    "maximum" => format!("max({a}, {b})"),
                    "power" => format!("pow({a}, {b})"),
                    "and" if is_bool => format!("select(0.0, 1.0, ({a} != 0.0) && ({b} != 0.0))"),
                    "and" => format!("f32(i32({a}) & i32({b}))"),
                    "or" if is_bool => format!("select(0.0, 1.0, ({a} != 0.0) || ({b} != 0.0))"),
                    "or" => format!("f32(i32({a}) | i32({b}))"),
                    "xor" if is_bool => {
                        format!("select(0.0, 1.0, ({a} != 0.0) != ({b} != 0.0))")
                    }
                    "xor" => format!("f32(i32({a}) ^ i32({b}))"),
                    _ => format!("min({a}, {b})"),
                };
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {expr};")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Exp { operand, .. }
            | StableHloOp::Log { operand, .. }
            | StableHloOp::Tanh { operand, .. }
            | StableHloOp::Sqrt { operand, .. }
            | StableHloOp::Rsqrt { operand, .. }
            | StableHloOp::Sine { operand, .. }
            | StableHloOp::Cosine { operand, .. }
            | StableHloOp::Abs { operand, .. }
            | StableHloOp::Negate { operand, .. }
            | StableHloOp::Logistic { operand, .. }
            | StableHloOp::RoundNearestEven { operand, .. }
            | StableHloOp::Floor { operand, .. }
            | StableHloOp::Ceil { operand, .. }
            | StableHloOp::Not { operand, .. }
            | StableHloOp::Reshape { operand, .. } => {
                let x = value_ident(module, operand, names, counter);
                let is_bool = matches!(
                    module.values[res_val].ty.as_tensor().map(|t| &t.dtype),
                    Some(DType::I1)
                );
                let expr = match op.name.name.as_str() {
                    "exponential" => format!("exp({x}[i])"),
                    "log" => format!("log({x}[i])"),
                    "tanh" => format!("tanh({x}[i])"),
                    "sqrt" => format!("sqrt({x}[i])"),
                    "rsqrt" => format!("inverseSqrt({x}[i])"),
                    "sine" => format!("sin({x}[i])"),
                    "cosine" => format!("cos({x}[i])"),
                    "abs" => format!("abs({x}[i])"),
                    "negate" => format!("-{x}[i]"),
                    "logistic" => format!("1.0 / (1.0 + exp(-{x}[i]))"),
                    "round_nearest_even" => format!("round({x}[i])"),
                    "floor" => format!("floor({x}[i])"),
                    "ceil" => format!("ceil({x}[i])"),
                    "not" if is_bool => format!("select(0.0, 1.0, {x}[i] == 0.0)"),
                    "not" => format!("f32(~i32({x}[i]))"),
                    _ => format!("{x}[i]"),
                };
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {expr};")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Convert { operand, result } => {
                let x = value_ident(module, operand, names, counter);
                let dst_dtype = module.values[result].ty.as_tensor().map(|t| &t.dtype);
                let expr = match dst_dtype {
                    Some(DType::I1) => format!("select(0.0, 1.0, {x}[i] != 0.0)"),
                    Some(DType::I4) => format!("clamp(trunc({x}[i]), -8.0, 7.0)"),
                    Some(DType::U4) => format!("clamp(trunc({x}[i]), 0.0, 15.0)"),
                    Some(DType::I8) => format!("clamp(trunc({x}[i]), -128.0, 127.0)"),
                    Some(DType::U8) => format!("clamp(trunc({x}[i]), 0.0, 255.0)"),
                    Some(DType::I16) => format!("clamp(trunc({x}[i]), -32768.0, 32767.0)"),
                    Some(DType::U16) => format!("clamp(trunc({x}[i]), 0.0, 65535.0)"),
                    Some(DType::I32) => {
                        format!("clamp(trunc({x}[i]), -2147483648.0, 2147483520.0)")
                    }
                    Some(DType::U32) => format!("clamp(trunc({x}[i]), 0.0, 4294967040.0)"),
                    _ => format!("{x}[i]"),
                };
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {expr};")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Clamp {
                min, operand, max, ..
            } => {
                let lo = value_ident(module, min, names, counter);
                let x = value_ident(module, operand, names, counter);
                let hi = value_ident(module, max, names, counter);
                let lo_len = tensor_len(module, min).max(1);
                let hi_len = tensor_len(module, max).max(1);
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(
                    out,
                    "        {res_name}[i] = clamp({x}[i], {lo}[i % {lo_len}u], \
                         {hi}[i % {hi_len}u]);"
                )?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Transpose {
                operand,
                permutation,
                ..
            } => {
                let x = value_ident(module, operand, names, counter);
                let in_dims = module.values[operand]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_default();
                if in_dims.len() == 2 && permutation.as_slice() == [1, 0] {
                    let (rows, cols) = (in_dims[0], in_dims[1]);
                    writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                    writeln!(out, "    for (var r = 0u; r < {rows}u; r = r + 1u) {{")?;
                    writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
                    writeln!(
                        out,
                        "            {res_name}[c * {rows}u + r] = {x}[r * {cols}u + c];"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else {
                    let x_len = tensor_len(module, operand).max(1);
                    writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                    writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                    writeln!(out, "        {res_name}[i] = {x}[i % {x_len}u];")?;
                    writeln!(out, "    }}")?;
                }
            }
            StableHloOp::Slice {
                operand,
                start_indices,
                strides,
                ..
            } => {
                let x = value_ident(module, operand, names, counter);
                match slice_plan(module, operand, res_val, res_len, &start_indices, &strides) {
                    SlicePlan::TwoD {
                        s0,
                        s1,
                        st0,
                        st1,
                        in_c,
                        out_r,
                        out_c,
                    } => {
                        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                        writeln!(out, "    for (var r = 0u; r < {out_r}u; r = r + 1u) {{")?;
                        writeln!(out, "        for (var c = 0u; c < {out_c}u; c = c + 1u) {{")?;
                        writeln!(
                            out,
                            "            {res_name}[r * {out_c}u + c] = \
                             {x}[({s0}u + r * {st0}u) * {in_c}u + ({s1}u + c * {st1}u)];"
                        )?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    }
                    SlicePlan::OneD { x_len, s0, st0 } => {
                        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                        writeln!(
                            out,
                            "        {res_name}[i] = {x}[({s0}u + i * {st0}u) % {x_len}u];"
                        )?;
                        writeln!(out, "    }}")?;
                    }
                }
            }
            StableHloOp::BroadcastInDim { operand, .. }
            | StableHloOp::DynamicSlice { operand, .. }
            | StableHloOp::Pad { operand, .. } => {
                let x = value_ident(module, operand, names, counter);
                let x_len = tensor_len(module, operand).max(1);
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {x}[i % {x_len}u];")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Concatenate {
                inputs, dimension, ..
            } => {
                let cat_plan = concatenate_plan(module, &inputs, res_val, res_len, dimension);
                let outer = cat_plan.outer;
                let out_cat_stride = cat_plan.out_cat_stride;
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                for ConcatenateInput {
                    value: inp,
                    chunk,
                    cat_offset,
                } in cat_plan.inputs
                {
                    let a = value_ident(module, inp, names, counter);
                    writeln!(out, "    for (var o = 0u; o < {outer}u; o = o + 1u) {{")?;
                    writeln!(out, "        for (var c = 0u; c < {chunk}u; c = c + 1u) {{")?;
                    writeln!(
                        out,
                        "            {res_name}[o * {out_cat_stride}u + {cat_offset}u + c] = \
                             {a}[o * {chunk}u + c];"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                }
            }
            StableHloOp::Reduce {
                inputs,
                init_values,
                dimensions,
                reducer_op,
                ..
            } if !inputs.is_empty() => {
                let operand = inputs[0];
                let x = value_ident(module, operand, names, counter);
                let in_dims = module.values[operand]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_default();
                let init_expr = init_values
                    .first()
                    .map(|&v| {
                        let n = value_ident(module, v, names, counter);
                        format!("{n}[0u]")
                    })
                    .unwrap_or_else(|| "0.0".to_string());
                let x_len = tensor_len(module, operand);
                let red_ext = (x_len / res_len.max(1)).max(1);
                let elem = if in_dims.len() == 2 && dimensions.as_slice() == [0] {
                    format!("{x}[c * {res_len}u + r]")
                } else {
                    format!("{x}[r * {red_ext}u + c]")
                };
                let red_op = reducer_op.as_deref().unwrap_or("add");
                let step_expr = if red_op.contains("max") {
                    format!("max(acc, {elem})")
                } else if red_op.contains("min") {
                    format!("min(acc, {elem})")
                } else if red_op.contains("mul") {
                    format!("acc * {elem}")
                } else {
                    format!("acc + {elem}")
                };
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var r = 0u; r < {res_len}u; r = r + 1u) {{")?;
                writeln!(out, "        var acc: f32 = {init_expr};")?;
                writeln!(
                    out,
                    "        for (var c = 0u; c < {red_ext}u; c = c + 1u) {{"
                )?;
                writeln!(out, "            acc = {step_expr};")?;
                writeln!(out, "        }}")?;
                writeln!(out, "        {res_name}[r] = acc;")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Compare {
                lhs,
                rhs,
                direction,
                ..
            } => {
                let a_n = value_ident(module, lhs, names, counter);
                let b_n = value_ident(module, rhs, names, counter);
                let a = wgsl_idx(module, lhs, res_len, &a_n, "i");
                let b = wgsl_idx(module, rhs, res_len, &b_n, "i");
                let cmp_op = match direction.as_str() {
                    "EQ" => "==",
                    "NE" => "!=",
                    "LT" => "<",
                    "LE" => "<=",
                    "GT" => ">",
                    "GE" => ">=",
                    _ => "==",
                };
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(
                    out,
                    "        {res_name}[i] = select(0.0, 1.0, ({a}) {cmp_op} ({b}));"
                )?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Select {
                pred,
                on_true,
                on_false,
                ..
            } => {
                let p_n = value_ident(module, pred, names, counter);
                let t_n = value_ident(module, on_true, names, counter);
                let f_n = value_ident(module, on_false, names, counter);
                let p = wgsl_idx(module, pred, res_len, &p_n, "i");
                let t = wgsl_idx(module, on_true, res_len, &t_n, "i");
                let f = wgsl_idx(module, on_false, res_len, &f_n, "i");
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(
                    out,
                    "        {res_name}[i] = select({f}, {t}, ({p}) != 0.0);"
                )?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Iota { iota_dimension, .. } => {
                let dims = module.values[res_val]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![res_len]);
                let d = (iota_dimension.max(0) as usize).min(dims.len().saturating_sub(1));
                let dim_size = (*dims.get(d).unwrap_or(&res_len)).max(1);
                let inner: usize = dims.iter().skip(d + 1).product::<usize>().max(1);
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(
                    out,
                    "        {res_name}[i] = f32((i / {inner}u) % {dim_size}u);"
                )?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::DynamicUpdateSlice {
                operand,
                update,
                start_indices,
                ..
            } => {
                let x = value_ident(module, operand, names, counter);
                let u = value_ident(module, update, names, counter);
                let u_len = tensor_len(module, update).min(res_len);
                let max_start = res_len.saturating_sub(u_len);
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {x}[i];")?;
                writeln!(out, "    }}")?;
                if let Some(&s_id) = start_indices.first() {
                    let s0 = value_ident(module, s_id, names, counter);
                    writeln!(
                        out,
                        "    let upd_off_{res_name} = \
                             u32(clamp(i32(round({s0}[0u])), 0i, {max_start}i));"
                    )?;
                    writeln!(out, "    for (var i = 0u; i < {u_len}u; i = i + 1u) {{")?;
                    writeln!(out, "        {res_name}[upd_off_{res_name} + i] = {u}[i];")?;
                    writeln!(out, "    }}")?;
                } else {
                    writeln!(out, "    for (var i = 0u; i < {u_len}u; i = i + 1u) {{")?;
                    writeln!(out, "        {res_name}[i] = {u}[i];")?;
                    writeln!(out, "    }}")?;
                }
            }
            StableHloOp::ReduceWindow { .. } => {
                bail!("stablehlo.reduce_window is not yet supported in WGSL codegen");
            }
            StableHloOp::Convolution { lhs, rhs, .. } => {
                let fgc = op
                    .attributes
                    .get("feature_group_count")
                    .and_then(|a| match a {
                        Attribute::Int(v) => Some(*v),
                        _ => None,
                    })
                    .unwrap_or(1);
                let has_dilation = ["rhs_dilation", "lhs_dilation"].iter().any(|k| {
                    op.attributes
                        .get(*k)
                        .and_then(|a| a.as_int_slice())
                        .is_some_and(|s| s.iter().any(|&d| d > 1))
                });
                if fgc > 1 || has_dilation {
                    bail!(
                        "stablehlo.convolution with feature_group_count={fgc} or non-unit \
                         dilation is not yet supported in WGSL codegen"
                    );
                }
                let a = value_ident(module, lhs, names, counter);
                let b = value_ident(module, rhs, names, counter);
                let a_len = tensor_len(module, lhs).max(1);
                let b_len = tensor_len(module, rhs).max(1);
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        var acc: f32 = 0.0;")?;
                writeln!(out, "        for (var k = 0u; k < {b_len}u; k = k + 1u) {{")?;
                writeln!(
                    out,
                    "            if (i + k < {a_len}u) {{ acc = acc + {a}[i + k] * {b}[k]; }}"
                )?;
                writeln!(out, "        }}")?;
                writeln!(out, "        {res_name}[i] = acc;")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Gather {
                operand,
                start_indices,
                ..
            } => {
                let tbl = value_ident(module, operand, names, counter);
                let idx_v = value_ident(module, start_indices, names, counter);
                let spec = crate::stablehlo::ResolvedGatherSpec::from_module_op(module, op)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if res_len == 0 {
                    bail!("stablehlo.gather: zero-sized result is not supported in WGSL");
                }
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                if let Some((num_rows, cols, n_idx)) = spec.is_contiguous_axis0_row_lookup() {
                    let max_row = num_rows.saturating_sub(1);
                    writeln!(out, "    for (var r = 0u; r < {n_idx}u; r = r + 1u) {{")?;
                    writeln!(
                        out,
                        "        let row = u32(clamp(i32(round({idx_v}[r])), 0, {max_row}));"
                    )?;
                    writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
                    writeln!(
                        out,
                        "            {res_name}[r * {cols}u + c] = {tbl}[row * {cols}u + c];"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else {
                    let gather_plan = gather_index_plan(
                        &spec,
                        tensor_len(module, operand),
                        tensor_len(module, start_indices),
                    )?;
                    writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                    for coord in &gather_plan.result_coords {
                        let expr = coord.index_expr("u");
                        writeln!(out, "        let c_{} = {expr};", coord.res_dim)?;
                    }
                    if gather_plan.need_si {
                        let si_base = gather_plan.si_base_expr("0u", "u");
                        writeln!(out, "        let si_base = {si_base};")?;
                    }
                    writeln!(out, "        var op_idx = 0u;")?;
                    for dim_term in &gather_plan.operand_dims {
                        if let Some(si) = dim_term.start_index {
                            let si_expr = si.si_index_expr("u");
                            writeln!(
                                out,
                                "        let s_{} = \
                                 u32(clamp(i32(round({idx_v}[{si_expr}])), 0, {}));",
                                si.index_pos, si.max_start
                            )?;
                        }
                        if let Some(coord) = dim_term.coord_expr() {
                            if dim_term.operand_stride == 1 {
                                writeln!(out, "        op_idx = op_idx + {coord};")?;
                            } else {
                                writeln!(
                                    out,
                                    "        op_idx = op_idx + {coord} * {}u;",
                                    dim_term.operand_stride
                                )?;
                            }
                        }
                    }
                    writeln!(out, "        {res_name}[i] = {tbl}[op_idx];")?;
                    writeln!(out, "    }}")?;
                }
            }
            StableHloOp::Scatter {
                operand,
                scatter_indices,
                updates,
                ..
            } => {
                let base = value_ident(module, operand, names, counter);
                let idx_v = value_ident(module, scatter_indices, names, counter);
                let upd = value_ident(module, updates, names, counter);
                let n_idx = tensor_len(module, scatter_indices).max(1);
                let upd_len = tensor_len(module, updates);
                let cols = (upd_len / n_idx).max(1);
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {base}[i];")?;
                writeln!(out, "    }}")?;
                writeln!(out, "    for (var r = 0u; r < {n_idx}u; r = r + 1u) {{")?;
                writeln!(out, "        let row = u32({idx_v}[r]);")?;
                writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
                writeln!(
                    out,
                    "            {res_name}[row * {cols}u + c] = {upd}[r * {cols}u + c];"
                )?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::DotGeneral {
                lhs,
                rhs,
                dimension_numbers: dims,
                ..
            } => {
                let packed = dims.rhs_contracting_dimensions == [1];
                let a = value_ident(module, lhs, names, counter);
                let b = value_ident(module, rhs, names, counter);
                let (m, k, n) = matmul_dims_ex(module, lhs, rhs, packed);
                let b_idx = if packed {
                    format!("n * {k}u + k")
                } else {
                    format!("k * {n}u + n")
                };
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var m = 0u; m < {m}u; m = m + 1u) {{")?;
                writeln!(out, "        for (var n = 0u; n < {n}u; n = n + 1u) {{")?;
                writeln!(out, "            var acc: f32 = 0.0;")?;
                writeln!(out, "            for (var k = 0u; k < {k}u; k = k + 1u) {{")?;
                writeln!(
                    out,
                    "                acc = acc + {a}[m * {k}u + k] * {b}[{b_idx}];"
                )?;
                writeln!(out, "            }}")?;
                writeln!(out, "            {res_name}[m * {n}u + n] = acc;")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            }
            StableHloOp::Composite { name, inputs, .. } => {
                emit_wgsl_composite(
                    module, op, &name, &inputs, res_val, res_name, res_len, names, counter, out,
                )?;
            }
            _ => {
                let a = op
                    .operands
                    .first()
                    .map(|&v| value_ident(module, v, names, counter))
                    .unwrap_or_else(|| "input_0".to_string());
                writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
                writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
                writeln!(out, "        {res_name}[i] = {a}[i];")?;
                writeln!(out, "    }}")?;
            }
        }
    } else if op.name.dialect == "castforge" {
        let full_name = format!("castforge.{}", op.name.name);
        let inputs: Vec<ValueId> = op.operands.to_vec();
        emit_wgsl_composite(
            module, op, &full_name, &inputs, res_val, res_name, res_len, names, counter, out,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_wgsl_composite(
    module: &Module,
    op: &Operation,
    name: &str,
    inputs: &[ValueId],
    res_val: ValueId,
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    if name == "castforge.fused_add_max" && inputs.len() == 3 {
        let a_n = value_ident(module, inputs[0], names, counter);
        let b_n = value_ident(module, inputs[1], names, counter);
        let c_n = value_ident(module, inputs[2], names, counter);
        let a = wgsl_idx(module, inputs[0], res_len, &a_n, "i");
        let b = wgsl_idx(module, inputs[1], res_len, &b_n, "i");
        let c = wgsl_idx(module, inputs[2], res_len, &c_n, "i");
        writeln!(
            out,
            "    // Lowered from stablehlo.composite (castforge.fused_add_max)"
        )?;
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(out, "        {res_name}[i] = max({a} + {b}, {c});")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fma" && inputs.len() >= 3 {
        let a_n = value_ident(module, inputs[0], names, counter);
        let b_n = value_ident(module, inputs[1], names, counter);
        let c_n = value_ident(module, inputs[2], names, counter);
        let a = wgsl_idx(module, inputs[0], res_len, &a_n, "i");
        let b = wgsl_idx(module, inputs[1], res_len, &b_n, "i");
        let c = wgsl_idx(module, inputs[2], res_len, &c_n, "i");
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(out, "        {res_name}[i] = fma({a}, {b}, {c});")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_matmul_epilogue" && inputs.len() >= 3 {
        let packed = op
            .attributes
            .get("packed_rhs")
            .is_some_and(|a| matches!(a, Attribute::Bool(true)));
        let epilogue = op
            .attributes
            .get("epilogue")
            .or_else(|| op.attributes.get("activation"))
            .and_then(|a| a.as_str())
            .unwrap_or("bias_relu");
        let a = value_ident(module, inputs[0], names, counter);
        let b = value_ident(module, inputs[1], names, counter);
        let bias = value_ident(module, inputs[2], names, counter);
        let bias_expr = wgsl_idx(module, inputs[2], res_len, &bias, "flat");
        let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], packed);
        let b_idx = if packed {
            format!("n * {k}u + k")
        } else {
            format!("k * {n}u + n")
        };
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var m = 0u; m < {m}u; m = m + 1u) {{")?;
        writeln!(out, "        for (var n = 0u; n < {n}u; n = n + 1u) {{")?;
        writeln!(out, "            var acc: f32 = 0.0;")?;
        writeln!(out, "            for (var k = 0u; k < {k}u; k = k + 1u) {{")?;
        writeln!(
            out,
            "                acc = acc + {a}[m * {k}u + k] * {b}[{b_idx}];"
        )?;
        writeln!(out, "            }}")?;
        writeln!(out, "            let flat = m * {n}u + n;")?;
        writeln!(out, "            let val = acc + {bias_expr};")?;
        let (base_ep, has_res) = if let Some(stripped) = epilogue.strip_suffix("_residual") {
            (stripped, true)
        } else {
            (epilogue, false)
        };
        match base_ep {
            "bias_relu" | "relu" => {
                if let Some(&z_id) = inputs.get(3) {
                    let z_n = value_ident(module, z_id, names, counter);
                    let z = wgsl_idx(module, z_id, res_len, &z_n, "flat");
                    writeln!(out, "            let act = max(val, {z});")?;
                } else {
                    writeln!(out, "            let act = max(val, 0.0);")?;
                }
            }
            "bias_tanh" | "tanh" => {
                writeln!(out, "            let act = tanh(val);")?;
            }
            "bias_silu" | "silu" => {
                writeln!(out, "            let act = val / (1.0 + exp(-val));")?;
            }
            "bias_gelu" | "gelu" => {
                writeln!(
                    out,
                    "            let act = 0.5 * val * \
                     (1.0 + tanh(0.7978846 * (val + 0.044715 * val * val * val)));"
                )?;
            }
            "bias_scale" if inputs.len() >= 4 => {
                let s_n = value_ident(module, inputs[3], names, counter);
                let s = wgsl_idx(module, inputs[3], res_len, &s_n, "flat");
                writeln!(out, "            let act = val * {s};")?;
            }
            _ => {
                writeln!(out, "            let act = val;")?;
            }
        }
        if has_res && let Some(&res_id) = inputs.last() {
            let r_n = value_ident(module, res_id, names, counter);
            let r = wgsl_idx(module, res_id, res_len, &r_n, "flat");
            writeln!(out, "            {res_name}[flat] = act + {r};")?;
        } else {
            writeln!(out, "            {res_name}[flat] = act;")?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_swiglu" && inputs.len() >= 2 {
        let g = value_ident(module, inputs[0], names, counter);
        let u = value_ident(module, inputs[1], names, counter);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(
            out,
            "        {res_name}[i] = ({g}[i] / (1.0 + exp(-{g}[i]))) * {u}[i];"
        )?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_gated_mlp" && inputs.len() >= 2 {
        let FusedGatedMlpParams {
            m,
            k,
            n,
            activation: act,
            w_gate_idx: wg_idx,
            w_up_idx: wu_idx,
        } = fused_gated_mlp_params(module, op, inputs[0], inputs[1], true);
        let a = value_ident(module, inputs[0], names, counter);
        let w = value_ident(module, inputs[1], names, counter);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var m = 0u; m < {m}u; m = m + 1u) {{")?;
        writeln!(out, "        for (var n = 0u; n < {n}u; n = n + 1u) {{")?;
        writeln!(out, "            var gate: f32 = 0.0;")?;
        writeln!(out, "            var up: f32 = 0.0;")?;
        writeln!(out, "            for (var k = 0u; k < {k}u; k = k + 1u) {{")?;
        writeln!(out, "                let xv = {a}[m * {k}u + k];")?;
        writeln!(out, "                gate = gate + xv * {w}[{wg_idx}];")?;
        writeln!(out, "                up = up + xv * {w}[{wu_idx}];")?;
        writeln!(out, "            }}")?;
        if act == "geglu" {
            writeln!(
                out,
                "            let g_act = 0.5 * gate * \
                 (1.0 + tanh(0.7978846 * (gate + 0.044715 * gate * gate * gate)));"
            )?;
        } else {
            writeln!(out, "            let g_act = gate / (1.0 + exp(-gate));")?;
        }
        writeln!(out, "            {res_name}[m * {n}u + n] = g_act * up;")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_rmsnorm" && !inputs.is_empty() {
        let x = value_ident(module, inputs[0], names, counter);
        let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {rows}u; r = r + 1u) {{")?;
        writeln!(out, "        var sq: f32 = 0.0;")?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(out, "            let v = {x}[r * {cols}u + c];")?;
        writeln!(out, "            sq = sq + v * v;")?;
        writeln!(out, "        }}")?;
        writeln!(
            out,
            "        let inv_rms = inverseSqrt(sq / f32({cols}u) + {eps:.6});"
        )?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        if let Some(&w_id) = inputs.get(1) {
            let w = value_ident(module, w_id, names, counter);
            let w_len = tensor_len(module, w_id).max(1);
            writeln!(
                out,
                "            {res_name}[r * {cols}u + c] = \
                 {x}[r * {cols}u + c] * inv_rms * {w}[c % {w_len}u];"
            )?;
        } else {
            writeln!(
                out,
                "            {res_name}[r * {cols}u + c] = {x}[r * {cols}u + c] * inv_rms;"
            )?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_residual_rmsnorm" && inputs.len() >= 2 {
        let x = value_ident(module, inputs[0], names, counter);
        let res_in = value_ident(module, inputs[1], names, counter);
        let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {rows}u; r = r + 1u) {{")?;
        writeln!(out, "        var sq: f32 = 0.0;")?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(
            out,
            "            let h = {x}[r * {cols}u + c] + {res_in}[r * {cols}u + c];"
        )?;
        writeln!(out, "            sq = sq + h * h;")?;
        writeln!(out, "        }}")?;
        writeln!(
            out,
            "        let inv_rms = inverseSqrt(sq / f32({cols}u) + {eps:.6});"
        )?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        if let Some(&w_id) = inputs.get(2) {
            let w = value_ident(module, w_id, names, counter);
            let w_len = tensor_len(module, w_id).max(1);
            writeln!(
                out,
                "            {res_name}[r * {cols}u + c] = \
                 ({x}[r * {cols}u + c] + {res_in}[r * {cols}u + c]) * inv_rms * {w}[c % {w_len}u];"
            )?;
        } else {
            writeln!(
                out,
                "            {res_name}[r * {cols}u + c] = \
                 ({x}[r * {cols}u + c] + {res_in}[r * {cols}u + c]) * inv_rms;"
            )?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_layernorm" && !inputs.is_empty() {
        let x = value_ident(module, inputs[0], names, counter);
        let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {rows}u; r = r + 1u) {{")?;
        writeln!(out, "        var sum: f32 = 0.0;")?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(out, "            sum = sum + {x}[r * {cols}u + c];")?;
        writeln!(out, "        }}")?;
        writeln!(out, "        let mean = sum / f32({cols}u);")?;
        writeln!(out, "        var var_s: f32 = 0.0;")?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(out, "            let d = {x}[r * {cols}u + c] - mean;")?;
        writeln!(out, "            var_s = var_s + d * d;")?;
        writeln!(out, "        }}")?;
        writeln!(
            out,
            "        let inv = inverseSqrt(var_s / f32({cols}u) + {eps:.6});"
        )?;
        let mut expr = format!("({x}[r * {cols}u + c] - mean) * inv");
        if let Some(&g_id) = inputs.get(1) {
            let g = value_ident(module, g_id, names, counter);
            let g_len = tensor_len(module, g_id).max(1);
            expr = format!("{expr} * {g}[c % {g_len}u]");
        }
        if let Some(&b_id) = inputs.get(2) {
            let b = value_ident(module, b_id, names, counter);
            let b_len = tensor_len(module, b_id).max(1);
            expr = format!("{expr} + {b}[c % {b_len}u]");
        }
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(out, "            {res_name}[r * {cols}u + c] = {expr};")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if matches!(
        name,
        "castforge.fused_softmax" | "castforge.fused_log_softmax"
    ) && !inputs.is_empty()
    {
        let x = value_ident(module, inputs[0], names, counter);
        let (rows, cols) = rowwise_shape(module, res_val, res_len);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {rows}u; r = r + 1u) {{")?;
        writeln!(out, "        var max_v: f32 = {x}[r * {cols}u];")?;
        writeln!(out, "        for (var c = 1u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(out, "            max_v = max(max_v, {x}[r * {cols}u + c]);")?;
        writeln!(out, "        }}")?;
        writeln!(out, "        var sum_exp: f32 = 0.0;")?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(
            out,
            "            sum_exp = sum_exp + exp({x}[r * {cols}u + c] - max_v);"
        )?;
        writeln!(out, "        }}")?;
        if name == "castforge.fused_log_softmax" {
            writeln!(out, "        let lse: f32 = max_v + log(sum_exp);")?;
            writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
            writeln!(
                out,
                "            {res_name}[r * {cols}u + c] = {x}[r * {cols}u + c] - lse;"
            )?;
            writeln!(out, "        }}")?;
        } else {
            writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
            writeln!(
                out,
                "            {res_name}[r * {cols}u + c] = \
                 exp({x}[r * {cols}u + c] - max_v) / sum_exp;"
            )?;
            writeln!(out, "        }}")?;
        }
        writeln!(out, "    }}")?;
    } else if matches!(
        name,
        "castforge.fused_attention" | "castforge.flash_attention"
    ) && inputs.len() >= 3
    {
        let q = value_ident(module, inputs[0], names, counter);
        let k = value_ident(module, inputs[1], names, counter);
        let v = value_ident(module, inputs[2], names, counter);
        let FusedAttentionParams {
            seq_q,
            d_k,
            seq_kv,
            d_v,
            scale,
            k_idx,
        } = fused_attention_params(module, op, inputs[0], inputs[2], Some(res_len));
        let mask_info = inputs.get(3).map(|&mask_id| {
            let m_name = value_ident(module, mask_id, names, counter);
            let m_len = tensor_len(module, mask_id).max(1);
            let m_idx = if m_len >= seq_q * seq_kv {
                format!("r * {seq_kv}u + c")
            } else {
                format!("(r * {seq_kv}u + c) % {m_len}u")
            };
            format!("{m_name}[{m_idx}]")
        });
        let sc_s = format_wgsl_f32(scale);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {seq_q}u; r = r + 1u) {{")?;
        writeln!(out, "        var o_acc: array<f32, {d_v}>;")?;
        writeln!(out, "        var m_prev: f32 = -1e30;")?;
        writeln!(out, "        var l_prev: f32 = 0.0;")?;
        writeln!(
            out,
            "        for (var c = 0u; c < {seq_kv}u; c = c + 1u) {{"
        )?;
        writeln!(out, "            var acc: f32 = 0.0;")?;
        writeln!(
            out,
            "            for (var kd = 0u; kd < {d_k}u; kd = kd + 1u) {{"
        )?;
        writeln!(
            out,
            "                acc = acc + {q}[r * {d_k}u + kd] * {k}[{k_idx}];"
        )?;
        writeln!(out, "            }}")?;
        if let Some(m_e) = mask_info {
            writeln!(out, "            let s = acc * {sc_s} + {m_e};")?;
        } else {
            writeln!(out, "            let s = acc * {sc_s};")?;
        }
        writeln!(out, "            let m_new = max(m_prev, s);")?;
        writeln!(out, "            let alpha = exp(m_prev - m_new);")?;
        writeln!(out, "            let beta = exp(s - m_new);")?;
        writeln!(out, "            l_prev = l_prev * alpha + beta;")?;
        writeln!(
            out,
            "            for (var d = 0u; d < {d_v}u; d = d + 1u) {{"
        )?;
        writeln!(
            out,
            "                o_acc[d] = o_acc[d] * alpha + beta * {v}[c * {d_v}u + d];"
        )?;
        writeln!(out, "            }}")?;
        writeln!(out, "            m_prev = m_new;")?;
        writeln!(out, "        }}")?;
        writeln!(out, "        for (var d = 0u; d < {d_v}u; d = d + 1u) {{")?;
        writeln!(
            out,
            "            {res_name}[r * {d_v}u + d] = o_acc[d] / l_prev;"
        )?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_qmatmul" && inputs.len() >= 2 {
        let QMatmulParams {
            m,
            k,
            n,
            scale,
            zp,
            b_idx,
            epilogue,
        } = qmatmul_params(module, op, inputs[0], inputs[1], true);
        let a = value_ident(module, inputs[0], names, counter);
        let w_q = value_ident(module, inputs[1], names, counter);
        let sc_s = format_wgsl_f32(scale);
        let z_info = inputs.get(3).map(|&z_id| {
            let z_name = value_ident(module, z_id, names, counter);
            let z_len = tensor_len(module, z_id).max(1);
            let z_idx = if z_len <= n {
                format!("n % {z_len}u")
            } else {
                format!("(m * {n}u + n) % {z_len}u")
            };
            format!("{z_name}[{z_idx}]")
        });
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var m = 0u; m < {m}u; m = m + 1u) {{")?;
        writeln!(out, "        for (var n = 0u; n < {n}u; n = n + 1u) {{")?;
        writeln!(out, "            var acc: f32 = 0.0;")?;
        writeln!(out, "            for (var k = 0u; k < {k}u; k = k + 1u) {{")?;
        writeln!(
            out,
            "                let w_val = f32(i32({w_q}[{b_idx}]) - {zp}i) * {sc_s};"
        )?;
        writeln!(
            out,
            "                acc = acc + {a}[m * {k}u + k] * w_val;"
        )?;
        writeln!(out, "            }}")?;
        if let Some(&bias_id) = inputs.get(2) {
            let bias = value_ident(module, bias_id, names, counter);
            let bias_len = tensor_len(module, bias_id).max(1);
            let bias_idx = if bias_len <= n {
                format!("n % {bias_len}u")
            } else {
                format!("m * {n}u + n")
            };
            writeln!(out, "            let qval = acc + {bias}[{bias_idx}];")?;
            let out_expr = match epilogue {
                "bias_relu" | "relu" => {
                    let floor_e = z_info.as_deref().unwrap_or("0.0");
                    format!("max(qval, {floor_e})")
                }
                "bias_tanh" | "tanh" => "tanh(qval)".to_string(),
                "bias_silu" | "silu" => "(qval / (1.0 + exp(-qval)))".to_string(),
                "bias_gelu" | "gelu" => "(0.5 * qval * (1.0 + tanh(0.79788456 * \
                     (qval + 0.044715 * qval * qval * qval))))"
                    .to_string(),
                "bias_scale" => {
                    if let Some(z_e) = z_info.as_deref() {
                        format!("(qval * {z_e})")
                    } else {
                        "qval".to_string()
                    }
                }
                _ => "qval".to_string(),
            };
            writeln!(out, "            {res_name}[m * {n}u + n] = {out_expr};")?;
        } else {
            writeln!(out, "            {res_name}[m * {n}u + n] = acc;")?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_moe" && inputs.len() >= 4 {
        let packed = op
            .attributes
            .get("packed_rhs")
            .is_some_and(|a| matches!(a, Attribute::Bool(true)));
        let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], packed);
        let a = value_ident(module, inputs[0], names, counter);
        let w1 = value_ident(module, inputs[1], names, counter);
        let w2 = value_ident(module, inputs[2], names, counter);
        let g = value_ident(module, inputs[3], names, counter);
        let g_len = tensor_len(module, inputs[3]).max(1);
        let b_idx = if packed {
            format!("n * {k}u + k")
        } else {
            format!("k * {n}u + n")
        };
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var m = 0u; m < {m}u; m = m + 1u) {{")?;
        writeln!(out, "        for (var n = 0u; n < {n}u; n = n + 1u) {{")?;
        writeln!(out, "            var acc1: f32 = 0.0;")?;
        writeln!(out, "            var acc2: f32 = 0.0;")?;
        writeln!(out, "            for (var k = 0u; k < {k}u; k = k + 1u) {{")?;
        writeln!(out, "                let xv = {a}[m * {k}u + k];")?;
        writeln!(out, "                acc1 = acc1 + xv * {w1}[{b_idx}];")?;
        writeln!(out, "                acc2 = acc2 + xv * {w2}[{b_idx}];")?;
        writeln!(out, "            }}")?;
        writeln!(out, "            let flat = m * {n}u + n;")?;
        writeln!(out, "            let gv = {g}[flat % {g_len}u];")?;
        if let Some(&g1_id) = inputs.get(4) {
            let g1 = value_ident(module, g1_id, names, counter);
            let g1_len = tensor_len(module, g1_id).max(1);
            writeln!(
                out,
                "            {res_name}[flat] = acc1 * gv + acc2 * {g1}[flat % {g1_len}u];"
            )?;
        } else {
            writeln!(
                out,
                "            {res_name}[flat] = acc1 * gv + acc2 * (1.0 - gv);"
            )?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_map_reduce" && inputs.len() >= 2 {
        let x = value_ident(module, inputs[0], names, counter);
        let init_v = value_ident(module, inputs[1], names, counter);
        let x_len = tensor_len(module, inputs[0]);
        let red_ext = (x_len / res_len.max(1)).max(1);
        let map_op = op
            .attributes
            .get("map_op")
            .and_then(|a| a.as_str())
            .unwrap_or("exponential");
        let elem = format!("{x}[r * {red_ext}u + c]");
        let mapped = match map_op {
            "exponential" => format!("exp({elem})"),
            "abs" => format!("abs({elem})"),
            "tanh" => format!("tanh({elem})"),
            "square" => format!("({elem} * {elem})"),
            _ => elem,
        };
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {res_len}u; r = r + 1u) {{")?;
        writeln!(out, "        var acc: f32 = {init_v}[0u];")?;
        writeln!(
            out,
            "        for (var c = 0u; c < {red_ext}u; c = c + 1u) {{"
        )?;
        writeln!(out, "            acc = acc + {mapped};")?;
        writeln!(out, "        }}")?;
        writeln!(out, "        {res_name}[r] = acc;")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_loop_chain" && !inputs.is_empty() {
        let steps_str = op
            .attributes
            .get("steps")
            .and_then(|a| a.as_str())
            .unwrap_or("");
        let ext_exprs: Vec<String> = inputs
            .iter()
            .map(|&v| {
                let n = value_ident(module, v, names, counter);
                wgsl_idx(module, v, res_len, &n, "i")
            })
            .collect();
        let steps = parse_fused_loop_chain_steps(steps_str, true);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        for step in &steps {
            let idx = step.index;
            let args = resolve_fused_loop_args(&step.args, &ext_exprs, "0.0");
            let a0 = args.first().map(String::as_str).unwrap_or("0.0");
            let a1 = args.get(1).map(String::as_str).unwrap_or("0.0");
            let expr = match step.op_name {
                "add" => format!("({a0}) + ({a1})"),
                "subtract" => format!("({a0}) - ({a1})"),
                "multiply" => format!("({a0}) * ({a1})"),
                "divide" => format!("({a0}) / ({a1})"),
                "maximum" => format!("max({a0}, {a1})"),
                "minimum" => format!("min({a0}, {a1})"),
                "exponential" => format!("exp({a0})"),
                "tanh" => format!("tanh({a0})"),
                "rsqrt" => format!("inverseSqrt({a0})"),
                _ => a0.to_string(),
            };
            writeln!(out, "        let s{idx}: f32 = {expr};")?;
        }
        let last_idx = steps.last().map(|s| s.index).unwrap_or(0);
        writeln!(out, "        {res_name}[i] = s{last_idx};")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.static_quantize" && !inputs.is_empty() {
        let x = value_ident(module, inputs[0], names, counter);
        let scale = match op.attributes.get("scale") {
            Some(Attribute::Float(f)) => (*f as f32).max(1e-8),
            _ => 1.0 / 127.0,
        };
        let zp = match op.attributes.get("zero_point") {
            Some(Attribute::Int(z)) => *z as f32,
            _ => 0.0,
        };
        let qmin = match op.attributes.get("qmin") {
            Some(Attribute::Int(v)) => *v as f32,
            _ => -128.0,
        };
        let qmax = match op.attributes.get("qmax") {
            Some(Attribute::Int(v)) => *v as f32,
            _ => 127.0,
        };
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(
            out,
            "        let q = clamp(round({x}[i] / {scale:.8} + {zp:.1}), {qmin:.1}, {qmax:.1});"
        )?;
        writeln!(out, "        {res_name}[i] = (q - {zp:.1}) * {scale:.8};")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.nan_guard" && !inputs.is_empty() {
        let x = value_ident(module, inputs[0], names, counter);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(out, "        let v = {x}[i];")?;
        writeln!(
            out,
            "        {res_name}[i] = select(0.0, clamp(v, -65504.0, 65504.0), v == v);"
        )?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_rope" && inputs.len() >= 3 {
        let x = value_ident(module, inputs[0], names, counter);
        let c_arr = value_ident(module, inputs[1], names, counter);
        let s_arr = value_ident(module, inputs[2], names, counter);
        let dims = module.values[res_val]
            .ty
            .as_tensor()
            .map(tensor_shape_dims)
            .unwrap_or_else(|| vec![1, res_len]);
        let cols = *dims.last().unwrap_or(&res_len).max(&2);
        let rows = (res_len / cols).max(1);
        let half = cols / 2;
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var r = 0u; r < {rows}u; r = r + 1u) {{")?;
        writeln!(out, "        for (var c = 0u; c < {cols}u; c = c + 1u) {{")?;
        writeln!(out, "            let idx = r * {cols}u + c;")?;
        writeln!(
            out,
            "            let rot = select(\
             {x}[idx - {half}u], -{x}[idx + {half}u], c < {half}u);"
        )?;
        writeln!(
            out,
            "            {res_name}[idx] = \
             {x}[idx] * {c_arr}[idx] + rot * {s_arr}[idx];"
        )?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_gelu" && !inputs.is_empty() {
        let x = value_ident(module, inputs[0], names, counter);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(out, "        let v = {x}[i];")?;
        writeln!(
            out,
            "        {res_name}[i] = 0.5 * v * \
             (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)));"
        )?;
        writeln!(out, "    }}")?;
    } else if name == "castforge.fused_geglu" && inputs.len() >= 2 {
        let g = value_ident(module, inputs[0], names, counter);
        let u = value_ident(module, inputs[1], names, counter);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(out, "        let v = {g}[i];")?;
        writeln!(
            out,
            "        let gv = 0.5 * v * \
             (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)));"
        )?;
        writeln!(out, "        {res_name}[i] = gv * {u}[i];")?;
        writeln!(out, "    }}")?;
    } else if matches!(
        name,
        "castforge.profile_region"
            | "castforge.kv_cache_update"
            | "castforge.host_offload"
            | "castforge.stream_wait"
            | "castforge.all_reduce"
    ) && !inputs.is_empty()
    {
        let a = value_ident(module, inputs[0], names, counter);
        writeln!(out, "    var {res_name}: array<f32, {res_len}>;")?;
        writeln!(out, "    for (var i = 0u; i < {res_len}u; i = i + 1u) {{")?;
        writeln!(out, "        {res_name}[i] = {a}[i];")?;
        writeln!(out, "    }}")?;
    } else {
        bail!("Unsupported composite `{name}` in WGSL codegen");
    }
    Ok(())
}

/// Emits WebGPU WGSL compute shader code from a lowered [`LoopModule`].
pub fn emit_wgsl_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_wgsl_from_loop_ir_with_workgroup(loop_mod, 64)
}

/// Emits WebGPU WGSL compute shader code from a lowered [`LoopModule`] with a configurable
/// `@workgroup_size`.
pub fn emit_wgsl_from_loop_ir_with_workgroup(
    loop_mod: &LoopModule,
    wg_size: u32,
) -> Result<String> {
    emit_wgsl_with_metadata_from_loop_ir_inner(
        loop_mod,
        wg_size,
        DEFAULT_DENSE_CONST_FAST_THRESHOLD,
    )
    .map(|compiled| compiled.shader_source)
}

/// Emits WebGPU WGSL compute shader code from a lowered [`LoopModule`] parameterized by
/// [`TargetConfig`].
pub(crate) fn emit_wgsl_from_loop_ir_with_config(
    loop_mod: &LoopModule,
    config: &TargetConfig,
) -> Result<String> {
    emit_wgsl_with_metadata_from_loop_ir_inner(
        loop_mod,
        config.wgsl_workgroup_size,
        config.dense_const_fast_threshold,
    )
    .map(|compiled| compiled.shader_source)
}

/// Emits WebGPU WGSL compute shader code and structured [`WgslCompiledModule`] dispatch metadata
/// from a lowered [`LoopModule`] with a configurable `@workgroup_size`.
pub fn emit_wgsl_with_metadata_from_loop_ir(
    loop_mod: &LoopModule,
    wg_size: u32,
) -> Result<WgslCompiledModule> {
    emit_wgsl_with_metadata_from_loop_ir_inner(
        loop_mod,
        wg_size,
        DEFAULT_DENSE_CONST_FAST_THRESHOLD,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AffineIndex {
    constant: i64,
    terms: BTreeMap<String, i64>,
}

impl AffineIndex {
    fn from_index_expr(expr: &IndexExpr) -> Option<Self> {
        match expr {
            IndexExpr::Const(c) => Some(Self {
                constant: *c,
                terms: BTreeMap::new(),
            }),
            IndexExpr::Var(v) => {
                let mut terms = BTreeMap::new();
                terms.insert(v.clone(), 1);
                Some(Self { constant: 0, terms })
            }
            IndexExpr::Add(a, b) => {
                let mut lhs = Self::from_index_expr(a)?;
                let rhs = Self::from_index_expr(b)?;
                lhs.constant = lhs.constant.checked_add(rhs.constant)?;
                for (k, v) in rhs.terms {
                    let entry = lhs.terms.entry(k.clone()).or_insert(0);
                    *entry = entry.checked_add(v)?;
                    if *entry == 0 {
                        lhs.terms.remove(&k);
                    }
                }
                Some(lhs)
            }
            IndexExpr::Sub(a, b) => {
                let mut lhs = Self::from_index_expr(a)?;
                let rhs = Self::from_index_expr(b)?;
                lhs.constant = lhs.constant.checked_sub(rhs.constant)?;
                for (k, v) in rhs.terms {
                    let entry = lhs.terms.entry(k.clone()).or_insert(0);
                    *entry = entry.checked_sub(v)?;
                    if *entry == 0 {
                        lhs.terms.remove(&k);
                    }
                }
                Some(lhs)
            }
            IndexExpr::Mul(a, b) => {
                let lhs = Self::from_index_expr(a)?;
                let rhs = Self::from_index_expr(b)?;
                if lhs.terms.is_empty() {
                    rhs.scale(lhs.constant)
                } else if rhs.terms.is_empty() {
                    lhs.scale(rhs.constant)
                } else {
                    None
                }
            }
            IndexExpr::LoadToInt { .. }
            | IndexExpr::Div(_, _)
            | IndexExpr::Rem(_, _)
            | IndexExpr::Clamp { .. } => None,
        }
    }

    fn scale(mut self, factor: i64) -> Option<Self> {
        self.constant = self.constant.checked_mul(factor)?;
        if factor == 0 {
            self.terms.clear();
            return Some(self);
        }
        for v in self.terms.values_mut() {
            *v = v.checked_mul(factor)?;
        }
        Some(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SliceCoverage {
    base_const: i64,
    base_terms: BTreeMap<String, i64>,
    covered: Vec<(i64, usize)>,
}

impl SliceCoverage {
    fn contiguous_span(&self) -> Option<usize> {
        let mut dims = self.covered.clone();
        dims.sort_unstable_by_key(|&(stride, _)| stride);
        let mut span = 1usize;
        for (stride, upper) in dims {
            if stride <= 0 || upper == 0 {
                return None;
            }
            let stride_u = usize::try_from(stride).ok()?;
            if stride_u != span {
                return None;
            }
            span = span.checked_mul(upper)?;
        }
        Some(span)
    }

    fn covers_read(&self, read_idx: &IndexExpr, active_loops: &[(String, usize)]) -> bool {
        let Some(span) = self.contiguous_span() else {
            return false;
        };
        let Some(aff) = AffineIndex::from_index_expr(read_idx) else {
            return false;
        };
        for (var, &expected_coeff) in &self.base_terms {
            if aff.terms.get(var).copied().unwrap_or(0) != expected_coeff {
                return false;
            }
        }
        let Some(mut rem_max) = aff.constant.checked_sub(self.base_const) else {
            return false;
        };
        if rem_max < 0 {
            return false;
        }
        for (var, &coeff) in &aff.terms {
            if self.base_terms.contains_key(var) {
                continue;
            }
            if coeff < 0 {
                return false;
            }
            let Some(&(_, upper)) = active_loops.iter().rev().find(|(v, _)| v == var) else {
                return false;
            };
            if upper == 0 {
                return false;
            }
            let Ok(max_iter) = i64::try_from(upper - 1) else {
                return false;
            };
            let Some(term_max) = coeff.checked_mul(max_iter) else {
                return false;
            };
            let Some(next_max) = rem_max.checked_add(term_max) else {
                return false;
            };
            rem_max = next_max;
        }
        usize::try_from(rem_max).is_ok_and(|max_off| max_off < span)
    }

    fn lift_loop(&self, var: &str, upper: usize) -> Option<Self> {
        if upper == 0 {
            return None;
        }
        let &stride = self.base_terms.get(var)?;
        if stride <= 0 {
            return None;
        }
        let mut base_terms = self.base_terms.clone();
        base_terms.remove(var);
        let mut covered = self.covered.clone();
        covered.push((stride, upper));
        Some(Self {
            base_const: self.base_const,
            base_terms,
            covered,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BufInitState {
    Uninit,
    FullyWritten,
    MustZeroInit,
}

fn const_fill_value_len(values: &ConstFillValues) -> usize {
    match values {
        ConstFillValues::Splat { len, .. }
        | ConstFillValues::SplatF64 { len, .. }
        | ConstFillValues::SplatInt { len, .. } => *len,
        ConstFillValues::Dense(v) => v.len(),
        ConstFillValues::DenseF64(v) => v.len(),
        ConstFillValues::DenseInt(v) => v.len(),
    }
}

struct OverwriteAnalyzer {
    buf_lens: HashMap<String, usize>,
    states: HashMap<String, BufInitState>,
    active_loops: Vec<(String, usize)>,
}

impl OverwriteAnalyzer {
    fn new(buf_lens: HashMap<String, usize>) -> Self {
        let states = buf_lens
            .keys()
            .map(|name| (name.clone(), BufInitState::Uninit))
            .collect();
        Self {
            buf_lens,
            states,
            active_loops: Vec::new(),
        }
    }

    fn record_read(
        &mut self,
        buf: &str,
        index: Option<&IndexExpr>,
        local_slices: &HashMap<String, SliceCoverage>,
    ) {
        let Some(state) = self.states.get_mut(buf) else {
            return;
        };
        if *state != BufInitState::Uninit {
            return;
        }
        if let Some(idx) = index
            && let Some(slice) = local_slices.get(buf)
            && slice.covers_read(idx, &self.active_loops)
        {
            return;
        }
        *state = BufInitState::MustZeroInit;
    }

    fn check_index_reads(
        &mut self,
        expr: &IndexExpr,
        local_slices: &HashMap<String, SliceCoverage>,
    ) {
        match expr {
            IndexExpr::Const(_) | IndexExpr::Var(_) => {}
            IndexExpr::LoadToInt { buf, index } => {
                self.check_index_reads(index, local_slices);
                self.record_read(buf, Some(index), local_slices);
            }
            IndexExpr::Add(a, b)
            | IndexExpr::Sub(a, b)
            | IndexExpr::Mul(a, b)
            | IndexExpr::Div(a, b)
            | IndexExpr::Rem(a, b) => {
                self.check_index_reads(a, local_slices);
                self.check_index_reads(b, local_slices);
            }
            IndexExpr::Clamp { val, .. } => self.check_index_reads(val, local_slices),
        }
    }

    fn check_expr_reads(&mut self, expr: &LoopExpr, local_slices: &HashMap<String, SliceCoverage>) {
        match expr {
            LoopExpr::ConstF32(_) | LoopExpr::Var(_) => {}
            LoopExpr::IndexAsF32(idx) => self.check_index_reads(idx, local_slices),
            LoopExpr::Load { buf, index } => {
                self.check_index_reads(index, local_slices);
                self.record_read(buf, Some(index), local_slices);
            }
            LoopExpr::Unary { arg, .. }
            | LoopExpr::IsNan(arg)
            | LoopExpr::DequantI8 { val: arg, .. } => {
                self.check_expr_reads(arg, local_slices);
            }
            LoopExpr::Binary { lhs, rhs, .. } | LoopExpr::Compare { lhs, rhs, .. } => {
                self.check_expr_reads(lhs, local_slices);
                self.check_expr_reads(rhs, local_slices);
            }
            LoopExpr::Select {
                cond,
                on_true,
                on_false,
            } => {
                self.check_expr_reads(cond, local_slices);
                self.check_expr_reads(on_true, local_slices);
                self.check_expr_reads(on_false, local_slices);
            }
        }
    }

    fn check_cond_reads(&mut self, cond: &LoopCond, local_slices: &HashMap<String, SliceCoverage>) {
        match cond {
            LoopCond::InBounds { expr, .. } => self.check_index_reads(expr, local_slices),
            LoopCond::And(a, b) => {
                self.check_cond_reads(a, local_slices);
                self.check_cond_reads(b, local_slices);
            }
            LoopCond::NonZero(expr) => self.check_expr_reads(expr, local_slices),
        }
    }

    fn visit_stmts(
        &mut self,
        stmts: &[&LoopStmt],
        top_level_extent: Option<usize>,
        local_slices: &mut HashMap<String, SliceCoverage>,
    ) {
        for stmt in stmts {
            match stmt {
                LoopStmt::Comment(_) | LoopStmt::Alloc { .. } => {}
                LoopStmt::ConstFill { dst, values } => {
                    if self.states.get(dst) == Some(&BufInitState::Uninit) {
                        let fill_len = const_fill_value_len(values);
                        let buf_len = self.buf_lens.get(dst).copied().unwrap_or(0);
                        if buf_len > 0 && fill_len >= buf_len {
                            if self.active_loops.is_empty() {
                                self.states.insert(dst.clone(), BufInitState::FullyWritten);
                            } else {
                                local_slices.insert(
                                    dst.clone(),
                                    SliceCoverage {
                                        base_const: 0,
                                        base_terms: BTreeMap::new(),
                                        covered: vec![(1, fill_len)],
                                    },
                                );
                            }
                        }
                    }
                }
                LoopStmt::LetScalar { init: expr, .. } | LoopStmt::SetScalar { expr, .. } => {
                    self.check_expr_reads(expr, local_slices);
                }
                LoopStmt::Assign { dst, index, expr } => {
                    self.check_index_reads(index, local_slices);
                    self.check_expr_reads(expr, local_slices);
                    if self.states.get(dst) == Some(&BufInitState::Uninit)
                        && let Some(aff) = AffineIndex::from_index_expr(index)
                    {
                        let cov = SliceCoverage {
                            base_const: aff.constant,
                            base_terms: aff.terms,
                            covered: Vec::new(),
                        };
                        if self.active_loops.is_empty() {
                            let buf_len = self.buf_lens.get(dst).copied().unwrap_or(0);
                            if buf_len == 1 && cov.base_const == 0 && cov.base_terms.is_empty() {
                                self.states.insert(dst.clone(), BufInitState::FullyWritten);
                            }
                        } else {
                            local_slices.entry(dst.clone()).or_insert(cov);
                        }
                    }
                }
                LoopStmt::For {
                    var,
                    lower,
                    upper,
                    step,
                    body,
                    ..
                } => {
                    if *lower >= *upper {
                        continue;
                    }
                    let step_eff = (*step).max(1);
                    let shadows_active = self.active_loops.iter().any(|(v, _)| v == var);
                    let valid_unit_loop = *lower == 0
                        && step_eff == 1
                        && top_level_extent.is_none_or(|ext| *upper <= ext)
                        && !shadows_active;
                    let mut inner_slices = if shadows_active {
                        HashMap::new()
                    } else {
                        local_slices.clone()
                    };
                    let body_refs: Vec<&LoopStmt> = body.iter().collect();
                    if valid_unit_loop {
                        self.active_loops.push((var.clone(), *upper));
                        self.visit_stmts(&body_refs, None, &mut inner_slices);
                        self.active_loops.pop();
                        for (buf, cov) in inner_slices {
                            if local_slices.contains_key(&buf)
                                || self.states.get(&buf) != Some(&BufInitState::Uninit)
                            {
                                continue;
                            }
                            let buf_len = self.buf_lens.get(&buf).copied().unwrap_or(0);
                            if let Some(lifted) = cov.lift_loop(var, *upper) {
                                if self.active_loops.is_empty() {
                                    if buf_len > 0
                                        && lifted.base_const == 0
                                        && lifted.base_terms.is_empty()
                                        && lifted.contiguous_span() == Some(buf_len)
                                    {
                                        self.states.insert(buf, BufInitState::FullyWritten);
                                    }
                                } else {
                                    local_slices.insert(buf, lifted);
                                }
                            } else if cov.base_terms.is_empty()
                                && cov.base_const == 0
                                && buf_len > 0
                                && cov.contiguous_span().is_some_and(|s| s >= buf_len)
                            {
                                if self.active_loops.is_empty() {
                                    self.states.insert(buf, BufInitState::FullyWritten);
                                } else {
                                    local_slices.insert(buf, cov);
                                }
                            }
                        }
                    } else if shadows_active {
                        self.active_loops.push((var.clone(), 0));
                        self.visit_stmts(&body_refs, None, &mut inner_slices);
                        self.active_loops.pop();
                    } else {
                        self.visit_stmts(&body_refs, None, &mut inner_slices);
                    }
                }
                LoopStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.check_cond_reads(cond, local_slices);
                    let pre_states = self.states.clone();
                    let mut then_slices = local_slices.clone();
                    let mut else_slices = local_slices.clone();
                    let then_refs: Vec<&LoopStmt> = then_body.iter().collect();
                    let else_refs: Vec<&LoopStmt> = else_body.iter().collect();

                    self.visit_stmts(&then_refs, None, &mut then_slices);
                    let then_states = self.states.clone();

                    for (k, pre_v) in &pre_states {
                        if *pre_v == BufInitState::Uninit
                            && self.states.get(k) == Some(&BufInitState::FullyWritten)
                        {
                            self.states.insert(k.clone(), BufInitState::Uninit);
                        }
                    }
                    self.visit_stmts(&else_refs, None, &mut else_slices);

                    for (k, pre_v) in &pre_states {
                        if *pre_v != BufInitState::Uninit {
                            continue;
                        }
                        let t = then_states.get(k).copied().unwrap_or(BufInitState::Uninit);
                        let e = self.states.get(k).copied().unwrap_or(BufInitState::Uninit);
                        let merged = if t == BufInitState::MustZeroInit
                            || e == BufInitState::MustZeroInit
                        {
                            BufInitState::MustZeroInit
                        } else if t == BufInitState::FullyWritten && e == BufInitState::FullyWritten
                        {
                            BufInitState::FullyWritten
                        } else {
                            BufInitState::Uninit
                        };
                        self.states.insert(k.clone(), merged);
                    }

                    for (buf, then_cov) in then_slices {
                        if !local_slices.contains_key(&buf)
                            && self.states.get(&buf) == Some(&BufInitState::Uninit)
                            && else_slices.get(&buf) == Some(&then_cov)
                        {
                            local_slices.insert(buf, then_cov);
                        }
                    }
                }
                LoopStmt::Call { args, .. } => {
                    for arg in args {
                        self.record_read(arg, None, local_slices);
                    }
                }
                LoopStmt::TiledGemm(g) => {
                    self.record_read(&g.lhs, None, local_slices);
                    self.record_read(&g.rhs, None, local_slices);
                    if let Some(crate::ir::GemmRhsDequant::PerColScale { scale_buf }) =
                        &g.rhs_dequant
                    {
                        self.record_read(scale_buf, None, local_slices);
                    }
                    if let Some(ep) = &g.epilogue {
                        self.record_read(&ep.bias, None, local_slices);
                        if let crate::ir::GemmEpilogueAct::BiasScale { scale_buf } = &ep.activation
                        {
                            self.record_read(scale_buf, None, local_slices);
                        }
                        if let Some(res) = &ep.residual {
                            self.record_read(res, None, local_slices);
                        }
                    }
                    if self.states.get(&g.dst) == Some(&BufInitState::Uninit)
                        && self.active_loops.is_empty()
                    {
                        let buf_len = self.buf_lens.get(&g.dst).copied().unwrap_or(0);
                        if buf_len > 0 && g.total_out() >= buf_len {
                            self.states
                                .insert(g.dst.clone(), BufInitState::FullyWritten);
                        }
                    }
                }
            }
        }
    }
}

fn analyze_kernel_buffer_zero_init(
    kernel: &LoopKernel,
    gpu_plan: &crate::codegen::targets::gpu_c::GpuKernelPlan<'_>,
    multi_stage: bool,
    single_stage_extent: usize,
) -> HashMap<String, bool> {
    let mut buf_lens: HashMap<String, usize> = HashMap::new();
    for (name, len, _) in &gpu_plan.arena_bufs {
        buf_lens.insert(name.clone(), *len);
    }
    for (name, len) in &gpu_plan.non_arena_bufs {
        buf_lens.insert(name.clone(), *len);
    }
    for (name, len) in &kernel.outputs {
        buf_lens.insert(name.clone(), *len);
    }

    let mut analyzer = OverwriteAnalyzer::new(buf_lens);
    let mut local_slices = HashMap::new();
    if multi_stage {
        for stage in &gpu_plan.stages {
            analyzer.visit_stmts(&stage.stmts, Some(stage.extent.max(1)), &mut local_slices);
        }
    } else {
        let body_refs: Vec<&LoopStmt> = kernel.body.iter().collect();
        analyzer.visit_stmts(&body_refs, Some(single_stage_extent), &mut local_slices);
    }

    analyzer
        .states
        .into_iter()
        .map(|(name, state)| (name, state != BufInitState::FullyWritten))
        .collect()
}

const WGSL_CONST_OFFSET_ALIGN: usize = 16;

fn align_up_usize(value: usize, align: usize) -> Result<usize> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or_else(|| anyhow::anyhow!("WGSL constant buffer alignment overflow"))
    }
}

fn encode_wgsl_const_words(
    out: &mut Vec<u8>,
    values: &ConstFillValues,
    dtype: LoopDType,
    storage_type: WgslStorageType,
) {
    let push_splat = |buf: &mut Vec<u8>, word: [u8; 4], len: usize| {
        buf.reserve(len.saturating_mul(4));
        for _ in 0..len {
            buf.extend_from_slice(&word);
        }
    };
    match storage_type {
        WgslStorageType::F32 => match values {
            ConstFillValues::Splat { value, len } => push_splat(out, value.to_le_bytes(), *len),
            ConstFillValues::SplatF64 { value, len } => {
                push_splat(out, (*value as f32).to_le_bytes(), *len);
            }
            ConstFillValues::SplatInt { value, len } => {
                push_splat(out, (*value as f32).to_le_bytes(), *len);
            }
            ConstFillValues::Dense(vals) => {
                out.reserve(vals.len().saturating_mul(4));
                for &v in vals.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            ConstFillValues::DenseF64(vals) => {
                out.reserve(vals.len().saturating_mul(4));
                for &v in vals {
                    out.extend_from_slice(&(v as f32).to_le_bytes());
                }
            }
            ConstFillValues::DenseInt(vals) => {
                out.reserve(vals.len().saturating_mul(4));
                for &v in vals {
                    out.extend_from_slice(&(v as f32).to_le_bytes());
                }
            }
        },
        WgslStorageType::I32 => match values {
            ConstFillValues::SplatInt { value, len } => {
                push_splat(out, (*value as i32).to_le_bytes(), *len);
            }
            ConstFillValues::Splat { value, len } => {
                push_splat(out, (*value as i64 as i32).to_le_bytes(), *len);
            }
            ConstFillValues::SplatF64 { value, len } => {
                push_splat(out, (*value as i64 as i32).to_le_bytes(), *len);
            }
            ConstFillValues::DenseInt(vals) => {
                out.reserve(vals.len().saturating_mul(4));
                for &v in vals {
                    out.extend_from_slice(&(v as i32).to_le_bytes());
                }
            }
            ConstFillValues::Dense(vals) => {
                out.reserve(vals.len().saturating_mul(4));
                for &v in vals.iter() {
                    out.extend_from_slice(&(v as i64 as i32).to_le_bytes());
                }
            }
            ConstFillValues::DenseF64(vals) => {
                out.reserve(vals.len().saturating_mul(4));
                for &v in vals {
                    out.extend_from_slice(&(v as i64 as i32).to_le_bytes());
                }
            }
        },
        WgslStorageType::U32 => {
            let is_bool = dtype == LoopDType::Bool;
            let enc_i64 = |v: i64| -> [u8; 4] {
                if is_bool {
                    u32::from(v != 0).to_le_bytes()
                } else {
                    (v.max(0) as u32).to_le_bytes()
                }
            };
            let enc_f32 = |v: f32| -> [u8; 4] {
                if is_bool {
                    u32::from(v != 0.0).to_le_bytes()
                } else {
                    ((v as i64).max(0) as u32).to_le_bytes()
                }
            };
            let enc_f64 = |v: f64| -> [u8; 4] {
                if is_bool {
                    u32::from(v != 0.0).to_le_bytes()
                } else {
                    ((v as i64).max(0) as u32).to_le_bytes()
                }
            };
            match values {
                ConstFillValues::SplatInt { value, len } => {
                    push_splat(out, enc_i64(*value), *len);
                }
                ConstFillValues::Splat { value, len } => push_splat(out, enc_f32(*value), *len),
                ConstFillValues::SplatF64 { value, len } => {
                    push_splat(out, enc_f64(*value), *len);
                }
                ConstFillValues::DenseInt(vals) => {
                    out.reserve(vals.len().saturating_mul(4));
                    for &v in vals {
                        out.extend_from_slice(&enc_i64(v));
                    }
                }
                ConstFillValues::Dense(vals) => {
                    out.reserve(vals.len().saturating_mul(4));
                    for &v in vals.iter() {
                        out.extend_from_slice(&enc_f32(v));
                    }
                }
                ConstFillValues::DenseF64(vals) => {
                    out.reserve(vals.len().saturating_mul(4));
                    for &v in vals {
                        out.extend_from_slice(&enc_f64(v));
                    }
                }
            }
        }
    }
}

fn pack_wgsl_host_consts<'a>(
    host_consts: &'a [crate::codegen::targets::gpu_c::HostConstBuf<'a>],
) -> Result<(Vec<u8>, HashMap<&'a str, WgslConstRef>)> {
    if host_consts.is_empty() {
        return Ok((Vec::new(), HashMap::new()));
    }
    let mut data = Vec::new();
    let mut offsets = HashMap::with_capacity(host_consts.len());
    for hc in host_consts {
        let aligned_off = align_up_usize(data.len(), WGSL_CONST_OFFSET_ALIGN)?;
        if aligned_off > data.len() {
            data.resize(aligned_off, 0u8);
        }
        let storage_type = WgslStorageType::from_loop_dtype(hc.dtype);
        let word_offset = aligned_off / 4;
        offsets.insert(
            hc.name.as_str(),
            WgslConstRef {
                word_offset,
                storage_type,
            },
        );
        if hc.len == 0 {
            data.extend_from_slice(&0u32.to_le_bytes());
        } else {
            encode_wgsl_const_words(&mut data, hc.values, hc.dtype, storage_type);
        }
    }
    let final_len = align_up_usize(data.len().max(4), 4)?;
    if final_len > data.len() {
        data.resize(final_len, 0u8);
    }
    Ok((data, offsets))
}

fn emit_wgsl_with_metadata_from_loop_ir_inner(
    loop_mod: &LoopModule,
    wg_size: u32,
    dense_const_fast_threshold: usize,
) -> Result<WgslCompiledModule> {
    let wg_size = wg_size.max(1);
    let mut out = String::with_capacity(estimate_loop_module_output_capacity(loop_mod));
    let mut kernels = Vec::with_capacity(loop_mod.kernels.len());
    writeln!(
        out,
        "// Auto-generated by CastForge Loop-IR Codegen (Target: WebGPU WGSL)"
    )?;
    for (group_idx, kernel) in loop_mod.kernels.iter().enumerate() {
        let group = u32::try_from(group_idx)
            .map_err(|_| anyhow::anyhow!("WGSL bind group index {group_idx} overflows u32"))?;
        let gpu_plan = crate::codegen::targets::gpu_c::split_gpu_stages_with_options(kernel, true);
        let (const_buffer_data, const_offsets) = pack_wgsl_host_consts(&gpu_plan.host_consts)?;
        let has_consts = !const_buffer_data.is_empty();
        let has_workspaces = gpu_plan.arena_len > 0 || !gpu_plan.non_arena_bufs.is_empty();
        let multi_stage = gpu_plan.stages.len() > 1 || has_workspaces || has_consts;
        let max_out_len = kernel.outputs.iter().map(|(_, l)| *l).max().unwrap_or(1);
        let single_stage_extent = gpu_plan
            .stages
            .first()
            .map(|s| s.extent)
            .unwrap_or(max_out_len)
            .max(1);
        let buffer_zero_init =
            analyze_kernel_buffer_zero_init(kernel, &gpu_plan, multi_stage, single_stage_extent);
        let arena_needs_zero_init = gpu_plan.arena_bufs.is_empty()
            || gpu_plan
                .arena_bufs
                .iter()
                .any(|(name, _, _)| buffer_zero_init.get(name).copied().unwrap_or(true));
        let arena_name = if group_idx == 0 {
            "cf_arena".to_string()
        } else {
            format!("cf_arena_{group_idx}")
        };
        let consts_name = if group_idx == 0 {
            "cf_consts".to_string()
        } else {
            format!("cf_consts_{group_idx}")
        };
        let arena_offsets: HashMap<&str, usize> = gpu_plan
            .arena_bufs
            .iter()
            .map(|(name, _, off)| (name.as_str(), *off))
            .collect();
        let buf_remap = WgslBufferRemap {
            arena: (!arena_offsets.is_empty()).then_some((arena_name.as_str(), &arena_offsets)),
            consts: (!const_offsets.is_empty()).then_some((consts_name.as_str(), &const_offsets)),
        };
        let remap_ref =
            (buf_remap.arena.is_some() || buf_remap.consts.is_some()).then_some(&buf_remap);

        let mut bindings = Vec::with_capacity(
            kernel.params.len()
                + usize::from(has_consts)
                + usize::from(gpu_plan.arena_len > 0)
                + gpu_plan.non_arena_bufs.len()
                + kernel.outputs.len(),
        );
        let mut non_arena_workspaces = Vec::with_capacity(gpu_plan.non_arena_bufs.len());
        let mut binding_idx = 0usize;
        for (param_index, (name, len)) in kernel.params.iter().enumerate() {
            let dt = kernel.buffer_dtype(name);
            let storage_type = WgslStorageType::from_loop_dtype(dt);
            let ty = target_type_name(dt, LoopDialect::Wgsl);
            let binding = u32::try_from(binding_idx)
                .map_err(|_| anyhow::anyhow!("WGSL binding index {binding_idx} overflows u32"))?;
            bindings.push(WgslBindingDesc {
                group,
                binding,
                name: name.clone(),
                kind: WgslBindingKind::Input { param_index },
                storage_type,
                elem_count: *len,
                byte_size: storage_buffer_byte_size(*len, storage_type)?,
                read_only: true,
                needs_zero_init: false,
            });
            writeln!(
                out,
                "@group({group_idx}) @binding({binding_idx}) \
                 var<storage, read> {name}: array<{ty}>;"
            )?;
            binding_idx += 1;
        }
        if has_consts {
            let binding = u32::try_from(binding_idx)
                .map_err(|_| anyhow::anyhow!("WGSL binding index {binding_idx} overflows u32"))?;
            let const_words = const_buffer_data.len() / 4;
            let const_bytes = u64::try_from(const_buffer_data.len())
                .map_err(|_| anyhow::anyhow!("WGSL constant buffer byte size overflows u64"))?;
            bindings.push(WgslBindingDesc {
                group,
                binding,
                name: consts_name.clone(),
                kind: WgslBindingKind::Constants,
                storage_type: WgslStorageType::U32,
                elem_count: const_words,
                byte_size: const_bytes,
                read_only: true,
                needs_zero_init: false,
            });
            writeln!(
                out,
                "@group({group_idx}) @binding({binding_idx}) \
                 var<storage, read> {consts_name}: array<u32>;"
            )?;
            binding_idx += 1;
        }
        if gpu_plan.arena_len > 0 {
            let binding = u32::try_from(binding_idx)
                .map_err(|_| anyhow::anyhow!("WGSL binding index {binding_idx} overflows u32"))?;
            bindings.push(WgslBindingDesc {
                group,
                binding,
                name: arena_name.clone(),
                kind: WgslBindingKind::Arena,
                storage_type: WgslStorageType::F32,
                elem_count: gpu_plan.arena_len,
                byte_size: storage_buffer_byte_size(gpu_plan.arena_len, WgslStorageType::F32)?,
                read_only: false,
                needs_zero_init: arena_needs_zero_init,
            });
            writeln!(
                out,
                "@group({group_idx}) @binding({binding_idx}) \
                 var<storage, read_write> {arena_name}: array<f32>;"
            )?;
            binding_idx += 1;
        }
        for (ws_name, ws_len) in &gpu_plan.non_arena_bufs {
            let dt = kernel.buffer_dtype(ws_name);
            let storage_type = WgslStorageType::from_loop_dtype(dt);
            let ty = target_type_name(dt, LoopDialect::Wgsl);
            let binding = u32::try_from(binding_idx)
                .map_err(|_| anyhow::anyhow!("WGSL binding index {binding_idx} overflows u32"))?;
            let needs_zero_init = buffer_zero_init.get(ws_name).copied().unwrap_or(true);
            non_arena_workspaces.push((ws_name.clone(), *ws_len, storage_type));
            bindings.push(WgslBindingDesc {
                group,
                binding,
                name: ws_name.clone(),
                kind: WgslBindingKind::Workspace,
                storage_type,
                elem_count: *ws_len,
                byte_size: storage_buffer_byte_size(*ws_len, storage_type)?,
                read_only: false,
                needs_zero_init,
            });
            writeln!(
                out,
                "@group({group_idx}) @binding({binding_idx}) \
                 var<storage, read_write> {ws_name}: array<{ty}>;"
            )?;
            binding_idx += 1;
        }
        let mut outputs = Vec::with_capacity(kernel.outputs.len());
        for (out_idx, (out_name, out_len)) in kernel.outputs.iter().enumerate() {
            let out_dt = kernel.buffer_dtype(out_name);
            let output_storage_type = WgslStorageType::from_loop_dtype(out_dt);
            let out_ty = target_type_name(out_dt, LoopDialect::Wgsl);
            let out_binding = u32::try_from(binding_idx)
                .map_err(|_| anyhow::anyhow!("WGSL binding index {binding_idx} overflows u32"))?;
            let byte_size = storage_buffer_byte_size(*out_len, output_storage_type)?;
            let needs_zero_init = buffer_zero_init.get(out_name).copied().unwrap_or(true);
            bindings.push(WgslBindingDesc {
                group,
                binding: out_binding,
                name: out_name.clone(),
                kind: WgslBindingKind::Output {
                    output_index: out_idx,
                },
                storage_type: output_storage_type,
                elem_count: *out_len,
                byte_size,
                read_only: false,
                needs_zero_init,
            });
            outputs.push(WgslOutputDesc {
                name: out_name.clone(),
                elem_count: *out_len,
                storage_type: output_storage_type,
                byte_size,
            });
            writeln!(
                out,
                "@group({group_idx}) @binding({binding_idx}) \
                 var<storage, read_write> {out_name}: array<{out_ty}>;"
            )?;
            binding_idx += 1;
        }
        writeln!(out)?;
        let out_names: Vec<&str> = kernel.outputs.iter().map(|(n, _)| n.as_str()).collect();

        let mut stages = Vec::new();
        if multi_stage {
            for (s_idx, stage) in gpu_plan.stages.iter().enumerate() {
                if let Some(g) = super::gpu_c::find_tiled_gemm(&stage.stmts) {
                    let sh_lhs = format!("cf_sh_lhs_k{group_idx}_s{s_idx}");
                    let sh_rhs = format!("cf_sh_rhs_k{group_idx}_s{s_idx}");
                    super::loop_gemm::emit_wgsl_tiled_gemm_shared_decls(
                        &mut out, g, wg_size, &sh_lhs, &sh_rhs,
                    )?;
                }
            }
            let mut ws_desc: Vec<String> = Vec::new();
            if gpu_plan.arena_len > 0 {
                ws_desc.push(format!("{arena_name}:{}xf32", gpu_plan.arena_len));
            }
            for (n, l) in &gpu_plan.non_arena_bufs {
                ws_desc.push(format!("{n}:{l}x{}", kernel.buffer_dtype(n).ir_name()));
            }
            writeln!(
                out,
                "// Dispatch schedule for {}: workspaces=[{}], workgroup_size={wg_size}",
                kernel.name,
                ws_desc.join(", ")
            )?;
            let total_stages = gpu_plan.stages.len();
            for (s_idx, stage) in gpu_plan.stages.iter().enumerate() {
                let entry_name = if s_idx + 1 >= total_stages {
                    format!("{}_wgsl", kernel.name)
                } else {
                    format!("{}_stage_{s_idx}_wgsl", kernel.name)
                };
                let tiled_gemm = super::gpu_c::find_tiled_gemm(&stage.stmts);
                let workgroups_x = if let Some(g) = tiled_gemm {
                    super::loop_gemm::gpu_gemm_workgroups_x(g, wg_size, LoopDialect::Wgsl)?
                } else {
                    compute_workgroups_x(stage.extent, wg_size)?
                };
                stages.push(WgslStageDispatch {
                    entry_point: entry_name.clone(),
                    extent: stage.extent.max(1),
                    workgroups_x,
                });
                writeln!(out, "@compute @workgroup_size({wg_size})")?;
                if tiled_gemm.is_some() {
                    writeln!(
                        out,
                        "fn {entry_name}(@builtin(workgroup_id) wgid: vec3<u32>, \
                         @builtin(local_invocation_id) lid: vec3<u32>) {{"
                    )?;
                } else {
                    writeln!(
                        out,
                        "fn {entry_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{"
                    )?;
                }
                for c in &stage.comments {
                    let safe = crate::codegen::sanitize_comment(c);
                    writeln!(out, "    // {safe}")?;
                }
                for stmt in &stage.stmts {
                    if let LoopStmt::TiledGemm(g) = stmt {
                        let sh_lhs = format!("cf_sh_lhs_k{group_idx}_s{s_idx}");
                        let sh_rhs = format!("cf_sh_rhs_k{group_idx}_s{s_idx}");
                        super::loop_gemm::emit_wgsl_tiled_gemm(
                            &mut out,
                            g,
                            wg_size,
                            &sh_lhs,
                            &sh_rhs,
                            1,
                            &kernel.buffer_dtypes,
                            remap_ref,
                        )?;
                    } else {
                        emit_wgsl_loop_stmt_with_threshold(
                            stmt,
                            &out_names,
                            1,
                            true,
                            &kernel.buffer_dtypes,
                            remap_ref,
                            dense_const_fast_threshold,
                            &mut out,
                        )?;
                    }
                }
                writeln!(out, "}}")?;
            }
        } else {
            let tiled_gemm = super::gpu_c::find_tiled_gemm_in_slice(&kernel.body);
            if let Some(g) = tiled_gemm {
                let sh_lhs = format!("cf_sh_lhs_k{group_idx}_s0");
                let sh_rhs = format!("cf_sh_rhs_k{group_idx}_s0");
                super::loop_gemm::emit_wgsl_tiled_gemm_shared_decls(
                    &mut out, g, wg_size, &sh_lhs, &sh_rhs,
                )?;
            }
            let entry_name = format!("{}_wgsl", kernel.name);
            let extent = single_stage_extent;
            let workgroups_x = if let Some(g) = tiled_gemm {
                super::loop_gemm::gpu_gemm_workgroups_x(g, wg_size, LoopDialect::Wgsl)?
            } else {
                compute_workgroups_x(extent, wg_size)?
            };
            stages.push(WgslStageDispatch {
                entry_point: entry_name.clone(),
                extent,
                workgroups_x,
            });
            writeln!(out, "@compute @workgroup_size({wg_size})")?;
            if tiled_gemm.is_some() {
                writeln!(
                    out,
                    "fn {entry_name}(@builtin(workgroup_id) wgid: vec3<u32>, \
                     @builtin(local_invocation_id) lid: vec3<u32>) {{"
                )?;
            } else {
                writeln!(
                    out,
                    "fn {entry_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{"
                )?;
            }
            for stmt in &kernel.body {
                if let LoopStmt::TiledGemm(g) = stmt {
                    let sh_lhs = format!("cf_sh_lhs_k{group_idx}_s0");
                    let sh_rhs = format!("cf_sh_rhs_k{group_idx}_s0");
                    super::loop_gemm::emit_wgsl_tiled_gemm(
                        &mut out,
                        g,
                        wg_size,
                        &sh_lhs,
                        &sh_rhs,
                        1,
                        &kernel.buffer_dtypes,
                        remap_ref,
                    )?;
                } else {
                    emit_wgsl_loop_stmt_with_threshold(
                        stmt,
                        &out_names,
                        1,
                        true,
                        &kernel.buffer_dtypes,
                        remap_ref,
                        dense_const_fast_threshold,
                        &mut out,
                    )?;
                }
            }
            writeln!(out, "}}")?;
        }

        kernels.push(WgslKernelDispatchPlan {
            kernel_name: kernel.name.clone(),
            group,
            workgroup_size: wg_size,
            bindings,
            arena_elems: gpu_plan.arena_len,
            non_arena_workspaces,
            const_buffer_data,
            outputs,
            stages,
        });
    }
    Ok(WgslCompiledModule {
        shader_source: out,
        kernels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinaryLoopOp, parse_mlir};
    use indexmap::IndexMap;

    const SINGLE_STAGE_MLIR: &str = r#"
module @single_stage {
  func.func @forward(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.add %a, %b : tensor<8xf32>
    func.return %c : tensor<8xf32>
  }
}
"#;

    const MULTI_STAGE_MLIR: &str = r#"
module @multi_stage {
  func.func @forward(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>, %b: tensor<4x4xf32>)
      -> tensor<4x4xf32> {
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %sum = stablehlo.add %mm, %b : tensor<4x4xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<4x4xf32>
    %relu = stablehlo.maximum %sum, %zero : tensor<4x4xf32>
    %scaled = stablehlo.multiply %relu, %b : tensor<4x4xf32>
    func.return %scaled : tensor<4x4xf32>
  }
}
"#;

    fn make_loop_module(kernel: LoopKernel) -> LoopModule {
        LoopModule {
            name: kernel.name.clone(),
            kernels: vec![kernel],
        }
    }

    #[test]
    fn dense_overwrite_kernels_mark_needs_zero_init_false() {
        let single_mod = parse_mlir(SINGLE_STAGE_MLIR).expect("parse single-stage MLIR");
        let single = emit_wgsl_module_with_metadata(&single_mod, &TargetConfig::default())
            .expect("emit single-stage WGSL");
        let single_plan = &single.kernels[0];
        assert!(
            single_plan.bindings.iter().all(|b| !b.needs_zero_init),
            "expected all bindings in dense single-stage kernel to skip zero init: {:?}",
            single_plan.bindings
        );

        let multi_mod = parse_mlir(MULTI_STAGE_MLIR).expect("parse multi-stage MLIR");
        let multi = emit_wgsl_module_with_metadata(&multi_mod, &TargetConfig::default())
            .expect("emit multi-stage WGSL");
        let multi_plan = &multi.kernels[0];
        assert!(multi_plan.stages.len() >= 2);
        assert!(
            multi_plan.bindings.iter().all(|b| !b.needs_zero_init),
            "expected all bindings in dense multi-stage kernel to skip zero init: {:?}",
            multi_plan.bindings
        );

        // Transposed 2D overwrite: out[j * 3 + i] = x[i * 4 + j] covers 0..12.
        let transpose_kernel = LoopKernel {
            name: "transpose".to_string(),
            params: vec![("x".to_string(), 12)],
            outputs: vec![("out".to_string(), 12)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 3,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![LoopStmt::For {
                    var: "j".to_string(),
                    lower: 0,
                    upper: 4,
                    step: 1,
                    parallel: false,
                    vectorized: false,
                    unroll: 1,
                    body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("j") * IndexExpr::u(3) + IndexExpr::var("i"),
                        expr: LoopExpr::load(
                            "x",
                            IndexExpr::var("i") * IndexExpr::u(4) + IndexExpr::var("j"),
                        ),
                    }],
                }],
            }],
        };
        let transpose_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(transpose_kernel), 64)
                .expect("emit transpose WGSL");
        let out_binding = transpose_compiled.kernels[0]
            .bindings
            .iter()
            .find(|b| matches!(b.kind, WgslBindingKind::Output { .. }))
            .expect("output binding");
        assert!(!out_binding.needs_zero_init);

        // Full ConstFill also proves full overwrite.
        let fill_kernel = LoopKernel {
            name: "const_fill".to_string(),
            params: vec![],
            outputs: vec![("out".to_string(), 8)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::ConstFill {
                dst: "out".to_string(),
                values: ConstFillValues::Splat { value: 3.5, len: 8 },
            }],
        };
        let fill_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(fill_kernel), 64)
                .expect("emit const_fill WGSL");
        assert!(!fill_compiled.kernels[0].bindings[0].needs_zero_init);
    }

    #[test]
    fn partial_conditional_and_read_before_write_mark_needs_zero_init_true() {
        // 1. Partial loop writes only 2 of 4 elements.
        let partial_kernel = LoopKernel {
            name: "partial".to_string(),
            params: vec![("x".to_string(), 4)],
            outputs: vec![("out".to_string(), 4)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 2,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![LoopStmt::Assign {
                    dst: "out".to_string(),
                    index: IndexExpr::var("i"),
                    expr: LoopExpr::load("x", IndexExpr::var("i")),
                }],
            }],
        };
        let partial_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(partial_kernel), 64)
                .expect("emit partial WGSL");
        assert!(partial_compiled.kernels[0].bindings[1].needs_zero_init);

        // 2. Conditional write without covering else branch.
        let cond_kernel = LoopKernel {
            name: "cond_partial".to_string(),
            params: vec![("x".to_string(), 4)],
            outputs: vec![("out".to_string(), 4)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 4,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![LoopStmt::If {
                    cond: LoopCond::non_zero(LoopExpr::load("x", IndexExpr::var("i"))),
                    then_body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::load("x", IndexExpr::var("i")),
                    }],
                    else_body: vec![],
                }],
            }],
        };
        let cond_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(cond_kernel), 64)
                .expect("emit conditional WGSL");
        assert!(cond_compiled.kernels[0].bindings[1].needs_zero_init);

        // 3. Conditional write WITH covering else branch proves full overwrite.
        let cond_full_kernel = LoopKernel {
            name: "cond_full".to_string(),
            params: vec![("x".to_string(), 4)],
            outputs: vec![("out".to_string(), 4)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 4,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![LoopStmt::If {
                    cond: LoopCond::non_zero(LoopExpr::load("x", IndexExpr::var("i"))),
                    then_body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::load("x", IndexExpr::var("i")),
                    }],
                    else_body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::f32(0.0),
                    }],
                }],
            }],
        };
        let cond_full_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(cond_full_kernel), 64)
                .expect("emit full conditional WGSL");
        assert!(!cond_full_compiled.kernels[0].bindings[1].needs_zero_init);

        // 4. Read-before-write accumulation must keep needs_zero_init = true.
        let rmw_kernel = LoopKernel {
            name: "rmw".to_string(),
            params: vec![("x".to_string(), 4)],
            outputs: vec![("out".to_string(), 4)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 4,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![LoopStmt::Assign {
                    dst: "out".to_string(),
                    index: IndexExpr::var("i"),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::load("out", IndexExpr::var("i")),
                        LoopExpr::load("x", IndexExpr::var("i")),
                    ),
                }],
            }],
        };
        let rmw_compiled = emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(rmw_kernel), 64)
            .expect("emit rmw WGSL");
        assert!(rmw_compiled.kernels[0].bindings[1].needs_zero_init);

        // 5. Zero-sized output (padded to 4 bytes) defaults to needs_zero_init = true.
        let zero_kernel = LoopKernel {
            name: "zero_out".to_string(),
            params: vec![],
            outputs: vec![("out".to_string(), 0)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![],
        };
        let zero_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(zero_kernel), 64)
                .expect("emit zero-sized WGSL");
        assert!(zero_compiled.kernels[0].bindings[0].needs_zero_init);
    }

    #[test]
    fn shadowed_loop_variable_marks_needs_zero_init_true() {
        // 1. Nested loop shadowing outer variable `i` with partial inner write.
        let shadowed_write_kernel = LoopKernel {
            name: "shadowed_write".to_string(),
            params: vec![("x".to_string(), 4)],
            outputs: vec![("out".to_string(), 4)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 4,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![LoopStmt::For {
                    var: "i".to_string(),
                    lower: 0,
                    upper: 2,
                    step: 1,
                    parallel: false,
                    vectorized: false,
                    unroll: 1,
                    body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::load("x", IndexExpr::var("i")),
                    }],
                }],
            }],
        };
        let shadowed_write_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(shadowed_write_kernel), 64)
                .expect("emit shadowed write WGSL");
        assert!(shadowed_write_compiled.kernels[0].bindings[1].needs_zero_init);

        // 2. Outer loop writes `out[i]`, then shadowed inner loop reads `out[i]`.
        let shadowed_read_kernel = LoopKernel {
            name: "shadowed_read".to_string(),
            params: vec![("x".to_string(), 4)],
            outputs: vec![("out".to_string(), 4)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::For {
                var: "i".to_string(),
                lower: 0,
                upper: 4,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 1,
                body: vec![
                    LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::load("x", IndexExpr::var("i")),
                    },
                    LoopStmt::For {
                        var: "i".to_string(),
                        lower: 0,
                        upper: 2,
                        step: 1,
                        parallel: false,
                        vectorized: false,
                        unroll: 1,
                        body: vec![LoopStmt::Assign {
                            dst: "out".to_string(),
                            index: IndexExpr::var("i"),
                            expr: LoopExpr::binary(
                                BinaryLoopOp::Add,
                                LoopExpr::load("out", IndexExpr::var("i")),
                                LoopExpr::f32(1.0),
                            ),
                        }],
                    },
                ],
            }],
        };
        let shadowed_read_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(shadowed_read_kernel), 64)
                .expect("emit shadowed read WGSL");
        assert!(shadowed_read_compiled.kernels[0].bindings[1].needs_zero_init);

        // 3. Outer `i in 0..4` with inner shadowed `i in 0..8` reading `out[i]` after
        // writing only `out[0..4]`, followed by a full top-level overwrite of `out[0..8]`.
        let shadowed_wider_kernel = LoopKernel {
            name: "shadowed_wider".to_string(),
            params: vec![("x".to_string(), 8)],
            outputs: vec![("out".to_string(), 8)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![
                LoopStmt::For {
                    var: "i".to_string(),
                    lower: 0,
                    upper: 4,
                    step: 1,
                    parallel: true,
                    vectorized: false,
                    unroll: 1,
                    body: vec![LoopStmt::For {
                        var: "i".to_string(),
                        lower: 0,
                        upper: 8,
                        step: 1,
                        parallel: false,
                        vectorized: false,
                        unroll: 1,
                        body: vec![
                            LoopStmt::For {
                                var: "j".to_string(),
                                lower: 0,
                                upper: 4,
                                step: 1,
                                parallel: false,
                                vectorized: false,
                                unroll: 1,
                                body: vec![LoopStmt::Assign {
                                    dst: "out".to_string(),
                                    index: IndexExpr::var("j"),
                                    expr: LoopExpr::f32(1.0),
                                }],
                            },
                            LoopStmt::Assign {
                                dst: "out".to_string(),
                                index: IndexExpr::c(0),
                                expr: LoopExpr::load("out", IndexExpr::var("i")),
                            },
                        ],
                    }],
                },
                LoopStmt::For {
                    var: "k".to_string(),
                    lower: 0,
                    upper: 8,
                    step: 1,
                    parallel: true,
                    vectorized: false,
                    unroll: 1,
                    body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("k"),
                        expr: LoopExpr::f32(2.0),
                    }],
                },
            ],
        };
        let shadowed_wider_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(shadowed_wider_kernel), 64)
                .expect("emit shadowed wider WGSL");
        assert!(shadowed_wider_compiled.kernels[0].bindings[1].needs_zero_init);
    }

    #[test]
    fn hoisted_constants_pack_aligned_bytes_and_omit_when_empty() {
        // 1. Kernel without constants omits Constants binding and leaves const_buffer_data empty.
        let no_const_mod = parse_mlir(SINGLE_STAGE_MLIR).expect("parse single-stage MLIR");
        let no_const = emit_wgsl_module_with_metadata(&no_const_mod, &TargetConfig::default())
            .expect("emit no-const WGSL");
        let no_const_plan = &no_const.kernels[0];
        assert!(no_const_plan.const_buffer_data.is_empty());
        assert!(
            no_const_plan
                .bindings
                .iter()
                .all(|b| b.kind != WgslBindingKind::Constants)
        );
        assert!(!no_const.shader_source.contains("cf_consts"));

        // 2. Kernel with mixed f32, i32, u32, and bool constants hoists all into one aligned
        //    read-only cf_consts binding and dispatches only the compute stage.
        let mut dtypes = IndexMap::new();
        dtypes.insert("c_f32".to_string(), LoopDType::F32);
        dtypes.insert("c_i32".to_string(), LoopDType::I32);
        dtypes.insert("c_u32".to_string(), LoopDType::U32);
        dtypes.insert("c_bool".to_string(), LoopDType::Bool);
        dtypes.insert("out".to_string(), LoopDType::F32);
        let kernel = LoopKernel {
            name: "mixed_consts".to_string(),
            params: vec![],
            outputs: vec![("out".to_string(), 3)],
            is_private: false,
            buffer_dtypes: dtypes,
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![
                LoopStmt::Alloc {
                    name: "c_f32".to_string(),
                    len: 3,
                },
                LoopStmt::ConstFill {
                    dst: "c_f32".to_string(),
                    values: ConstFillValues::Dense(std::sync::Arc::from([1.5_f32, -2.25, 3.0])),
                },
                LoopStmt::Alloc {
                    name: "c_i32".to_string(),
                    len: 3,
                },
                LoopStmt::ConstFill {
                    dst: "c_i32".to_string(),
                    values: ConstFillValues::DenseInt(vec![-7, 0, 42]),
                },
                LoopStmt::Alloc {
                    name: "c_u32".to_string(),
                    len: 3,
                },
                LoopStmt::ConstFill {
                    dst: "c_u32".to_string(),
                    values: ConstFillValues::SplatInt { value: 9, len: 3 },
                },
                LoopStmt::Alloc {
                    name: "c_bool".to_string(),
                    len: 3,
                },
                LoopStmt::ConstFill {
                    dst: "c_bool".to_string(),
                    values: ConstFillValues::DenseInt(vec![0, 5, -1]),
                },
                LoopStmt::For {
                    var: "i".to_string(),
                    lower: 0,
                    upper: 3,
                    step: 1,
                    parallel: true,
                    vectorized: false,
                    unroll: 1,
                    body: vec![LoopStmt::Assign {
                        dst: "out".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::binary(
                            BinaryLoopOp::Add,
                            LoopExpr::binary(
                                BinaryLoopOp::Add,
                                LoopExpr::load("c_f32", IndexExpr::var("i")),
                                LoopExpr::load("c_i32", IndexExpr::var("i")),
                            ),
                            LoopExpr::binary(
                                BinaryLoopOp::Add,
                                LoopExpr::load("c_u32", IndexExpr::var("i")),
                                LoopExpr::load("c_bool", IndexExpr::var("i")),
                            ),
                        ),
                    }],
                },
            ],
        };
        let compiled = emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(kernel), 64)
            .expect("emit mixed-const WGSL");
        let plan = &compiled.kernels[0];
        assert_eq!(
            plan.stages.len(),
            1,
            "hoisted constants must not create extra compute stages"
        );
        let const_binding = plan
            .bindings
            .iter()
            .find(|b| b.kind == WgslBindingKind::Constants)
            .expect("Constants binding present");
        assert!(const_binding.read_only);
        assert!(!const_binding.needs_zero_init);
        assert_eq!(const_binding.storage_type, WgslStorageType::U32);
        assert_eq!(const_binding.byte_size, plan.const_buffer_data.len() as u64);
        assert_eq!(plan.const_buffer_data.len() % 4, 0);

        // Each 3-element (12-byte) constant is padded to a 16-byte boundary (4 u32 words):
        // c_f32 @ word 0, c_i32 @ word 4, c_u32 @ word 8, c_bool @ word 12.
        let words: Vec<u32> = plan
            .const_buffer_data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(f32::from_bits(words[0]), 1.5_f32);
        assert_eq!(f32::from_bits(words[1]), -2.25_f32);
        assert_eq!(f32::from_bits(words[2]), 3.0_f32);
        assert_eq!(words[4] as i32, -7);
        assert_eq!(words[5] as i32, 0);
        assert_eq!(words[6] as i32, 42);
        assert_eq!(words[8], 9);
        assert_eq!(words[9], 9);
        assert_eq!(words[10], 9);
        assert_eq!(words[12], 0);
        assert_eq!(words[13], 1);
        assert_eq!(words[14], 1);

        assert!(
            compiled
                .shader_source
                .contains("var<storage, read> cf_consts: array<u32>;")
        );
        assert!(
            compiled
                .shader_source
                .contains("bitcast<f32>(cf_consts[i])")
        );
        assert!(
            compiled
                .shader_source
                .contains("bitcast<i32>(cf_consts[4u + (i)])")
        );
        assert!(compiled.shader_source.contains("cf_consts[8u + (i)]"));
        assert!(compiled.shader_source.contains("cf_consts[12u + (i)]"));
        assert!(!compiled.shader_source.contains("var _cf_data"));
    }

    #[test]
    fn unhoisted_const_fill_uses_gid_bounds_without_quadratic_loops() {
        // Output-targeted ConstFill cannot be hoisted and must be gid.x-guarded for both dense
        // (>1024 elements across multiple chunks) and splat constants.
        let dense_vals: Vec<f32> = (0..1500).map(|i| i as f32 * 0.25).collect();
        let dense_kernel = LoopKernel {
            name: "const_out_dense".to_string(),
            params: vec![],
            outputs: vec![("out".to_string(), 1500)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::ConstFill {
                dst: "out".to_string(),
                values: ConstFillValues::Dense(std::sync::Arc::from(dense_vals)),
            }],
        };
        let dense_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(dense_kernel), 64)
                .expect("emit unhoisted dense WGSL");
        assert!(dense_compiled.kernels[0].const_buffer_data.is_empty());
        assert_eq!(dense_compiled.kernels[0].stages[0].extent, 1500);
        assert!(
            dense_compiled
                .shader_source
                .contains("if (gid.x < 1024u) {")
        );
        assert!(
            dense_compiled
                .shader_source
                .contains("out[gid.x] = _cf_data[gid.x];")
        );
        assert!(
            dense_compiled
                .shader_source
                .contains("if (gid.x >= 1024u && gid.x < 1500u) {")
        );
        assert!(
            dense_compiled
                .shader_source
                .contains("out[gid.x] = _cf_data[gid.x - 1024u];")
        );
        assert!(!dense_compiled.shader_source.contains("for (var _ci"));

        let splat_kernel = LoopKernel {
            name: "const_out_splat".to_string(),
            params: vec![],
            outputs: vec![("out".to_string(), 16)],
            is_private: false,
            buffer_dtypes: IndexMap::new(),
            arena_len: 0,
            arena_offsets: IndexMap::new(),
            body: vec![LoopStmt::ConstFill {
                dst: "out".to_string(),
                values: ConstFillValues::Splat {
                    value: 3.5,
                    len: 16,
                },
            }],
        };
        let splat_compiled =
            emit_wgsl_with_metadata_from_loop_ir(&make_loop_module(splat_kernel), 64)
                .expect("emit unhoisted splat WGSL");
        assert!(
            splat_compiled
                .shader_source
                .contains("if (gid.x < 16u) { out[gid.x] = 3.5; }")
        );
        assert!(!splat_compiled.shader_source.contains("for (var _ci"));
    }
}
