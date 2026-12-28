//! Pluggable Multi-Architecture Codegen Backend Trait ([`CodegenBackend`]) and Dynamic Target
//! Registry ([`BackendRegistry`]).
//!
//! Adding a new codegen target to CastForge only requires implementing
//! [`CodegenBackend::emit_from_loop_ir`] over the 4 statements of [`LoopModule`] (`Comment`,
//! `Alloc`, `For`, `Assign`) and registering the struct with [`BackendRegistry::register`].

use crate::codegen::targets::{
    emit_c_module_with_config, emit_cuda_from_loop_ir, emit_cuda_module_with_config,
    emit_hip_from_loop_ir, emit_hip_module_with_config, emit_msl_from_loop_ir_with_config,
    emit_msl_module_with_config, emit_opencl_from_loop_ir_with_config,
    emit_opencl_module_with_config, emit_rust_module_with_config,
};
pub use crate::codegen::targets::{emit_wgsl_module, emit_wgsl_module_with_config};
use crate::codegen::{LoopModule, LoopStmt, TargetConfig, try_lower_to_loop_ir};
use crate::ir::{Module, Payload, Translator};
use anyhow::{Result, anyhow};
use std::collections::HashMap;

/// Trait for pluggable target code generators in CastForge.
///
/// Backends that operate on the lowered [`LoopModule`] (Progressive Loop IR) only need to
/// implement [`CodegenBackend::emit_from_loop_ir`]; [`CodegenBackend::emit_module`] automatically
/// lowers [`Module`] to [`LoopModule`] via [`try_lower_to_loop_ir`] by default.
pub trait CodegenBackend: Send + Sync {
    /// Canonical lowercase target identifier (e.g. `"rust"`, `"c"`, `"wgsl"`, `"cuda"`, `"msl"`,
    /// `"hip"`, `"opencl"`).
    fn name(&self) -> &'static str;

    /// Standard source file extension (e.g. `"rs"`, `"c"`, `"wgsl"`, `"cu"`, `"metal"`,
    /// `"hip.cpp"`, `"cl"`).
    fn file_extension(&self) -> &'static str;

    /// Human-readable description of the target architecture and runtime.
    fn description(&self) -> &'static str;

    /// Emits target source code from a lowered [`LoopModule`] and [`TargetConfig`].
    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String>;

    /// Returns `true` when this backend lowers `module` through [`LoopModule`] during
    /// [`CodegenBackend::emit_module`], allowing [`BackendRegistry::generate_multi`] to share a
    /// single [`try_lower_to_loop_ir`] invocation across backends.
    fn uses_loop_ir_for_module(&self, _module: &Module) -> bool {
        true
    }

    /// Emits target source code from a Tensor-level [`Module`] and [`TargetConfig`].
    ///
    /// By default, lowers `module` to [`LoopModule`] and delegates to
    /// [`CodegenBackend::emit_from_loop_ir`].
    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        let loop_mod = try_lower_to_loop_ir(module, config)?;
        self.emit_from_loop_ir(&loop_mod, config)
    }
}

/// Standalone Rust Backend (`rust`, `.rs`).
#[derive(Debug, Default)]
pub struct RustBackend;

impl CodegenBackend for RustBackend {
    fn name(&self) -> &'static str {
        "rust"
    }

    fn file_extension(&self) -> &'static str {
        "rs"
    }

    fn description(&self) -> &'static str {
        "Standalone Rust (Scalar / AVX2 / AVX-512 / NEON / SVE / RVV / WASM SIMD128)"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        crate::codegen::targets::emit_rust_from_loop_ir_with_threshold(
            loop_mod,
            config.dense_const_fast_threshold,
        )
    }

    fn uses_loop_ir_for_module(&self, _module: &Module) -> bool {
        false
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_rust_module_with_config(module, config)
    }
}

/// Portable C99 Backend (`c`, `.c`).
#[derive(Debug, Default)]
pub struct C99Backend;

impl CodegenBackend for C99Backend {
    fn name(&self) -> &'static str {
        "c"
    }

    fn file_extension(&self) -> &'static str {
        "c"
    }

    fn description(&self) -> &'static str {
        "Portable C99 with OpenMP & multi-arch SIMD intrinsics (AVX2/AVX-512/NEON/SVE/RVV/WASM)"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        crate::codegen::targets::emit_c_from_loop_ir_with_threshold(
            loop_mod,
            config.dense_const_fast_threshold,
        )
    }

    fn uses_loop_ir_for_module(&self, _module: &Module) -> bool {
        false
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_c_module_with_config(module, config)
    }
}

/// WebGPU WGSL Compute Shader Backend (`wgsl`, `.wgsl`).
#[derive(Debug, Default)]
pub struct WgslBackend;

impl CodegenBackend for WgslBackend {
    fn name(&self) -> &'static str {
        "wgsl"
    }

    fn file_extension(&self) -> &'static str {
        "wgsl"
    }

    fn description(&self) -> &'static str {
        "[experimental] WebGPU WGSL compute shaders with workgroup shared memory tiling"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        crate::codegen::targets::wgsl::emit_wgsl_from_loop_ir_with_config(loop_mod, config)
    }

    fn uses_loop_ir_for_module(&self, module: &Module) -> bool {
        let funcs = module.functions();
        let has_calls = module.ops.values().any(|op| op.is_op("func", "call"));
        crate::codegen::module_has_native_non_f32_signature(module)
            || (funcs.len() == 1 && !has_calls)
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_wgsl_module_with_config(module, config)
    }
}

/// NVIDIA CUDA C++ Backend (`cuda`, `.cu`).
#[derive(Debug, Default)]
pub struct CudaBackend;

impl CodegenBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn file_extension(&self) -> &'static str {
        "cu"
    }

    fn description(&self) -> &'static str {
        "[experimental] NVIDIA CUDA C++ (__global__ kernels + host launch wrapper)"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        emit_cuda_from_loop_ir(loop_mod, config)
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_cuda_module_with_config(module, config)
    }
}

/// Apple Metal Shading Language Backend (`msl`, `.metal`).
#[derive(Debug, Default)]
pub struct MslBackend;

impl CodegenBackend for MslBackend {
    fn name(&self) -> &'static str {
        "msl"
    }

    fn file_extension(&self) -> &'static str {
        "metal"
    }

    fn description(&self) -> &'static str {
        "[experimental] Apple Silicon Metal Shading Language (MSL) compute kernels"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        emit_msl_from_loop_ir_with_config(loop_mod, config)
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_msl_module_with_config(module, config)
    }
}

/// AMD ROCm HIP Backend (`hip`, `.hip.cpp`), implemented directly over [`LoopModule`].
#[derive(Debug, Default)]
pub struct HipBackend;

impl CodegenBackend for HipBackend {
    fn name(&self) -> &'static str {
        "hip"
    }

    fn file_extension(&self) -> &'static str {
        "hip.cpp"
    }

    fn description(&self) -> &'static str {
        "[experimental] AMD ROCm HIP C++ (__global__ kernels + hipLaunchKernelGGL host wrapper)"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        emit_hip_from_loop_ir(loop_mod, config)
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_hip_module_with_config(module, config)
    }
}

/// Khronos OpenCL C Backend (`opencl`, `.cl`), implemented directly over [`LoopModule`].
#[derive(Debug, Default)]
pub struct OpenClBackend;

impl CodegenBackend for OpenClBackend {
    fn name(&self) -> &'static str {
        "opencl"
    }

    fn file_extension(&self) -> &'static str {
        "cl"
    }

    fn description(&self) -> &'static str {
        "[experimental] Portable Khronos OpenCL C (__kernel compute kernels)"
    }

    fn emit_from_loop_ir(&self, loop_mod: &LoopModule, config: &TargetConfig) -> Result<String> {
        emit_opencl_from_loop_ir_with_config(loop_mod, config)
    }

    fn emit_module(&self, module: &Module, config: &TargetConfig) -> Result<String> {
        emit_opencl_module_with_config(module, config)
    }
}

/// Helper used by [`LoopModule`]-based backends (`HipBackend`, `OpenClBackend`, and custom user
/// backends) to emit C-family GPU kernel statements from [`LoopStmt`].
pub fn emit_c_like_loop_stmt(
    out: &mut String,
    stmt: &LoopStmt,
    ret_name: &str,
    thread_var: &str,
    indent: usize,
    map_outer_for_to_thread: bool,
) -> Result<()> {
    let empty_dtypes = indexmap::IndexMap::new();
    crate::codegen::targets::loop_emit::emit_c_family_loop_stmt(
        out,
        stmt,
        ret_name,
        crate::codegen::targets::loop_emit::LoopDialect::OpenCl,
        thread_var,
        indent,
        map_outer_for_to_thread,
        false,
        &empty_dtypes,
        None,
    )
}

/// Dynamic Registry of [`CodegenBackend`] targets (`rust`, `c`, `wgsl`, `cuda`, `msl`, `hip`,
/// `opencl`, plus any user-registered custom backend).
pub struct BackendRegistry {
    order: Vec<&'static str>,
    backends: HashMap<&'static str, Box<dyn CodegenBackend>>,
}

impl Default for BackendRegistry {
    fn default() -> Self {
        Self::with_builtin_backends()
    }
}

impl BackendRegistry {
    /// Creates an empty [`BackendRegistry`].
    pub fn new() -> Self {
        Self {
            order: Vec::new(),
            backends: HashMap::new(),
        }
    }

    /// Creates a [`BackendRegistry`] pre-populated with all 7 built-in multi-arch backends.
    pub fn with_builtin_backends() -> Self {
        let mut reg = Self::new();
        reg.register(Box::new(RustBackend));
        reg.register(Box::new(C99Backend));
        reg.register(Box::new(WgslBackend));
        reg.register(Box::new(CudaBackend));
        reg.register(Box::new(MslBackend));
        reg.register(Box::new(HipBackend));
        reg.register(Box::new(OpenClBackend));
        reg
    }

    /// Registers a new [`CodegenBackend`] implementation.
    pub fn register(&mut self, backend: Box<dyn CodegenBackend>) {
        let name = backend.name();
        if !self.order.contains(&name) {
            self.order.push(name);
        }
        self.backends.insert(name, backend);
    }

    /// Looks up a registered [`CodegenBackend`] by name (case-insensitive, supporting aliases
    /// such as `"c99"`, `"metal"`, `"rocm"`, `"cl"`).
    pub fn get(&self, name: &str) -> Option<&dyn CodegenBackend> {
        let key = match name.trim().to_ascii_lowercase().as_str() {
            "rs" | "rust" => "rust",
            "c" | "c99" => "c",
            "wgsl" | "webgpu" => "wgsl",
            "cuda" | "cu" | "nvptx" => "cuda",
            "msl" | "metal" => "msl",
            "hip" | "rocm" => "hip",
            "opencl" | "cl" => "opencl",
            other => return self.backends.get(other).map(|b| b.as_ref()),
        };
        self.backends.get(key).map(|b| b.as_ref())
    }

    /// Generates target code for `target_name` using the registered [`CodegenBackend`].
    pub fn generate(
        &self,
        target_name: &str,
        module: &Module,
        config: &TargetConfig,
    ) -> Result<String> {
        let backend = self.get(target_name).ok_or_else(|| {
            anyhow!(
                "Unknown codegen target `{target_name}`. Available targets: {}",
                self.order.join(", ")
            )
        })?;
        backend.emit_module(module, config)
    }

    /// Generates target code for multiple `target_names` from `module`, running
    /// [`try_lower_to_loop_ir`] at most once and reusing the lowered [`LoopModule`] across
    /// CUDA, HIP, MSL, OpenCL, WGSL, and any custom Loop-IR backends.
    pub fn generate_multi(
        &self,
        target_names: &[&str],
        module: &Module,
        config: &TargetConfig,
    ) -> Result<Vec<(&'static str, String)>> {
        let mut resolved: Vec<&dyn CodegenBackend> = Vec::with_capacity(target_names.len());
        for &target_name in target_names {
            let backend = self.get(target_name).ok_or_else(|| {
                anyhow!(
                    "Unknown codegen target `{target_name}`. Available targets: {}",
                    self.order.join(", ")
                )
            })?;
            resolved.push(backend);
        }

        let effective_cfg = config.with_module_attributes(module);
        let any_loop_ir = resolved.iter().any(|b| b.uses_loop_ir_for_module(module));
        let shared_loop_mod = any_loop_ir.then(|| try_lower_to_loop_ir(module, &effective_cfg));
        let has_non_f32_sig = crate::codegen::module_has_native_non_f32_signature(module);

        let emit_one = |backend: &dyn CodegenBackend| -> Result<(&'static str, String)> {
            let code = if backend.uses_loop_ir_for_module(module) {
                match shared_loop_mod.as_ref() {
                    Some(Ok(loop_mod)) => backend.emit_from_loop_ir(loop_mod, &effective_cfg)?,
                    Some(Err(_)) if backend.name() == "wgsl" && !has_non_f32_sig => {
                        backend.emit_module(module, config)?
                    }
                    Some(Err(err)) => return Err(anyhow!("{err}")),
                    None => backend.emit_module(module, config)?,
                }
            } else {
                backend.emit_module(module, config)?
            };
            Ok((backend.name(), code))
        };

        if resolved.len() <= 1 {
            let mut results = Vec::with_capacity(resolved.len());
            for backend in resolved {
                results.push(emit_one(backend)?);
            }
            return Ok(results);
        }

        std::thread::scope(|scope| {
            let handles: Vec<_> = resolved
                .into_iter()
                .map(|backend| scope.spawn(move || emit_one(backend)))
                .collect();
            let mut results = Vec::with_capacity(handles.len());
            for handle in handles {
                let res = handle
                    .join()
                    .map_err(|_| anyhow!("Codegen worker thread panicked"))??;
                results.push(res);
            }
            Ok(results)
        })
    }

    /// Generates target code for `target_name` with structural subgraph hash caching via
    /// [`CompilationCache`], returning `(source_code, was_cache_hit)`.
    pub fn generate_cached(
        &self,
        target_name: &str,
        module: &Module,
        config: &TargetConfig,
        cache: &mut CompilationCache,
    ) -> Result<(String, bool)> {
        cache.get_or_compile(self, target_name, module, config)
    }

    /// Lists all registered backends as `(name, file_extension, description)`.
    pub fn list(&self) -> impl Iterator<Item = (&'static str, &'static str, &'static str)> + '_ {
        self.order.iter().filter_map(|&k| {
            self.backends
                .get(k)
                .map(|b| (b.name(), b.file_extension(), b.description()))
        })
    }
}

/// Adapter wrapping any [`CodegenBackend`] into a composable [`Translator`] (`Ir -> Text`).
pub struct CustomBackendTranslator {
    stage_name: String,
    backend: Box<dyn CodegenBackend>,
    config: TargetConfig,
}

impl CustomBackendTranslator {
    /// Wraps `backend` and `config` as a [`Translator`] named `codegen-<backend.name()>`.
    pub fn new(backend: Box<dyn CodegenBackend>, config: TargetConfig) -> Self {
        Self {
            stage_name: format!("codegen-{}", backend.name()),
            backend,
            config,
        }
    }
}

impl Translator for CustomBackendTranslator {
    fn name(&self) -> &str {
        &self.stage_name
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let module = input.into_ir()?;
        let src = self.backend.emit_module(&module, &self.config)?;
        Ok(Payload::Text(src))
    }
}

use crate::ir::hash::{FNV_OFFSET_BASIS, fnv1a_bytes, fnv1a_u64};
pub use crate::ir::hash::{
    compute_function_structural_hashes, compute_module_structural_hash,
    compute_region_structural_hash,
};

/// Incremental Subgraph & Module Compilation Cache keyed by `(structural_hash, target_config_key)`.
///
/// Structurally identical modules or repeated compilations with the same target and
/// [`TargetConfig`] short-circuit in $O(1)$ on warm cache hits. Default [`CompilationCache::new()`]
/// intentionally shares cached code across differently named structurally identical modules; use
/// [`CompilationCache::with_symbol_keying()`] when module/function symbol names must be part of
/// the cache key.
#[derive(Debug, Default, Clone)]
pub struct CompilationCache {
    entries: HashMap<(u64, String), String>,
    hits: usize,
    misses: usize,
    preserve_symbol_names: bool,
}

impl CompilationCache {
    /// Creates an empty [`CompilationCache`] keyed by structural hash and target configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`CompilationCache`] that also keys entries by module name and
    /// `func.func` `sym_name`s so differently named kernels do not alias each other.
    pub fn with_symbol_keying() -> Self {
        Self {
            preserve_symbol_names: true,
            ..Self::default()
        }
    }

    /// Number of warm compilation cache hits recorded.
    pub fn hits(&self) -> usize {
        self.hits
    }

    /// Number of cold compilation cache misses recorded.
    pub fn misses(&self) -> usize {
        self.misses
    }

    /// Number of distinct compiled artifacts stored in the cache.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the cache contains no compiled entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all cached artifacts and resets hit/miss counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.hits = 0;
        self.misses = 0;
    }

    fn format_target_key(target_name: &str, config: &TargetConfig) -> String {
        format!("{}|{config:?}", target_name.trim().to_ascii_lowercase())
    }

    /// Returns cached target source code on a warm hit (`(code, true)`), or compiles `module`
    /// via `registry.generate(target_name, module, config)`, caches the artifact, and returns
    /// `(code, false)`.
    pub fn get_or_compile(
        &mut self,
        registry: &BackendRegistry,
        target_name: &str,
        module: &Module,
        config: &TargetConfig,
    ) -> Result<(String, bool)> {
        let canonical_target = registry
            .get(target_name)
            .map(|b| b.name())
            .unwrap_or(target_name);
        let target_key = if self.preserve_symbol_names {
            let mut sym_hash = fnv1a_bytes(
                FNV_OFFSET_BASIS,
                module.name.as_deref().unwrap_or("").as_bytes(),
            );
            for fn_id in module.functions() {
                let sym = module.ops[fn_id]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    .unwrap_or("unnamed");
                sym_hash = fnv1a_u64(sym_hash, sym.len() as u64);
                sym_hash = fnv1a_bytes(sym_hash, sym.as_bytes());
            }
            format!(
                "{}|syms={sym_hash:016x}",
                Self::format_target_key(canonical_target, config)
            )
        } else {
            Self::format_target_key(canonical_target, config)
        };
        let key = (compute_module_structural_hash(module), target_key);
        if let Some(cached) = self.entries.get(&key) {
            self.hits += 1;
            return Ok((cached.clone(), true));
        }
        self.misses += 1;
        let compiled = registry.generate(target_name, module, config)?;
        self.entries.insert(key, compiled.clone());
        Ok((compiled, false))
    }

    /// Counts how many unique `func.func` structural subgraphs exist in `module` vs. total
    /// functions (`(unique_functions, total_functions)`), allowing an $N$-layer model to verify
    /// how many layers share a single compiled kernel entry.
    pub fn analyze_layer_reuse(module: &Module) -> (usize, usize) {
        let funcs = compute_function_structural_hashes(module);
        let total = funcs.len();
        let mut unique = std::collections::HashSet::new();
        for (_, h) in funcs {
            unique.insert(h);
        }
        (unique.len(), total)
    }
}
