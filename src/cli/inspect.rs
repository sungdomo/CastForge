//! Model, IR, weight (`TensorStore`), and hardware target inspection (`castforge inspect` &
//! `castforge list-targets`).

use crate::cli::{load_mlir_module, write_text_output};
pub use crate::codegen::config::{
    ArchProfileSpec, TargetBackendInfo, TargetCatalog, TranslatorStageInfo, target_catalog,
};
use crate::codegen::{
    ArtifactMetadata, ArtifactTensorSpec, HardwareRoofline, read_regular_file_bounded,
    sha256_file_hex, sidecar_path_for_lib,
};
pub use crate::codegen::{
    FunctionSummary, ModuleInspectionReport, WeightTensorSummary, inspect_module,
    inspect_tensor_store_only,
};
use crate::ir::{
    Module, TensorStore, import_gguf_file, import_hf_model_dir, import_onnx_file,
    import_safetensors_file,
};
use crate::passes::{PassManager, PassRegistry};
use anyhow::{Context, Result};
use serde::Serialize;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const MAX_ARTIFACT_SIDECAR_BYTES: u64 = 1024 * 1024;

/// SHA-256 verification status for a precompiled `.so` artifact inspected via `castforge inspect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactSha256Status {
    /// Companion `.so` bytes matched the sidecar `lib_sha256` digest.
    Verified,
    /// Companion `.so` bytes did not match the sidecar `lib_sha256` digest.
    Mismatch,
    /// Binary hash verification was skipped because no companion `.so` file was present.
    Skipped,
}

impl ArtifactSha256Status {
    fn as_label(self) -> &'static str {
        match self {
            Self::Verified => "VERIFIED",
            Self::Mismatch => "MISMATCH",
            Self::Skipped => "SKIPPED",
        }
    }
}

/// Structured inspection report for a precompiled `.so` artifact or `.castforge.json` sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ArtifactInspectionReport {
    /// Companion `.so` artifact path when inspecting a `.so` or when a sibling `.so` exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_path: Option<String>,
    /// Resolved `.castforge.json` sidecar path.
    pub sidecar_path: String,
    /// CastForge C ABI version recorded in the sidecar.
    pub abi_version: u32,
    /// Compiled-kernel session entry-point ABI version recorded in the sidecar.
    pub session_abi_version: u32,
    /// Target host triple the artifact was compiled for.
    pub host_triple: String,
    /// Original MLIR function name (without leading `@`).
    pub function: String,
    /// Exported C symbol name inside the `.so`.
    pub symbol: String,
    /// Whether the artifact was compiled and linked with OpenMP.
    pub openmp_enabled: bool,
    /// Configured intra-op thread count (`None` = runtime default when OpenMP is enabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intra_op_num_threads: Option<usize>,
    /// Required caller-owned activation arena capacity in `f32` elements.
    pub arena_f32_len: usize,
    /// Expected SHA-256 hex digest recorded in the sidecar.
    pub lib_sha256: String,
    /// Computed SHA-256 hex digest of the companion `.so` file when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_lib_sha256: Option<String>,
    /// SHA-256 verification status (`verified`, `mismatch`, or `skipped`).
    pub sha256_status: ArtifactSha256Status,
    /// Human-readable explanation of the SHA-256 verification outcome.
    pub sha256_detail: String,
    /// Whether `ArtifactMetadata::validate_for_runtime()` succeeds on this host.
    pub runtime_compatible: bool,
    /// Validation diagnostic when `runtime_compatible` is `false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_validation_error: Option<String>,
    /// Static typed input tensor specifications.
    pub inputs: Vec<ArtifactTensorSpec>,
    /// Static typed output tensor specifications.
    pub outputs: Vec<ArtifactTensorSpec>,
}

/// Hardware architecture profile entry for `castforge list-targets`.
#[derive(Debug, Clone, Serialize)]
pub struct ArchProfileInfo {
    pub arch: String,
    pub aliases: Vec<String>,
    pub peak_gflops: f64,
    pub peak_bandwidth_gbps: f64,
    pub ridge_point_flops_per_byte: f64,
    pub simd_isa: String,
    pub simd_lanes: usize,
    pub default_tile: usize,
    pub reg_tile: usize,
    pub unroll_factor: usize,
}

fn is_artifact_lib_path(path: &Path) -> bool {
    path.to_string_lossy().to_ascii_lowercase().ends_with(".so")
}

fn is_artifact_sidecar_path(path: &Path) -> bool {
    path.to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".castforge.json")
}

fn companion_lib_path_for_sidecar(sidecar_path: &Path) -> Option<PathBuf> {
    let file_name = sidecar_path.file_name()?.to_str()?;
    let suffix_len = ".castforge.json".len();
    if file_name.len() <= suffix_len {
        return None;
    }
    let split_at = file_name.len() - suffix_len;
    if !file_name.is_char_boundary(split_at)
        || !file_name[split_at..].eq_ignore_ascii_case(".castforge.json")
    {
        return None;
    }
    Some(sidecar_path.with_file_name(&file_name[..split_at]))
}

/// Inspects a precompiled `.so` artifact or `.castforge.json` sidecar without calling `dlopen`.
pub fn inspect_artifact_path(path: &Path) -> Result<ArtifactInspectionReport> {
    let is_lib = is_artifact_lib_path(path);
    let sidecar_path = if is_lib {
        sidecar_path_for_lib(path)
    } else {
        path.to_path_buf()
    };

    let meta_bytes = read_regular_file_bounded(&sidecar_path, Some(MAX_ARTIFACT_SIDECAR_BYTES))
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!(
                    "Failed to read artifact metadata sidecar `{}`: {e}. Note: `castforge \
                     codegen -t lib` omits sidecar generation when `--no-sidecar` is passed, or \
                     for dynamic-shape, zero-output, or unsupported-dtype functions.",
                    sidecar_path.display()
                )
            } else {
                anyhow::anyhow!(
                    "Failed to read artifact metadata sidecar `{}`: {e}",
                    sidecar_path.display()
                )
            }
        })?;
    let meta_raw = std::str::from_utf8(&meta_bytes).map_err(|e| {
        anyhow::anyhow!(
            "Invalid UTF-8 in artifact metadata sidecar `{}`: {e}",
            sidecar_path.display()
        )
    })?;
    let meta: ArtifactMetadata = serde_json::from_str(meta_raw).map_err(|e| {
        anyhow::anyhow!(
            "Invalid artifact metadata sidecar `{}`: {e}",
            sidecar_path.display()
        )
    })?;

    let (runtime_compatible, runtime_validation_error) = match meta.validate_for_runtime() {
        Ok(()) => (true, None),
        Err(err) => (false, Some(err)),
    };

    let companion_lib = if is_lib {
        Some(path.to_path_buf())
    } else {
        companion_lib_path_for_sidecar(path)
    };

    let (artifact_path, actual_lib_sha256, sha256_status, sha256_detail) = match companion_lib {
        Some(lib_path) => match sha256_file_hex(&lib_path) {
            Ok(actual) => {
                let matched = actual.eq_ignore_ascii_case(&meta.lib_sha256);
                let (status, detail) = if matched {
                    (
                        ArtifactSha256Status::Verified,
                        format!("Matches companion library `{}`", lib_path.display()),
                    )
                } else {
                    (
                        ArtifactSha256Status::Mismatch,
                        format!(
                            "SHA-256 mismatch for `{}`: sidecar expects `{}`, actual is \
                             `{actual}`",
                            lib_path.display(),
                            meta.lib_sha256
                        ),
                    )
                };
                (
                    Some(lib_path.display().to_string()),
                    Some(actual),
                    status,
                    detail,
                )
            }
            Err(e) if !is_lib && e.kind() == std::io::ErrorKind::NotFound => (
                None,
                None,
                ArtifactSha256Status::Skipped,
                format!(
                    "Skipped binary hash verification: companion library `{}` not found",
                    lib_path.display()
                ),
            ),
            Err(e) => {
                anyhow::bail!(
                    "Failed to read precompiled shared library `{}` for SHA-256 verification: \
                     {e}",
                    lib_path.display()
                );
            }
        },
        None => (
            None,
            None,
            ArtifactSha256Status::Skipped,
            "Skipped binary hash verification: no companion library path derived from sidecar"
                .to_string(),
        ),
    };

    Ok(ArtifactInspectionReport {
        artifact_path,
        sidecar_path: sidecar_path.display().to_string(),
        abi_version: meta.abi_version,
        session_abi_version: meta.session_abi_version,
        host_triple: meta.host_triple,
        function: meta.function,
        symbol: meta.symbol,
        openmp_enabled: meta.openmp_enabled,
        intra_op_num_threads: meta.intra_op_num_threads,
        arena_f32_len: meta.arena_f32_len,
        lib_sha256: meta.lib_sha256,
        actual_lib_sha256,
        sha256_status,
        sha256_detail,
        runtime_compatible,
        runtime_validation_error,
        inputs: meta.inputs,
        outputs: meta.outputs,
    })
}

fn format_artifact_shape(shape: &[i64]) -> String {
    if shape.is_empty() {
        return "[]".to_string();
    }
    shape
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

fn emit_artifact_inspection_report(
    report: &ArtifactInspectionReport,
    json: bool,
    output: Option<&PathBuf>,
) -> Result<()> {
    let text = if json {
        format!("{}\n", serde_json::to_string_pretty(report)?)
    } else {
        let mut out = String::new();
        let header_name = report
            .artifact_path
            .as_deref()
            .unwrap_or(&report.sidecar_path);
        let _ = writeln!(out, "=== CastForge Artifact Inspection: {header_name} ===");
        let _ = writeln!(out, "Sidecar: {}", report.sidecar_path);
        let _ = writeln!(
            out,
            "ABI Version: {} | Session ABI Version: {} | Host Triple: {}",
            report.abi_version, report.session_abi_version, report.host_triple
        );
        let _ = writeln!(
            out,
            "Function: @{} | Symbol: {}",
            report.function, report.symbol
        );
        let threads_str = match report.intra_op_num_threads {
            Some(n) => n.to_string(),
            None => "default".to_string(),
        };
        let _ = writeln!(
            out,
            "OpenMP: {} | Intra-Op Threads: {}",
            if report.openmp_enabled {
                "enabled"
            } else {
                "disabled"
            },
            threads_str
        );
        let _ = writeln!(
            out,
            "SHA-256: {} ({})",
            report.sha256_status.as_label(),
            report.sha256_detail
        );
        let _ = writeln!(out, "Expected SHA-256: {}", report.lib_sha256);
        if let Some(actual) = &report.actual_lib_sha256 {
            let _ = writeln!(out, "Actual SHA-256:   {actual}");
        }
        if let Some(err) = &report.runtime_validation_error {
            let _ = writeln!(out, "Runtime Compatibility: INCOMPATIBLE ({err})");
        } else {
            let _ = writeln!(out, "Runtime Compatibility: compatible");
        }
        let _ = writeln!(out, "\nInputs ({}):", report.inputs.len());
        for t in &report.inputs {
            let _ = writeln!(
                out,
                "  {:<24} {:<10} {:<20} {:>10} elems ({:>10} B)",
                t.name,
                t.dtype,
                format_artifact_shape(&t.shape),
                t.num_elements,
                t.byte_len
            );
        }
        let _ = writeln!(out, "\nOutputs ({}):", report.outputs.len());
        for t in &report.outputs {
            let _ = writeln!(
                out,
                "  {:<24} {:<10} {:<20} {:>10} elems ({:>10} B)",
                t.name,
                t.dtype,
                format_artifact_shape(&t.shape),
                t.num_elements,
                t.byte_len
            );
        }
        out
    };

    write_text_output(output, &text)
}

/// Inspects an input model (`.mlir`, `.gguf`, `.onnx.json`, `config.json`, `.safetensors`,
/// precompiled `.so` artifact, or `.castforge.json` sidecar).
pub fn run_inspect(
    input: Option<&PathBuf>,
    weights: Option<&PathBuf>,
    passes: Option<&str>,
    json: bool,
    output: Option<&PathBuf>,
) -> Result<()> {
    if let Some(p) = input
        && (is_artifact_lib_path(p) || is_artifact_sidecar_path(p))
    {
        if passes.is_some() && weights.is_some() {
            anyhow::bail!(
                "`--passes` and `--weights` cannot be used when inspecting a precompiled \
                 artifact or `.castforge.json` sidecar directly ({}); pass an MLIR or model file \
                 instead",
                p.display()
            );
        } else if passes.is_some() {
            anyhow::bail!(
                "`--passes` cannot be used when inspecting a precompiled artifact or \
                 `.castforge.json` sidecar directly ({}); pass an MLIR or model file instead",
                p.display()
            );
        } else if weights.is_some() {
            anyhow::bail!(
                "`--weights` cannot be used when inspecting a precompiled artifact or \
                 `.castforge.json` sidecar directly ({}); pass an MLIR or model file instead",
                p.display()
            );
        }
        let report = inspect_artifact_path(p)?;
        return emit_artifact_inspection_report(&report, json, output);
    }

    if let Some(p) = input
        && is_safetensors_path(p)
    {
        if passes.is_some() && weights.is_some() {
            anyhow::bail!(
                "`--passes` and `--weights` cannot be used when inspecting a `.safetensors` \
                 file directly ({}); pass an MLIR or model file instead",
                p.display()
            );
        } else if passes.is_some() {
            anyhow::bail!(
                "`--passes` cannot be used when inspecting a `.safetensors` file directly ({}); \
                 pass an MLIR or model file instead",
                p.display()
            );
        } else if weights.is_some() {
            anyhow::bail!(
                "`--weights` cannot be used when inspecting a `.safetensors` file directly ({}); \
                 pass an MLIR or model file instead",
                p.display()
            );
        }
        let mut store = TensorStore::new();
        store
            .load_safetensors_path(p)
            .with_context(|| format!("Failed to load {}", p.display()))?;
        let report = inspect_tensor_store_only(&p.display().to_string(), &store);
        return emit_inspection_report(&report, json, output);
    }

    let mut module = load_any_module(input)?;
    if let Some(w_path) = weights {
        module
            .tensor_store
            .load_safetensors_path(w_path)
            .with_context(|| format!("Failed to load weights {}", w_path.display()))?;
    }
    if let Some(spec) = passes {
        let registry = PassRegistry::with_builtin_passes();
        let mut pm = PassManager::from_pipeline_str(&registry, spec)?;
        pm.run(&mut module)?;
    }

    let report = inspect_module(&module);
    emit_inspection_report(&report, json, output)
}

fn emit_inspection_report(
    report: &ModuleInspectionReport,
    json: bool,
    output: Option<&PathBuf>,
) -> Result<()> {
    let text = if json {
        format!("{}\n", serde_json::to_string_pretty(report)?)
    } else {
        let mut out = String::new();
        let _ = writeln!(out, "=== CastForge Inspection Report: {} ===", report.name);
        let _ = writeln!(
            out,
            "Functions: {} | Compute Ops: {} | Total Parameters: {} ({} B)",
            report.functions.len(),
            report.total_ops,
            report.total_parameters,
            report.total_weight_bytes
        );
        let _ = writeln!(
            out,
            "Total FLOPs: {} | Peak Arena: {} B (Naive: {} B, Slots: {})",
            report.total_flops,
            report.peak_activation_bytes,
            report.naive_activation_bytes,
            report.reusable_arena_slots
        );
        if !report.functions.is_empty() {
            let _ = writeln!(out, "\nFunctions:");
            for f in &report.functions {
                let _ = writeln!(
                    out,
                    "  @{}({}) -> ({}) [{} ops]",
                    f.name,
                    f.inputs.join(", "),
                    f.outputs.join(", "),
                    f.num_ops
                );
            }
        }
        if !report.op_histogram.is_empty() {
            let _ = writeln!(out, "\nOperation Histogram:");
            for (op, count) in &report.op_histogram {
                let _ = writeln!(out, "  {op:<36} {count:>6}");
            }
        }
        if !report.tensor_store_entries.is_empty() {
            let _ = writeln!(
                out,
                "\nTensorStore Weights ({} entries):",
                report.tensor_store_entries.len()
            );
            for t in &report.tensor_store_entries {
                let _ = writeln!(
                    out,
                    "  {:<28} {:<10} {:<24} {:>10} elems ({:>10} B)",
                    t.name, t.dtype, t.shape, t.num_elements, t.bytes
                );
            }
        }
        out
    };

    write_text_output(output, &text)
}

pub(crate) fn is_safetensors_path(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    lower.ends_with(".safetensors")
        || lower.ends_with(".st")
        || TensorStore::is_safetensors_index_path(path)
}

pub(crate) fn is_external_model_path(path: &Path) -> bool {
    if path.as_os_str() == "-" {
        return false;
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    lower.ends_with(".gguf")
        || is_safetensors_path(path)
        || path.is_dir()
        || lower.ends_with("config.json")
        || lower.ends_with(".onnx")
        || lower.ends_with(".onnx.json")
}

pub(crate) fn load_any_module(input: Option<&PathBuf>) -> Result<Module> {
    if let Some(path) = input
        && path.as_os_str() != "-"
    {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        if lower.ends_with(".gguf") {
            return import_gguf_file(path);
        } else if is_safetensors_path(path) {
            return import_safetensors_file(path);
        } else if path.is_dir() || lower.ends_with("config.json") {
            return import_hf_model_dir(path);
        } else if lower.ends_with(".onnx") || lower.ends_with(".onnx.json") {
            return import_onnx_file(path);
        }
        return load_mlir_module(Some(path));
    }
    load_mlir_module(input)
}

/// Lists all codegen targets, hardware `--arch` profiles, and composable translator stages.
pub fn run_list_targets(filter: Option<&str>, json: bool, output: Option<&PathBuf>) -> Result<()> {
    let catalog = target_catalog();
    let q = filter.unwrap_or("").trim().to_ascii_lowercase();
    let targets: Vec<&TargetBackendInfo> = catalog
        .target
        .iter()
        .filter(|t| {
            q.is_empty()
                || t.target.to_ascii_lowercase().contains(&q)
                || t.aliases
                    .iter()
                    .any(|a| a.to_ascii_lowercase().contains(&q))
                || t.description.to_ascii_lowercase().contains(&q)
        })
        .collect();
    let arch_profiles: Vec<ArchProfileInfo> = catalog
        .arch_profile
        .iter()
        .filter(|spec| {
            q.is_empty()
                || spec.arch.to_ascii_lowercase().contains(&q)
                || spec
                    .aliases
                    .iter()
                    .any(|a| a.to_ascii_lowercase().contains(&q))
                || spec.simd_isa.to_ascii_lowercase().contains(&q)
        })
        .map(|spec| {
            let rf = HardwareRoofline::for_arch(&spec.arch);
            ArchProfileInfo {
                arch: spec.arch.clone(),
                aliases: spec.aliases.clone(),
                peak_gflops: spec.peak_gflops,
                peak_bandwidth_gbps: spec.peak_bandwidth_gbps,
                ridge_point_flops_per_byte: rf.ridge_point(),
                simd_isa: spec.simd_isa.clone(),
                simd_lanes: spec.simd_lanes,
                default_tile: spec.default_tile,
                reg_tile: spec.reg_tile,
                unroll_factor: spec.unroll_factor,
            }
        })
        .collect();
    let translators: Vec<&TranslatorStageInfo> = catalog
        .translator
        .iter()
        .filter(|tr| {
            q.is_empty()
                || tr.stage.to_ascii_lowercase().contains(&q)
                || tr.description.to_ascii_lowercase().contains(&q)
        })
        .collect();

    let text = if json {
        let payload = serde_json::json!({
            "targets": targets,
            "arch_profiles": arch_profiles,
            "translators": translators,
        });
        format!("{}\n", serde_json::to_string_pretty(&payload)?)
    } else {
        let mut out = String::new();
        let _ = writeln!(out, "=== Codegen Targets (-t / --target) ===");
        let _ = writeln!(
            out,
            "{:<12} {:<18} {:<18} DESCRIPTION",
            "TARGET", "ALIASES", "OUTPUT"
        );
        let _ = writeln!(out, "{}", "-".repeat(92));
        for t in targets {
            let _ = writeln!(
                out,
                "{:<12} {:<18} {:<18} {}",
                t.target,
                t.aliases.join(", "),
                t.output_kind,
                t.description
            );
        }

        let _ = writeln!(out, "\n=== Hardware Architecture Profiles (--arch) ===");
        let _ = writeln!(
            out,
            "{:<18} {:>12} {:>10} {:>10} {:>10} {:>6} {:>6} {:>6}",
            "ARCH", "PEAK GFLOP/S", "BW (GB/S)", "RIDGE F/B", "SIMD ISA", "LANES", "TILE", "UNROLL"
        );
        let _ = writeln!(out, "{}", "-".repeat(92));
        for a in &arch_profiles {
            let _ = writeln!(
                out,
                "{:<18} {:>12.1} {:>10.1} {:>10.2} {:>10} {:>6} {:>6} {:>6}",
                a.arch,
                a.peak_gflops,
                a.peak_bandwidth_gbps,
                a.ridge_point_flops_per_byte,
                a.simd_isa,
                a.simd_lanes,
                a.default_tile,
                a.unroll_factor
            );
        }

        let _ = writeln!(
            out,
            "\n=== Translator Chain Stages (castforge chain -s) ==="
        );
        let _ = writeln!(out, "{:<24} {:<14} DESCRIPTION", "STAGE", "SIGNATURE");
        let _ = writeln!(out, "{}", "-".repeat(92));
        for tr in translators {
            let _ = writeln!(
                out,
                "{:<24} {:<14} {}",
                tr.stage, tr.signature, tr.description
            );
        }
        out
    };

    write_text_output(output, &text)
}

/// Lists live host `wgpu` GPU and software adapters with canonical URIs and compute limits.
pub fn run_list_devices(filter: Option<&str>, json: bool, output: Option<&PathBuf>) -> Result<()> {
    let all_devices = crate::codegen::list_wgpu_devices()?;
    let q = filter.unwrap_or("").trim().to_ascii_lowercase();
    let devices: Vec<crate::codegen::WgpuDeviceInfo> = all_devices
        .into_iter()
        .filter(|d| {
            q.is_empty()
                || d.uri.to_ascii_lowercase().contains(&q)
                || d.name.to_ascii_lowercase().contains(&q)
                || d.backend.to_ascii_lowercase().contains(&q)
                || d.device_type.to_ascii_lowercase().contains(&q)
                || d.driver.to_ascii_lowercase().contains(&q)
        })
        .collect();

    let text = if json {
        let payload = serde_json::json!({
            "devices": devices,
        });
        format!("{}\n", serde_json::to_string_pretty(&payload)?)
    } else {
        let mut out = String::new();
        let _ = writeln!(out, "=== Available wgpu Compute Devices (--device) ===");
        if devices.is_empty() {
            let _ = writeln!(out, "No matching wgpu devices found.");
        } else {
            let _ = writeln!(
                out,
                "{:<12} {:<8} {:<15} {:<34} {:<10} {:>6}",
                "URI", "BACKEND", "TYPE", "NAME", "DRIVER", "MAX_WG"
            );
            let _ = writeln!(out, "{}", "-".repeat(92));
            for d in &devices {
                let _ = writeln!(
                    out,
                    "{:<12} {:<8} {:<15} {:<34} {:<10} {:>6}",
                    d.uri,
                    d.backend,
                    d.device_type,
                    d.name,
                    d.driver,
                    d.limits.max_compute_workgroup_size_x,
                );
            }
        }
        out
    };

    write_text_output(output, &text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::sha256_hex;
    use crate::ir::{DType, Dim, TensorBacking, TensorEntry, TensorType};
    use std::fs;

    #[test]
    fn run_inspect_single_safetensors_is_lazy_and_accurate() {
        let dir =
            std::env::temp_dir().join(format!("castforge_cli_inspect_lazy_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let st_path = dir.join("weights.safetensors");
        let out_path = dir.join("report.json");

        let mut src = TensorStore::new();
        src.insert(TensorEntry::from_f32(
            "layer0.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(4)], DType::F32),
            vec![1.0; 8],
        ));
        src.save_safetensors_file(&st_path)
            .expect("save safetensors");

        let mut verify_store = TensorStore::new();
        verify_store
            .load_safetensors_path(&st_path)
            .expect("lazy load");
        assert_eq!(verify_store.materialized_bytes(), 0);
        assert!(matches!(
            verify_store.get("layer0.weight").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { length: 32, .. })
        ));

        run_inspect(Some(&st_path), None, None, true, Some(&out_path))
            .expect("run_inspect single safetensors");
        let json_text = fs::read_to_string(&out_path).expect("read report json");
        let parsed: serde_json::Value =
            serde_json::from_str(&json_text).expect("parse report json");
        assert_eq!(parsed["total_weight_bytes"], 32);
        assert_eq!(parsed["tensor_store_entries"][0]["dtype"], "f32");
        assert_eq!(parsed["tensor_store_entries"][0]["bytes"], 32);

        let _ = fs::remove_dir_all(&dir);
    }

    fn sample_artifact_metadata(lib_sha256: String) -> ArtifactMetadata {
        ArtifactMetadata {
            abi_version: crate::ffi::CASTFORGE_ABI_VERSION,
            session_abi_version: crate::codegen::ARTIFACT_SESSION_ABI_VERSION,
            host_triple: crate::codegen::current_host_triple(),
            function: "add_i64".to_string(),
            symbol: "add_i64".to_string(),
            lib_sha256,
            inputs: vec![ArtifactTensorSpec {
                name: "%arg0".to_string(),
                shape: vec![2],
                dtype: "i64".to_string(),
                dtype_code: crate::ffi::CastForgeDType::I64 as i32,
                num_elements: 2,
                byte_len: 16,
            }],
            outputs: vec![ArtifactTensorSpec {
                name: "output_0".to_string(),
                shape: vec![2],
                dtype: "i64".to_string(),
                dtype_code: crate::ffi::CastForgeDType::I64 as i32,
                num_elements: 2,
                byte_len: 16,
            }],
            openmp_enabled: false,
            intra_op_num_threads: Some(1),
            arena_f32_len: 0,
            op_profile_meta: Vec::new(),
        }
    }

    #[test]
    fn run_inspect_artifact_and_sidecar_handles_verified_skipped_tampered_and_bad_flags() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_cli_inspect_artifact_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let lib_path = dir.join("libadd_i64.so");
        let sidecar_path = sidecar_path_for_lib(&lib_path);
        let dummy_lib_bytes = b"not-executed-elf-placeholder";
        let good_sha = sha256_hex(dummy_lib_bytes);
        let meta = sample_artifact_metadata(good_sha.clone());
        fs::write(
            &sidecar_path,
            serde_json::to_string_pretty(&meta).expect("serialize metadata"),
        )
        .expect("write sidecar");

        // 1. Standalone sidecar without companion `.so` succeeds with `skipped` status.
        let skipped = inspect_artifact_path(&sidecar_path).expect("inspect standalone sidecar");
        assert_eq!(skipped.sha256_status, ArtifactSha256Status::Skipped);
        assert!(skipped.artifact_path.is_none());
        assert!(skipped.actual_lib_sha256.is_none());
        assert!(skipped.runtime_compatible);
        assert_eq!(skipped.abi_version, crate::ffi::CASTFORGE_ABI_VERSION);
        assert_eq!(
            skipped.session_abi_version,
            crate::codegen::ARTIFACT_SESSION_ABI_VERSION
        );

        // 2. Write matching `.so` -> both `.so` and `.castforge.json` verify SHA-256 without
        // calling `dlopen`.
        fs::write(&lib_path, dummy_lib_bytes).expect("write dummy lib");
        let verified_lib = inspect_artifact_path(&lib_path).expect("inspect .so");
        assert_eq!(verified_lib.sha256_status, ArtifactSha256Status::Verified);
        assert_eq!(
            verified_lib.actual_lib_sha256.as_deref(),
            Some(good_sha.as_str())
        );

        let json_out = dir.join("artifact_report.json");
        run_inspect(Some(&lib_path), None, None, true, Some(&json_out))
            .expect("run_inspect .so json");
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&json_out).expect("read json"))
                .expect("parse json");
        assert_eq!(parsed["sha256_status"], "verified");
        assert_eq!(parsed["function"], "add_i64");
        assert_eq!(parsed["inputs"][0]["dtype"], "i64");

        // 3. Tamper `.so` -> reports `mismatch`.
        fs::write(&lib_path, b"tampered-bytes").expect("tamper lib");
        let tampered = inspect_artifact_path(&sidecar_path).expect("inspect tampered sidecar");
        assert_eq!(tampered.sha256_status, ArtifactSha256Status::Mismatch);
        assert_ne!(
            tampered.actual_lib_sha256.as_deref(),
            Some(good_sha.as_str())
        );

        // 4. Reject `--passes` and `--weights`.
        let err_passes = run_inspect(Some(&lib_path), None, Some("cse"), false, None)
            .expect_err("reject --passes on .so");
        assert!(err_passes.to_string().contains("--passes"));
        let err_weights = run_inspect(Some(&sidecar_path), Some(&lib_path), None, false, None)
            .expect_err("reject --weights on .castforge.json");
        assert!(err_weights.to_string().contains("--weights"));
        let err_both = run_inspect(Some(&lib_path), Some(&lib_path), Some("cse"), false, None)
            .expect_err("reject --passes and --weights on .so");
        assert!(
            err_both.to_string().contains("--passes") && err_both.to_string().contains("--weights")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_external_model_path_matches_supported_formats_and_excludes_mlir_and_stdin() {
        let dir =
            std::env::temp_dir().join(format!("castforge_cli_ext_detect_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        assert!(is_external_model_path(Path::new("model.gguf")));
        assert!(is_external_model_path(Path::new("MODEL.GGUF")));
        assert!(is_external_model_path(Path::new("weights.safetensors")));
        assert!(is_external_model_path(Path::new("weights.st")));
        assert!(is_external_model_path(Path::new("WEIGHTS.ST")));
        assert!(is_external_model_path(Path::new(
            "model.safetensors.index.json"
        )));
        assert!(is_external_model_path(Path::new("/tmp/hf/config.json")));
        assert!(is_external_model_path(&dir));
        assert!(is_external_model_path(Path::new("graph.onnx")));
        assert!(is_external_model_path(Path::new("graph.onnx.json")));

        assert!(!is_external_model_path(Path::new("-")));
        assert!(!is_external_model_path(Path::new("model.mlir")));
        assert!(!is_external_model_path(Path::new("model.mlirbc")));
        assert!(!is_external_model_path(Path::new("notes.txt")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_any_module_supports_st_safetensors_onnx_gguf_hf_dir_and_mlir() {
        use castforge_ir::{
            DType, Dim, TensorEntry, TensorType, export_gguf_file, export_onnx_binary_file,
            parse_mlir,
        };

        let dir =
            std::env::temp_dir().join(format!("castforge_cli_load_any_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        // 1. `.st` and `.safetensors`
        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "w_bias",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        let st_path = dir.join("weights.st");
        let safetensors_path = dir.join("weights.safetensors");
        store
            .save_safetensors_file(&st_path)
            .expect("save .st file");
        store
            .save_safetensors_file(&safetensors_path)
            .expect("save .safetensors file");

        let mod_st = load_any_module(Some(&st_path)).expect("load .st");
        assert!(mod_st.tensor_store.get("w_bias").is_some());
        let mod_safetensors = load_any_module(Some(&safetensors_path)).expect("load .safetensors");
        assert!(mod_safetensors.tensor_store.get("w_bias").is_some());

        // `run_inspect` also supports `.st` via the lazy SafeTensors path.
        let st_inspect_out = dir.join("inspect_st.json");
        run_inspect(Some(&st_path), None, None, true, Some(&st_inspect_out))
            .expect("run_inspect .st");
        let st_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&st_inspect_out).expect("read inspect json"))
                .expect("parse inspect json");
        assert_eq!(st_json["tensor_store_entries"][0]["name"], "w_bias");

        // 2. `.onnx` binary protobuf & `.gguf` & `.mlir`
        let mlir_src = r#"module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.constant dense_resource<w_bias> : tensor<4xf32>
    %1 = stablehlo.add %arg0, %0 : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"#;
        let mlir_path = dir.join("model.mlir");
        fs::write(&mlir_path, mlir_src).expect("write mlir");
        let mut base_mod = parse_mlir(mlir_src).expect("parse mlir");
        base_mod.tensor_store = store;

        let onnx_path = dir.join("model.onnx");
        export_onnx_binary_file(&base_mod, &onnx_path).expect("export onnx");
        let mod_onnx = load_any_module(Some(&onnx_path)).expect("load .onnx");
        assert!(!mod_onnx.ops.is_empty());

        let gguf_path = dir.join("model.gguf");
        export_gguf_file(&base_mod, &gguf_path).expect("export gguf");
        let mod_gguf = load_any_module(Some(&gguf_path)).expect("load .gguf");
        assert!(mod_gguf.tensor_store.get("w_bias").is_some());

        let mod_mlir = load_any_module(Some(&mlir_path)).expect("load .mlir");
        assert!(!mod_mlir.ops.is_empty());

        // 3. HuggingFace directory
        let hf_dir = dir.join("hf_tiny");
        fs::create_dir_all(&hf_dir).expect("create hf dir");
        let cfg = r#"{
  "model_type": "llama",
  "hidden_size": 4,
  "intermediate_size": 4,
  "num_hidden_layers": 1,
  "num_attention_heads": 1,
  "num_key_value_heads": 1,
  "vocab_size": 8
}"#;
        fs::write(hf_dir.join("config.json"), cfg).expect("write config.json");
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
            .expect("write hf safetensors");

        let mod_hf = load_any_module(Some(&hf_dir)).expect("load hf dir");
        assert!(!mod_hf.ops.is_empty());
        assert!(!mod_hf.tensor_store.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
