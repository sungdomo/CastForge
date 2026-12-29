//! Model, IR, weight (`TensorStore`), and hardware target inspection (`castforge inspect` &
//! `castforge list-targets`).

use crate::cli::load_mlir_module;
use crate::codegen::HardwareRoofline;
pub use crate::codegen::config::{
    ArchProfileSpec, TargetBackendInfo, TargetCatalog, TranslatorStageInfo, target_catalog,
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
use std::fs;
use std::path::PathBuf;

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

/// Inspects an input model (`.mlir`, `.gguf`, `.onnx.json`, `config.json`, or `.safetensors`).
pub fn run_inspect(
    input: Option<&PathBuf>,
    weights: Option<&PathBuf>,
    passes: Option<&str>,
    json: bool,
    output: Option<&PathBuf>,
) -> Result<()> {
    if let Some(p) = input
        && (p
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".safetensors")
            || TensorStore::is_safetensors_index_path(p))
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
                let _ = writeln!(out, "  {:<36} {:>6}", op, count);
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

    if let Some(out_path) = output {
        fs::write(out_path, text)
            .with_context(|| format!("Failed to write {}", out_path.display()))?;
    } else {
        print!("{text}");
    }
    Ok(())
}

pub(crate) fn load_any_module(input: Option<&PathBuf>) -> Result<Module> {
    if let Some(path) = input
        && path.as_os_str() != "-"
    {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        if lower.ends_with(".gguf") {
            return import_gguf_file(path);
        } else if lower.ends_with(".safetensors") || TensorStore::is_safetensors_index_path(path) {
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

    if let Some(out_path) = output {
        fs::write(out_path, text)
            .with_context(|| format!("Failed to write {}", out_path.display()))?;
    } else {
        print!("{text}");
    }
    Ok(())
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

    if let Some(out_path) = output {
        fs::write(out_path, text)
            .with_context(|| format!("Failed to write {}", out_path.display()))?;
    } else {
        print!("{text}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, Dim, TensorBacking, TensorEntry, TensorType};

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
}
