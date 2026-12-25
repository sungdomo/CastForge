//! HuggingFace `config.json` Transformer architecture importer (`llama`, `qwen2`, `mistral`,
//! `deepseek_v2`) into CastForge's Dual-Plane StableHLO IR (`Module` + `TensorStore`).

use super::sanitize_name;
use crate::{
    DType, Dim, Module, TensorEntry, TensorStore, TensorType, format_dense_f32_literal, parse_mlir,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// HuggingFace `config.json` Transformer model architecture specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelConfig {
    #[serde(default = "default_hf_model_type")]
    pub model_type: String,
    #[serde(default = "default_hf_hidden")]
    pub hidden_size: i64,
    #[serde(default = "default_hf_inter")]
    pub intermediate_size: i64,
    #[serde(default = "default_hf_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_hf_heads")]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_hf_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_hf_seq")]
    pub seq_len: i64,
}

fn default_hf_model_type() -> String {
    "llama".to_string()
}
fn default_hf_hidden() -> i64 {
    4
}
fn default_hf_inter() -> i64 {
    8
}
fn default_hf_layers() -> usize {
    1
}
fn default_hf_heads() -> usize {
    2
}
fn default_hf_eps() -> f32 {
    1e-5
}
fn default_hf_seq() -> i64 {
    2
}

/// Synthesizes a multi-layer Transformer (`llama` / `qwen2` / `mistral` / `deepseek_v2`)
/// StableHLO [`Module`] + [`TensorStore`] from a HuggingFace `config.json` string and optional
/// pre-loaded [`TensorStore`] weights.
pub fn import_hf_config_json(config_json: &str, weights: Option<TensorStore>) -> Result<Module> {
    let cfg: HfModelConfig = serde_json::from_str(config_json)
        .context("Failed to parse HuggingFace config.json specification")?;
    if cfg.hidden_size > 65_536 || cfg.intermediate_size > 262_144 || cfg.seq_len > 131_072 {
        anyhow::bail!(
            "HuggingFace config dimensions (hidden={}, inter={}, seq={}) exceed safety limits",
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.seq_len
        );
    }
    let h = cfg.hidden_size.max(2);
    let inter = cfg.intermediate_size.max(2);
    let seq = cfg.seq_len.max(1);
    let has_external_weights = weights.is_some();
    let max_elements = if has_external_weights {
        TensorType::max_tensor_elements() as usize
    } else {
        crate::MAX_INLINE_DENSE_ELEMENTS
    };
    let _ = h
        .checked_mul(inter)
        .filter(|&n| (n as usize) <= max_elements)
        .ok_or_else(|| anyhow::anyhow!("HF weight matrix {h}x{inter} exceeds element limit"))?;
    if cfg.num_hidden_layers == 0 || cfg.num_hidden_layers > 256 {
        anyhow::bail!(
            "HuggingFace config num_hidden_layers={} must be in 1..=256",
            cfg.num_hidden_layers
        );
    }
    let layers = cfg.num_hidden_layers;
    let num_heads = cfg.num_attention_heads.max(1) as i64;
    let head_dim = (h / num_heads).max(1);
    let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
    let mod_name = sanitize_name(&format!("hf_{}", cfg.model_type));
    let mut store = weights.unwrap_or_default();

    let mut resolve_weight = |key: &str, rows: i64, cols: i64, seed: usize| -> Result<String> {
        let dims = vec![Dim::Static(rows), Dim::Static(cols)];
        if has_external_weights {
            let entry = store.get(key).ok_or_else(|| {
                anyhow::anyhow!("Missing required HuggingFace weight tensor `{key}`")
            })?;
            if entry.ty.shape != dims {
                anyhow::bail!(
                    "HuggingFace weight tensor `{key}` has incompatible shape {:?}, \
                     expected [{rows}, {cols}]",
                    entry.ty.shape
                );
            }
            return Ok(format!("dense_resource<{key}>"));
        }
        let num = rows
            .max(1)
            .checked_mul(cols.max(1))
            .unwrap_or(1)
            .min(crate::MAX_INLINE_DENSE_ELEMENTS as i64) as usize;
        let v: Vec<f32> = (0..num)
            .map(|i| (((i * 5 + seed * 11 + 1) % 17) as f32 - 8.0) * 0.05)
            .collect();
        store.insert(TensorEntry::from_f32(
            key.to_string(),
            TensorType::new(dims.clone(), DType::F32),
            v.clone(),
        ));
        Ok(format!("dense<{}>", format_dense_f32_literal(&v, &dims)))
    };

    let mut mlir = String::new();
    writeln!(mlir, "module @{mod_name} {{")?;
    writeln!(
        mlir,
        "  func.func @forward(%x: tensor<{seq}x{h}xf32>) -> tensor<{seq}x{h}xf32> {{"
    )?;
    let mut cur = "%x".to_string();

    for l in 0..layers {
        let wq_val = resolve_weight(
            &format!("model.layers.{l}.self_attn.q_proj.weight"),
            h,
            h,
            l * 7 + 1,
        )?;
        let wk_val = resolve_weight(
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            h,
            h,
            l * 7 + 2,
        )?;
        let wv_val = resolve_weight(
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            h,
            h,
            l * 7 + 3,
        )?;
        let wo_val = resolve_weight(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            h,
            h,
            l * 7 + 4,
        )?;
        let wg_val = resolve_weight(
            &format!("model.layers.{l}.mlp.gate_proj.weight"),
            h,
            inter,
            l * 7 + 5,
        )?;
        let wu_val = resolve_weight(
            &format!("model.layers.{l}.mlp.up_proj.weight"),
            h,
            inter,
            l * 7 + 6,
        )?;
        let wd_val = resolve_weight(
            &format!("model.layers.{l}.mlp.down_proj.weight"),
            inter,
            h,
            l * 7 + 7,
        )?;

        writeln!(
            mlir,
            "    %wq{l} = stablehlo.constant {wq_val} : tensor<{h}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %wk{l} = stablehlo.constant {wk_val} : tensor<{h}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %wv{l} = stablehlo.constant {wv_val} : tensor<{h}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %wo{l} = stablehlo.constant {wo_val} : tensor<{h}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %q{l} = stablehlo.dot_general {cur}, %wq{l}, contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{h}xf32>) -> tensor<{seq}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %k{l} = stablehlo.dot_general {cur}, %wk{l}, contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{h}xf32>) -> tensor<{seq}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %v{l} = stablehlo.dot_general {cur}, %wv{l}, contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{h}xf32>) -> tensor<{seq}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %kt{l} = stablehlo.transpose %k{l}, dims = [1, 0] \
             : (tensor<{seq}x{h}xf32>) -> tensor<{h}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %qk{l} = stablehlo.dot_general %q{l}, %kt{l}, contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{seq}xf32>) -> tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %scale{l} = stablehlo.constant dense<{inv_sqrt_d:.6}> : tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %scores{l} = stablehlo.multiply %qk{l}, %scale{l} : tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %neg_inf{l} = stablehlo.constant dense<-1.0e9> : tensor<f32>"
        )?;
        writeln!(
            mlir,
            "    %zero_s{l} = stablehlo.constant dense<0.0> : tensor<f32>"
        )?;
        writeln!(
            mlir,
            "    %smax1d{l} = stablehlo.reduce %scores{l}, %neg_inf{l} \
             {{dimensions = [1], reducer = \"stablehlo.maximum\"}} \
             : (tensor<{seq}x{seq}xf32>, tensor<f32>) -> tensor<{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %smax{l} = stablehlo.broadcast_in_dim %smax1d{l}, dims = [0] \
             : (tensor<{seq}xf32>) -> tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %shifted{l} = stablehlo.subtract %scores{l}, %smax{l} : tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %ex{l} = stablehlo.exponential %shifted{l} : tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %esum1d{l} = stablehlo.reduce %ex{l}, %zero_s{l} \
             {{dimensions = [1], reducer = \"stablehlo.add\"}} \
             : (tensor<{seq}x{seq}xf32>, tensor<f32>) -> tensor<{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %esum{l} = stablehlo.broadcast_in_dim %esum1d{l}, dims = [0] \
             : (tensor<{seq}xf32>) -> tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %probs{l} = stablehlo.divide %ex{l}, %esum{l} : tensor<{seq}x{seq}xf32>"
        )?;
        writeln!(
            mlir,
            "    %attn_ctx{l} = stablehlo.dot_general %probs{l}, %v{l}, \
             contracting_dims = [1] x [0] \
             : (tensor<{seq}x{seq}xf32>, tensor<{seq}x{h}xf32>) -> tensor<{seq}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %attn_out{l} = stablehlo.dot_general %attn_ctx{l}, %wo{l}, \
             contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{h}xf32>) -> tensor<{seq}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %res1_{l} = stablehlo.add {cur}, %attn_out{l} : tensor<{seq}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %wg{l} = stablehlo.constant {wg_val} : tensor<{h}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %wu{l} = stablehlo.constant {wu_val} : tensor<{h}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %wd{l} = stablehlo.constant {wd_val} : tensor<{inter}x{h}xf32>"
        )?;
        writeln!(
            mlir,
            "    %gate{l} = stablehlo.dot_general %res1_{l}, %wg{l}, \
             contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{inter}xf32>) -> tensor<{seq}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %up{l} = stablehlo.dot_general %res1_{l}, %wu{l}, \
             contracting_dims = [1] x [0] \
             : (tensor<{seq}x{h}xf32>, tensor<{h}x{inter}xf32>) -> tensor<{seq}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %sig{l} = stablehlo.logistic %gate{l} : tensor<{seq}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %act{l} = stablehlo.multiply %gate{l}, %sig{l} : tensor<{seq}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %mlp_h{l} = stablehlo.multiply %act{l}, %up{l} : tensor<{seq}x{inter}xf32>"
        )?;
        writeln!(
            mlir,
            "    %mlp_out{l} = stablehlo.dot_general %mlp_h{l}, %wd{l}, \
             contracting_dims = [1] x [0] \
             : (tensor<{seq}x{inter}xf32>, tensor<{inter}x{h}xf32>) -> tensor<{seq}x{h}xf32>"
        )?;
        let next_cur = format!("%out{l}");
        writeln!(
            mlir,
            "    {next_cur} = stablehlo.add %res1_{l}, %mlp_out{l} : tensor<{seq}x{h}xf32>"
        )?;
        cur = next_cur;
    }

    writeln!(mlir, "    func.return {cur} : tensor<{seq}x{h}xf32>")?;
    writeln!(mlir, "  }}")?;
    writeln!(mlir, "}}")?;

    let mut module = parse_mlir(&mlir).context("Failed to parse synthesized HF MLIR")?;
    module.tensor_store = store;
    Ok(module)
}

/// Imports a HuggingFace model directory containing `config.json` and optional
/// `model.safetensors.index.json` (sharded) or `model.safetensors` (single-file) weights
/// into a CastForge [`Module`] + lazily indexed [`TensorStore`].
pub fn import_hf_model_dir(dir: impl AsRef<Path>) -> Result<Module> {
    let dir = dir.as_ref();
    let cfg_path = if dir.is_file() {
        dir.to_path_buf()
    } else {
        dir.join("config.json")
    };
    let cfg_str = fs::read_to_string(&cfg_path)
        .with_context(|| format!("Failed to read HuggingFace config {}", cfg_path.display()))?;
    let parent_dir = if dir.is_file() {
        dir.parent().unwrap_or(dir)
    } else {
        dir
    };
    let index_path = parent_dir.join("model.safetensors.index.json");
    let st_path = parent_dir.join("model.safetensors");
    let weights = if index_path.is_file() {
        let mut store = TensorStore::default();
        store
            .load_safetensors_index_lazy_file(&index_path)
            .with_context(|| {
                format!(
                    "Failed to load sharded SafeTensors index {}",
                    index_path.display()
                )
            })?;
        Some(store)
    } else if st_path.is_file() {
        let mut store = TensorStore::default();
        store
            .load_safetensors_lazy_file(&st_path)
            .with_context(|| format!("Failed to load SafeTensors weights {}", st_path.display()))?;
        Some(store)
    } else {
        None
    };
    import_hf_config_json(&cfg_str, weights)
}

/// A-to-B HuggingFace Config Import Translator (`Text(config.json) -> Ir(Module)`).
#[derive(Default)]
pub struct HfConfigImportTranslator;

impl crate::Translator for HfConfigImportTranslator {
    fn name(&self) -> &str {
        "import-hf-config"
    }

    fn input_kind(&self) -> &'static str {
        "text"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let json = input.into_text()?;
        let module = import_hf_config_json(&json, None)?;
        Ok(crate::Payload::Ir(Box::new(module)))
    }
}
