//! HuggingFace `config.json` Transformer architecture importer (`llama`, `qwen2`, `mistral`,
//! `deepseek_v2`) into CastForge's Dual-Plane StableHLO IR (`Module` + `TensorStore`).

use super::sanitize_name;
use crate::{
    DType, Dim, Module, TensorEntry, TensorStore, TensorType, format_dense_f32_literal, parse_mlir,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const SUPPORTED_HF_MODEL_TYPES: &[&str] = &["llama", "qwen2", "mistral", "deepseek_v2"];

/// HuggingFace `config.json` Transformer model architecture specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelConfig {
    pub model_type: String,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_hf_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_hf_seq")]
    pub seq_len: i64,
}

fn default_hf_eps() -> f32 {
    1e-5
}
fn default_hf_seq() -> i64 {
    2
}

enum WeightLayout {
    Square,
    GqaKv {
        num_kv_heads: usize,
        head_dim: i64,
        repeat_factor: usize,
    },
    LinearTranspose,
}

fn format_expected_shapes(rows: i64, cols: i64, layout: &WeightLayout) -> String {
    match layout {
        WeightLayout::Square => format!("[{rows}, {cols}]"),
        WeightLayout::GqaKv {
            num_kv_heads,
            head_dim,
            ..
        } => {
            let kv_dim = (*num_kv_heads as i64) * *head_dim;
            format!("[{kv_dim}, {rows}], [{rows}, {kv_dim}], or [{rows}, {cols}]")
        }
        WeightLayout::LinearTranspose if rows != cols => {
            format!("[{cols}, {rows}] or [{rows}, {cols}]")
        }
        WeightLayout::LinearTranspose => format!("[{rows}, {cols}]"),
    }
}

/// Emits lazy StableHLO ops producing `%dst_ssa : tensor<{rows}x{cols}xf32>` from a weight tensor
/// kept lazily in `TensorStore` via `dense_resource<{key}>`.
///
/// Shape mismatches always fail (even when `allow_synthetic_weights` is `true`).
#[expect(clippy::too_many_arguments)]
fn emit_hf_weight(
    mlir: &mut String,
    store: &mut TensorStore,
    has_weights: bool,
    allow_synthetic_weights: bool,
    key: &str,
    dst_ssa: &str,
    rows: i64,
    cols: i64,
    layout: &WeightLayout,
    seed: usize,
) -> Result<()> {
    let target_dims = vec![Dim::Static(rows), Dim::Static(cols)];
    let entry_meta = store
        .get(key)
        .map(|e| (e.ty.shape.clone(), e.ty.dtype.clone()));

    let Some((stored_shape, stored_dtype)) = entry_meta else {
        if !allow_synthetic_weights {
            if has_weights {
                bail!("Missing required HuggingFace weight tensor `{key}`");
            } else {
                bail!(
                    "Missing required HuggingFace weight tensor `{key}` \
                     (no SafeTensors weights provided; pass `--synthetic-weights` to opt in \
                     to deterministic synthetic weights)"
                );
            }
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
            TensorType::new(target_dims.clone(), DType::F32),
            v.clone(),
        ));
        writeln!(
            mlir,
            "    {dst_ssa} = stablehlo.constant dense<{}> : tensor<{rows}x{cols}xf32>",
            format_dense_f32_literal(&v, &target_dims)
        )?;
        return Ok(());
    };

    let (d0, d1) = match stored_shape.as_slice() {
        [Dim::Static(a), Dim::Static(b)] => (*a, *b),
        _ => bail!(
            "HuggingFace weight tensor `{key}` has incompatible shape {stored_shape:?}, \
             expected {}",
            format_expected_shapes(rows, cols, layout)
        ),
    };

    // Determine lazy transformation pipeline: transpose [d0, d1] -> [d1, d0], then optional GQA.
    let (needs_transpose, gqa_expand) = match layout {
        WeightLayout::Square => {
            if d0 == rows && d1 == cols {
                (false, None)
            } else {
                bail!(
                    "HuggingFace weight tensor `{key}` has incompatible shape [{d0}, {d1}], \
                     expected [{rows}, {cols}]"
                );
            }
        }
        WeightLayout::LinearTranspose => {
            if d0 == rows && d1 == cols {
                (false, None)
            } else if d0 == cols && d1 == rows {
                (true, None)
            } else {
                bail!(
                    "HuggingFace weight tensor `{key}` has incompatible shape [{d0}, {d1}], \
                     expected {}",
                    format_expected_shapes(rows, cols, layout)
                );
            }
        }
        WeightLayout::GqaKv {
            num_kv_heads,
            head_dim,
            repeat_factor,
        } => {
            let kv_dim = (*num_kv_heads as i64) * *head_dim;
            if d0 == rows && d1 == cols {
                (false, None)
            } else if d0 == rows && d1 == kv_dim {
                (false, Some((*num_kv_heads, *head_dim, *repeat_factor)))
            } else if d0 == kv_dim && d1 == rows {
                (true, Some((*num_kv_heads, *head_dim, *repeat_factor)))
            } else {
                bail!(
                    "HuggingFace weight tensor `{key}` has incompatible shape [{d0}, {d1}], \
                     expected {}",
                    format_expected_shapes(rows, cols, layout)
                );
            }
        }
    };

    let needs_convert = stored_dtype != DType::F32;
    let total_steps = usize::from(needs_convert)
        + usize::from(needs_transpose)
        + usize::from(gqa_expand.is_some());

    let raw_ssa = if total_steps == 0 {
        dst_ssa.to_string()
    } else {
        format!("{dst_ssa}_raw")
    };
    writeln!(
        mlir,
        "    {raw_ssa} = stablehlo.constant dense_resource<{key}> \
         : tensor<{d0}x{d1}x{stored_dtype}>"
    )?;

    let mut cur_ssa = raw_ssa;
    let mut cur_r = d0;
    let mut cur_c = d1;

    if needs_convert {
        let next_ssa = if !needs_transpose && gqa_expand.is_none() {
            dst_ssa.to_string()
        } else {
            format!("{dst_ssa}_f32")
        };
        writeln!(
            mlir,
            "    {next_ssa} = stablehlo.convert {cur_ssa} \
             : (tensor<{cur_r}x{cur_c}x{stored_dtype}>) -> tensor<{cur_r}x{cur_c}xf32>"
        )?;
        cur_ssa = next_ssa;
    }

    if needs_transpose {
        let next_ssa = if gqa_expand.is_none() {
            dst_ssa.to_string()
        } else {
            format!("{dst_ssa}_tr")
        };
        let (tr_r, tr_c) = (cur_c, cur_r);
        writeln!(
            mlir,
            "    {next_ssa} = stablehlo.transpose {cur_ssa}, dims = [1, 0] \
             : (tensor<{cur_r}x{cur_c}xf32>) -> tensor<{tr_r}x{tr_c}xf32>"
        )?;
        cur_ssa = next_ssa;
        cur_r = tr_r;
        cur_c = tr_c;
    }

    if let Some((num_kv_heads, head_dim, repeat_factor)) = gqa_expand {
        let rs_ssa = format!("{dst_ssa}_gqa_rs");
        let bc_ssa = format!("{dst_ssa}_gqa_bc");
        writeln!(
            mlir,
            "    {rs_ssa} = stablehlo.reshape {cur_ssa} \
             : (tensor<{cur_r}x{cur_c}xf32>) \
             -> tensor<{cur_r}x{num_kv_heads}x1x{head_dim}xf32>"
        )?;
        writeln!(
            mlir,
            "    {bc_ssa} = stablehlo.broadcast_in_dim {rs_ssa}, dims = [0, 1, 2, 3] \
             : (tensor<{cur_r}x{num_kv_heads}x1x{head_dim}xf32>) \
             -> tensor<{cur_r}x{num_kv_heads}x{repeat_factor}x{head_dim}xf32>"
        )?;
        writeln!(
            mlir,
            "    {dst_ssa} = stablehlo.reshape {bc_ssa} \
             : (tensor<{cur_r}x{num_kv_heads}x{repeat_factor}x{head_dim}xf32>) \
             -> tensor<{rows}x{cols}xf32>"
        )?;
    }

    Ok(())
}

/// Synthesizes a multi-layer Transformer (`llama` / `qwen2` / `mistral` / `deepseek_v2`)
/// StableHLO [`Module`] + [`TensorStore`] from a HuggingFace `config.json` string and real
/// [`TensorStore`] weights.
///
/// Missing weights fail by default. Use [`import_hf_config_json_with_options`] with
/// `allow_synthetic_weights = true` to opt in to deterministic synthetic weights.
pub fn import_hf_config_json(config_json: &str, weights: Option<TensorStore>) -> Result<Module> {
    import_hf_config_json_with_options(config_json, weights, false)
}

/// Imports a multi-layer Transformer (`llama` / `qwen2` / `mistral` / `deepseek_v2`)
/// StableHLO [`Module`] + [`TensorStore`] from a HuggingFace `config.json` string, with an
/// explicit `allow_synthetic_weights` opt-in for deterministic fallback weights.
pub fn import_hf_config_json_with_options(
    config_json: &str,
    weights: Option<TensorStore>,
    allow_synthetic_weights: bool,
) -> Result<Module> {
    let cfg: HfModelConfig = serde_json::from_str(config_json)
        .context("Failed to parse HuggingFace config.json specification")?;
    if !SUPPORTED_HF_MODEL_TYPES.contains(&cfg.model_type.as_str()) {
        bail!(
            "Unsupported HuggingFace model_type `{}` (supported: {})",
            cfg.model_type,
            SUPPORTED_HF_MODEL_TYPES.join(", ")
        );
    }
    if cfg.hidden_size <= 0
        || cfg.intermediate_size <= 0
        || cfg.seq_len <= 0
        || cfg.hidden_size > 65_536
        || cfg.intermediate_size > 262_144
        || cfg.seq_len > 131_072
    {
        bail!(
            "HuggingFace config dimensions (hidden={}, inter={}, seq={}) are invalid \
             or exceed safety limits",
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.seq_len
        );
    }
    if !cfg.rms_norm_eps.is_finite() || cfg.rms_norm_eps <= 0.0 {
        bail!(
            "HuggingFace config rms_norm_eps={} must be finite and positive",
            cfg.rms_norm_eps
        );
    }
    if cfg.num_hidden_layers == 0 || cfg.num_hidden_layers > 256 {
        bail!(
            "HuggingFace config num_hidden_layers={} must be in 1..=256",
            cfg.num_hidden_layers
        );
    }
    if cfg.num_attention_heads == 0 {
        bail!("HuggingFace config num_attention_heads must be >= 1");
    }
    let num_heads_i64 = i64::try_from(cfg.num_attention_heads)
        .context("HuggingFace num_attention_heads overflows i64")?;
    if cfg.hidden_size % num_heads_i64 != 0 {
        bail!(
            "HuggingFace config hidden_size={} must be divisible by num_attention_heads={}",
            cfg.hidden_size,
            cfg.num_attention_heads
        );
    }
    let num_kv_heads = cfg.num_key_value_heads.unwrap_or(cfg.num_attention_heads);
    if num_kv_heads == 0 || !cfg.num_attention_heads.is_multiple_of(num_kv_heads) {
        bail!(
            "HuggingFace config num_key_value_heads={} must be >= 1 and divide \
             num_attention_heads={}",
            num_kv_heads,
            cfg.num_attention_heads
        );
    }

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let seq = cfg.seq_len;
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

    let layers = cfg.num_hidden_layers;
    let head_dim = h / num_heads_i64;
    let repeat_factor = cfg.num_attention_heads / num_kv_heads;
    let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
    let mod_name = sanitize_name(&format!("hf_{}", cfg.model_type));
    let mut store = weights.unwrap_or_default();

    let kv_layout = || {
        if repeat_factor > 1 {
            WeightLayout::GqaKv {
                num_kv_heads,
                head_dim,
                repeat_factor,
            }
        } else {
            WeightLayout::Square
        }
    };

    let mut mlir = String::new();
    writeln!(mlir, "module @{mod_name} {{")?;
    writeln!(
        mlir,
        "  func.func @forward(%x: tensor<{seq}x{h}xf32>) -> tensor<{seq}x{h}xf32> {{"
    )?;
    let mut cur = "%x".to_string();

    for l in 0..layers {
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.self_attn.q_proj.weight"),
            &format!("%wq{l}"),
            h,
            h,
            &WeightLayout::Square,
            l * 7 + 1,
        )?;
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            &format!("%wk{l}"),
            h,
            h,
            &kv_layout(),
            l * 7 + 2,
        )?;
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            &format!("%wv{l}"),
            h,
            h,
            &kv_layout(),
            l * 7 + 3,
        )?;
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &format!("%wo{l}"),
            h,
            h,
            &WeightLayout::Square,
            l * 7 + 4,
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
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.mlp.gate_proj.weight"),
            &format!("%wg{l}"),
            h,
            inter,
            &WeightLayout::LinearTranspose,
            l * 7 + 5,
        )?;
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.mlp.up_proj.weight"),
            &format!("%wu{l}"),
            h,
            inter,
            &WeightLayout::LinearTranspose,
            l * 7 + 6,
        )?;
        emit_hf_weight(
            &mut mlir,
            &mut store,
            has_external_weights,
            allow_synthetic_weights,
            &format!("model.layers.{l}.mlp.down_proj.weight"),
            &format!("%wd{l}"),
            inter,
            h,
            &WeightLayout::LinearTranspose,
            l * 7 + 7,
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

/// Imports a HuggingFace model directory containing `config.json` and
/// `model.safetensors.index.json` (sharded) or `model.safetensors` (single-file) weights
/// into a CastForge [`Module`] + lazily indexed [`TensorStore`].
///
/// Requires real weights by default. Use [`import_hf_model_dir_with_options`] with
/// `allow_synthetic_weights = true` to opt in to deterministic synthetic weights.
pub fn import_hf_model_dir(dir: impl AsRef<Path>) -> Result<Module> {
    import_hf_model_dir_with_options(dir, false)
}

/// Imports a HuggingFace model directory containing `config.json` and SafeTensors weights, with
/// an explicit `allow_synthetic_weights` opt-in for deterministic fallback weights.
pub fn import_hf_model_dir_with_options(
    dir: impl AsRef<Path>,
    allow_synthetic_weights: bool,
) -> Result<Module> {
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
    import_hf_config_json_with_options(&cfg_str, weights, allow_synthetic_weights)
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
        let module = import_hf_config_json_with_options(&json, None, true)?;
        Ok(crate::Payload::Ir(Box::new(module)))
    }
}
