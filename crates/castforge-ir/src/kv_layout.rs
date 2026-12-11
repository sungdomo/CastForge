//! Engine KV-cache physical memory layout geometry and integer LCM helpers shared across
//! compiler fusion passes and serving subsystems.

/// Physical KV-cache memory layout handed to or emitted for a serving engine (vLLM, SGLang,
/// TensorRT-LLM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineKvFormat {
    /// `[2, num_blocks, block_size, num_heads, head_size]` (vLLM FlashAttention default NHD).
    Nhd,
    /// `[2, num_blocks, num_heads, block_size, head_size]` (vLLM FlashInfer / TRT-LLM HND).
    Hnd,
    /// `[num_blocks, num_layers, 2, block_size, num_heads, head_size]` (Cross-Layer bulk DMA).
    CrossLayer,
    /// `[num_blocks, block_size, kv_lora_rank]` (DeepSeek MLA compressed single-head latent KV).
    MlaLatent,
}

impl EngineKvFormat {
    /// Parses a layout identifier (`"nhd"`, `"hnd"`, `"cross_layer"`, `"mla"`).
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "hnd" | "flashinfer" => Self::Hnd,
            "cross_layer" | "cross-layer" | "cross" => Self::CrossLayer,
            "mla" | "mla_latent" | "latent" => Self::MlaLatent,
            _ => Self::Nhd,
        }
    }

    /// Canonical lowercase identifier for IR attributes and codegen.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Nhd => "nhd",
            Self::Hnd => "hnd",
            Self::CrossLayer => "cross_layer",
            Self::MlaLatent => "mla_latent",
        }
    }

    /// Returns `true` if a single KV pool block spans all layers (`CrossLayer`).
    pub fn is_cross_layer(&self) -> bool {
        matches!(self, Self::CrossLayer)
    }

    /// Returns `true` if `num_heads` precedes `block_size` (`Hnd`).
    pub fn is_hnd(&self) -> bool {
        matches!(self, Self::Hnd)
    }

    /// Returns `true` if K and V are compressed into a single latent vector (`MlaLatent`).
    pub fn is_mla(&self) -> bool {
        matches!(self, Self::MlaLatent)
    }

    /// Computes the physical tensor shape for this KV-cache layout.
    pub fn physical_shape(
        &self,
        num_layers: i64,
        num_blocks: i64,
        block_size: i64,
        num_heads: i64,
        head_size: i64,
    ) -> Vec<i64> {
        let nl = num_layers.max(1);
        let nb = num_blocks.max(1);
        let bs = block_size.max(1);
        let nh = num_heads.max(1);
        let hs = head_size.max(1);
        match self {
            Self::Nhd => vec![2, nb, bs, nh, hs],
            Self::Hnd => vec![2, nb, nh, bs, hs],
            Self::CrossLayer => vec![nb, nl, 2, bs, nh, hs],
            Self::MlaLatent => vec![nb, bs, hs],
        }
    }

    /// Synthesizes a linear index expression for addressing `(blk, layer, kv, tok, head, dim)`.
    pub fn index_expr(
        &self,
        blk: &str,
        layer: &str,
        kv: &str,
        tok: &str,
        head: &str,
        dim: &str,
    ) -> String {
        match self {
            Self::Nhd => {
                format!("((({kv} * NB + {blk}) * BS + {tok}) * NH + {head}) * HS + {dim}")
            }
            Self::Hnd => {
                format!("((({kv} * NB + {blk}) * NH + {head}) * BS + {tok}) * HS + {dim}")
            }
            Self::CrossLayer => format!(
                "(((({blk} * NL + {layer}) * 2 + {kv}) * BS + {tok}) * NH + {head}) * HS + {dim}"
            ),
            Self::MlaLatent => format!("({blk} * BS + {tok}) * HS + {dim}"),
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// Computes the checked least common multiple of two positive integers, returning `None` if either
/// is zero or if multiplication overflows `u64`.
pub fn checked_lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    (a / gcd_u64(a, b)).checked_mul(b)
}
