//! Optional serving KV-cache codecs and security utilities re-exported from `castforge-serving`.

pub use castforge_serving::*;

pub use crate::passes::fuse::{
    EngineKvFormat, InjectKvCachePass, JengaPoolGeometry, KvAttentionMaskKind, KvLayerGroup,
    KvPageSpec, LowerFlashDecodingPass, LowerPagedAttentionPass, LowerTreeAttentionPass,
    analyze_kv_layer_groups, fuse_reshape_epilogue, longest_full_attention_hit,
    longest_joint_prefix_hit, longest_sliding_window_hit, plan_jenga_kv_geometry,
};
