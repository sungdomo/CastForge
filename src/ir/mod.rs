//! Core MLIR-compatible Dual-Plane Intermediate Representation (`castforge::ir`).
//!
//! Core SSA IR types, parser/printer, `TensorStore`, format importers/exporters, structural
//! hashing, and progressive `LoopModule` structures are provided by the standalone `castforge-ir`
//! crate and re-exported here alongside graph visualization ([`viz`]).

pub use castforge_ir::*;
pub use castforge_ir::{
    bytecode, diagnostic, formats, hash, kv_layout, loops, mlir, parser, printer, stablehlo,
    tensor_store, translator,
};

pub mod viz;

pub use viz::{
    GraphEdgeJson, GraphInitializerJson, GraphJson, GraphNodeJson, IrDiffTranslator,
    SharedTimelineFrame, SnapshotIrTranslator, TimelineFrame, TimelineSnapshot, VizFormat,
    VizTranslator, build_graph_json, diff_mlir_hunks, diff_mlir_strings, diff_modules, render_dot,
    render_json, render_mermaid, render_module, render_shared_timeline_html, render_timeline_html,
};
