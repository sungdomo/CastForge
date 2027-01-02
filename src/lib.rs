//! CastForge: Zero-C++ MLIR & StableHLO compiler in pure Rust with 120 graph optimization,
//! fusion, quantization, and weight-surgery passes and standalone CPU/GPU codegen.

#[cfg(feature = "cli")]
pub mod cli;
pub mod codegen;
pub mod diagnostics;
pub mod ffi;
pub mod ir;
pub mod passes;
pub(crate) mod suggest;

pub use ir::{formats, parser, printer, stablehlo, viz};
pub use passes::normalize::verify;
