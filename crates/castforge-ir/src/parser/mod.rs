//! Zero-C++ MLIR & StableHLO recursive-descent text parser and [`MlirParseTranslator`]
//! (`castforge_ir::parser`).

pub mod lexer;
pub mod mlir;

pub use self::lexer::Span;
pub(crate) use mlir::parse_attribute_value;
pub use mlir::{
    MAX_REGION_NESTING_DEPTH, MlirParseTranslator, MlirParser, ParseError, parse_mlir,
    parse_mlir_with_source_locations, parse_type,
};
