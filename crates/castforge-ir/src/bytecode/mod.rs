//! Native pure-Rust MLIR bytecode (`.mlirbc`) reader, writer, and composable translators
//! (`castforge_ir::bytecode`).

pub mod encoding;
pub mod reader;
pub mod writer;

pub use encoding::{
    BytecodeError, BytecodeWriteOptions, DEFAULT_BYTECODE_VERSION, MAX_BYTECODE_VERSION,
    MIN_BYTECODE_VERSION, MLIR_BYTECODE_MAGIC, SectionId, is_mlir_bytecode,
};
pub use reader::{
    MlirBytecodeParseTranslator, MlirBytecodeReader, parse_mlir_bytecode,
    parse_mlir_bytecode_with_max_tensor_store,
};
pub use writer::{
    MlirBytecodeWriteTranslator, MlirBytecodeWriter, write_mlir_bytecode,
    write_mlir_bytecode_with_options, write_mlir_bytecode_with_report,
};
