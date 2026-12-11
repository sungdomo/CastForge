#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = castforge_ir::import_safetensors_bytes(data);
});
