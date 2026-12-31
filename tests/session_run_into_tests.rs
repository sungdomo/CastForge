//! Integration, safety, and zero-allocation tests for `castforge_session_run_into`.

use castforge::ffi::{
    CastForgeDType, CastForgeSession, CastForgeTensor, castforge_free_string,
    castforge_free_tensors, castforge_session_create, castforge_session_destroy,
    castforge_session_run, castforge_session_run_into,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAllocator;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

fn is_tracking_current_thread() -> bool {
    TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if is_tracking_current_thread() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if is_tracking_current_thread() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if is_tracking_current_thread() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct SessionGuard(*mut CastForgeSession);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        unsafe { castforge_session_destroy(self.0) };
    }
}

fn take_c_string(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null(), "expected non-null C error string");
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("utf8 error string")
        .to_string();
    unsafe { castforge_free_string(ptr) };
    s
}

fn create_session(mlir: &str, func: &str, config_json: &str) -> SessionGuard {
    let mlir_c = CString::new(mlir).expect("mlir cstr");
    let func_c = CString::new(func).expect("func cstr");
    let cfg_c = CString::new(config_json).expect("cfg cstr");
    let mut sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            func_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess,
            &raw mut err,
        )
    };
    assert_eq!(
        rc,
        0,
        "castforge_session_create failed: {}",
        if err.is_null() {
            String::new()
        } else {
            take_c_string(err)
        }
    );
    assert!(!sess.is_null());
    SessionGuard(sess)
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn run_allocating(session: *const CastForgeSession, inputs: &[CastForgeTensor]) -> Vec<Vec<u8>> {
    let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
    let mut out_count: usize = 0;
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run(
            session,
            inputs.as_ptr(),
            inputs.len(),
            &raw mut out_ptr,
            &raw mut out_count,
            &raw mut err,
        )
    };
    assert_eq!(
        rc,
        0,
        "castforge_session_run failed: {}",
        if err.is_null() {
            String::new()
        } else {
            take_c_string(err)
        }
    );
    let mut results = Vec::with_capacity(out_count);
    let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_count) };
    for t in slice {
        if t.byte_len == 0 {
            results.push(Vec::new());
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(t.data, t.byte_len) };
            results.push(bytes.to_vec());
        }
    }
    unsafe { castforge_free_tensors(out_ptr, out_count) };
    results
}

const ADD_MLIR: &str = r#"
module @add_mod {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

const MULTI_OUT_MLIR: &str = r#"
module @multi_mod {
  func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %s = stablehlo.add %a, %b : tensor<4xf32>
    %p = stablehlo.multiply %a, %b : tensor<4xf32>
    func.return %s, %p : tensor<4xf32>, tensor<4xf32>
  }
}
"#;

const ZERO_BYTE_MLIR: &str = r#"
module @zero_mod {
  func.func @id_zero(%x: tensor<0x4xf32>) -> tensor<0x4xf32> {
    func.return %x : tensor<0x4xf32>
  }
}
"#;

const DYNAMIC_ADD_MLIR: &str = r#"
module @dyn_mod {
  func.func @dyn_add(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
    %c = stablehlo.add %a, %b : tensor<?xf32>
    func.return %c : tensor<?xf32>
  }
}
"#;

#[test]
fn test_compiled_run_into_zero_allocations_in_steady_state() {
    let sess = create_session(
        MULTI_OUT_MLIR,
        "add_mul",
        r#"{"execution_mode":"compiled"}"#,
    );
    let mut a_vals = [1.0f32, 2.0, 3.0, 4.0];
    let mut b_vals = [10.0f32, 20.0, 30.0, 40.0];
    let mut out_sum = [999.0f32; 4];
    let mut out_prod = [999.0f32; 4];
    let mut shape = [4i64];

    let inputs = [
        CastForgeTensor {
            data: a_vals.as_mut_ptr().cast::<u8>(),
            byte_len: size_of_val(&a_vals),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: b_vals.as_mut_ptr().cast::<u8>(),
            byte_len: size_of_val(&b_vals),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let mut outputs = [
        CastForgeTensor {
            data: out_sum.as_mut_ptr().cast::<u8>(),
            byte_len: size_of_val(&out_sum),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: out_prod.as_mut_ptr().cast::<u8>(),
            byte_len: size_of_val(&out_prod),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];

    let expected = run_allocating(sess.0, &inputs);

    // Warmup call.
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            &raw mut err,
        )
    };
    assert_eq!(rc, 0);
    assert!(err.is_null());

    // Measure allocations across 100 steady-state invocations on this thread only.
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|flag| flag.set(true));
    for _ in 0..100 {
        let rc = unsafe {
            castforge_session_run_into(
                sess.0,
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
                &raw mut err,
            )
        };
        assert_eq!(rc, 0);
    }
    TRACK_THIS_THREAD.with(|flag| flag.set(false));

    assert_eq!(
        ALLOC_CALLS.load(Ordering::SeqCst),
        0,
        "steady-state compiled castforge_session_run_into must perform zero heap allocations"
    );
    assert_eq!(
        ALLOC_BYTES.load(Ordering::SeqCst),
        0,
        "steady-state compiled castforge_session_run_into must allocate zero bytes"
    );
    assert_eq!(out_sum.to_vec(), le_bytes_to_f32(&expected[0]));
    assert_eq!(out_prod.to_vec(), le_bytes_to_f32(&expected[1]));
}

#[test]
fn test_run_into_equivalence_across_modes_multi_output_and_zero_byte() {
    let mut a_bytes = f32_to_le_bytes(&[1.5, -2.0, 3.25, 4.0]);
    let mut b_bytes = f32_to_le_bytes(&[0.5, 5.0, -1.25, 2.0]);
    let mut shape = [4i64];
    let inputs = [
        CastForgeTensor {
            data: a_bytes.as_mut_ptr(),
            byte_len: a_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: b_bytes.as_mut_ptr(),
            byte_len: b_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];

    for mode in [
        r#"{"execution_mode":"interpreter"}"#,
        r#"{"execution_mode":"compiled"}"#,
    ] {
        let sess = create_session(MULTI_OUT_MLIR, "add_mul", mode);
        let expected = run_allocating(sess.0, &inputs);
        let mut out0 = vec![0xAAu8; 16];
        let mut out1 = vec![0x55u8; 16];
        let mut outputs = [
            CastForgeTensor {
                data: out0.as_mut_ptr(),
                byte_len: out0.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: out1.as_mut_ptr(),
                byte_len: out1.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                sess.0,
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "mode {mode} failed");
        assert!(err.is_null());
        assert_eq!(out0, expected[0]);
        assert_eq!(out1, expected[1]);
    }

    // Zero-byte tensor with null data pointers across interpreter and compiled modes.
    let mut zero_shape = [0i64, 4i64];
    let zero_in = [CastForgeTensor {
        data: std::ptr::null_mut(),
        byte_len: 0,
        shape: zero_shape.as_mut_ptr(),
        rank: 2,
        dtype: CastForgeDType::F32 as i32,
    }];
    let mut zero_out = [CastForgeTensor {
        data: std::ptr::null_mut(),
        byte_len: 0,
        shape: zero_shape.as_mut_ptr(),
        rank: 2,
        dtype: CastForgeDType::F32 as i32,
    }];
    for mode in [
        r#"{"execution_mode":"interpreter"}"#,
        r#"{"execution_mode":"compiled"}"#,
    ] {
        let sess = create_session(ZERO_BYTE_MLIR, "id_zero", mode);
        let expected = run_allocating(sess.0, &zero_in);
        assert_eq!(expected.len(), 1);
        assert!(expected[0].is_empty());

        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                sess.0,
                zero_in.as_ptr(),
                zero_in.len(),
                zero_out.as_mut_ptr(),
                zero_out.len(),
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "zero-byte mode {mode} failed");
        assert!(err.is_null());
    }

    // Dynamic shape-JIT compiled mode with two distinct runtime shapes.
    let dyn_sess = create_session(
        DYNAMIC_ADD_MLIR,
        "dyn_add",
        r#"{"execution_mode":"compiled"}"#,
    );
    for len in [3usize, 6usize] {
        let a_vals: Vec<f32> = (0..len).map(|i| i as f32 + 1.0).collect();
        let b_vals: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 10.0).collect();
        let mut a_buf = f32_to_le_bytes(&a_vals);
        let mut b_buf = f32_to_le_bytes(&b_vals);
        let mut out_buf = vec![0u8; len * 4];
        let mut dyn_shape = [len as i64];
        let dyn_in = [
            CastForgeTensor {
                data: a_buf.as_mut_ptr(),
                byte_len: a_buf.len(),
                shape: dyn_shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_buf.as_mut_ptr(),
                byte_len: b_buf.len(),
                shape: dyn_shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut dyn_out = [CastForgeTensor {
            data: out_buf.as_mut_ptr(),
            byte_len: out_buf.len(),
            shape: dyn_shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        }];
        let expected = run_allocating(dyn_sess.0, &dyn_in);
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                dyn_sess.0,
                dyn_in.as_ptr(),
                dyn_in.len(),
                dyn_out.as_mut_ptr(),
                dyn_out.len(),
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "shape-JIT len={len} failed");
        assert!(err.is_null());
        assert_eq!(out_buf, expected[0]);
    }
}

#[test]
fn test_run_into_safety_validation_and_overlap_rejection() {
    let sess = create_session(
        MULTI_OUT_MLIR,
        "add_mul",
        r#"{"execution_mode":"compiled"}"#,
    );
    let mut a_bytes = f32_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let mut b_bytes = f32_to_le_bytes(&[5.0, 6.0, 7.0, 8.0]);
    let mut shape = [4i64];
    let inputs = [
        CastForgeTensor {
            data: a_bytes.as_mut_ptr(),
            byte_len: a_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: b_bytes.as_mut_ptr(),
            byte_len: b_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let mut out0 = vec![0u8; 16];
    let mut out1 = vec![0u8; 16];
    let mut valid_outputs = [
        CastForgeTensor {
            data: out0.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: out1.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];

    // 1. Null session pointer.
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            std::ptr::null(),
            inputs.as_ptr(),
            inputs.len(),
            valid_outputs.as_mut_ptr(),
            valid_outputs.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("Null pointer"));

    // 2. Null outputs pointer with non-zero num_outputs.
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            std::ptr::null_mut(),
            2,
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("Null outputs pointer"));

    // 3. Wrong output count.
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            valid_outputs.as_mut_ptr(),
            1,
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("Expected 2 output"));

    // 4. Null output data pointer for non-empty tensor.
    let mut bad_null_data = valid_outputs;
    bad_null_data[1].data = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            bad_null_data.as_mut_ptr(),
            bad_null_data.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("null data pointer"));

    // 5. Mismatched output dtype.
    let mut bad_dtype = valid_outputs;
    bad_dtype[0].dtype = CastForgeDType::I32 as i32;
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            bad_dtype.as_mut_ptr(),
            bad_dtype.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("dtype mismatch"));

    // 6. Mismatched output shape.
    let mut wrong_shape = [3i64];
    let mut bad_shape = valid_outputs;
    bad_shape[0].shape = wrong_shape.as_mut_ptr();
    bad_shape[0].byte_len = 12;
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            bad_shape.as_mut_ptr(),
            bad_shape.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("shape mismatch"));

    // 7. Wrong output byte length.
    let mut bad_len = valid_outputs;
    bad_len[0].byte_len = 8;
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            bad_len.as_mut_ptr(),
            bad_len.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("byte length mismatch"));

    // 8. Overlapping distinct output buffers (partial overlap).
    let mut shared = vec![0u8; 24];
    let mut overlapping = [
        CastForgeTensor {
            data: shared.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: unsafe { shared.as_mut_ptr().add(8) },
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            overlapping.as_mut_ptr(),
            overlapping.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0);
    assert!(take_c_string(err).contains("overlap"));
}

#[test]
fn test_run_into_unaligned_output_and_input_output_aliasing() {
    let mut shape = [4i64];

    for mode in [
        r#"{"execution_mode":"compiled"}"#,
        r#"{"execution_mode":"interpreter"}"#,
    ] {
        let sess = create_session(ADD_MLIR, "add", mode);
        let mut a_bytes = f32_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut b_bytes = f32_to_le_bytes(&[10.0, 20.0, 30.0, 40.0]);
        let inputs = [
            CastForgeTensor {
                data: a_bytes.as_mut_ptr(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let expected = run_allocating(sess.0, &inputs);

        // Unaligned output buffer (1-byte offset from 8-byte aligned base) with sentinel guards.
        let mut backing = vec![0xEEu8; 24];
        let unaligned_offset = if backing.as_ptr().addr().is_multiple_of(4) {
            1
        } else {
            0
        };
        let mut unaligned_out = [CastForgeTensor {
            data: unsafe { backing.as_mut_ptr().add(unaligned_offset) },
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        }];
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                sess.0,
                inputs.as_ptr(),
                inputs.len(),
                unaligned_out.as_mut_ptr(),
                1,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "unaligned output failed in mode {mode}");
        assert!(err.is_null());
        assert_eq!(
            &backing[unaligned_offset..unaligned_offset + 16],
            expected[0]
        );
        if unaligned_offset > 0 {
            assert_eq!(backing[0], 0xEE);
        }
        assert_eq!(backing[unaligned_offset + 16], 0xEE);

        // Input-output aliasing: write output in-place into input `a` buffer.
        let mut aliased = f32_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let aliased_inputs = [
            CastForgeTensor {
                data: aliased.as_mut_ptr(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut aliased_outputs = [CastForgeTensor {
            data: aliased.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        }];
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                sess.0,
                aliased_inputs.as_ptr(),
                aliased_inputs.len(),
                aliased_outputs.as_mut_ptr(),
                1,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "aliased input/output failed in mode {mode}");
        assert!(err.is_null());
        assert_eq!(aliased, expected[0]);
    }
}

#[cfg(feature = "gpu-wgpu")]
#[test]
fn test_run_into_wgpu_equivalence_and_aliasing() {
    let mlir_c = CString::new(MULTI_OUT_MLIR).expect("mlir cstr");
    let func_c = CString::new("add_mul").expect("func cstr");
    let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("cfg cstr");
    let mut sess_ptr: *mut CastForgeSession = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            func_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess_ptr,
            &raw mut err,
        )
    };
    if rc != 0 {
        let msg = if err.is_null() {
            String::new()
        } else {
            take_c_string(err)
        };
        if msg.contains("No compatible GPU") || msg.contains("Vulkan") {
            return;
        }
        panic!("wgpu session creation failed unexpectedly: {msg}");
    }
    let sess = SessionGuard(sess_ptr);

    let mut a_bytes = f32_to_le_bytes(&[2.0, 4.0, 6.0, 8.0]);
    let mut b_bytes = f32_to_le_bytes(&[1.0, 3.0, 5.0, 7.0]);
    let mut shape = [4i64];
    let inputs = [
        CastForgeTensor {
            data: a_bytes.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: b_bytes.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let expected = run_allocating(sess.0, &inputs);

    // Direct outputs + input-output aliasing (output 0 aliases input `a`).
    let mut out1 = vec![0u8; 16];
    let mut outputs = [
        CastForgeTensor {
            data: a_bytes.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: out1.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            &raw mut err,
        )
    };
    assert_eq!(
        rc,
        0,
        "wgpu castforge_session_run_into failed: {}",
        if err.is_null() {
            String::new()
        } else {
            take_c_string(err)
        }
    );
    assert_eq!(a_bytes, expected[0]);
    assert_eq!(out1, expected[1]);
}

#[test]
fn test_interpreter_run_into_leaves_outputs_unmodified_on_narrowing_error() {
    let mlir = r#"
module @narrow_mod {
  func.func @mixed(%x: tensor<2xf32>, %y: tensor<2xi64>) -> (tensor<2xf32>, tensor<2xi64>) {
    func.return %x, %y : tensor<2xf32>, tensor<2xi64>
  }
}
"#;
    let sess = create_session(mlir, "mixed", r#"{"execution_mode":"interpreter"}"#);
    let mut x_bytes = f32_to_le_bytes(&[1.0, 2.0]);
    let mut y_bytes: Vec<u8> = [16_777_216i64, 16_777_217i64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut shape = [2i64];
    let inputs = [
        CastForgeTensor {
            data: x_bytes.as_mut_ptr(),
            byte_len: x_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: y_bytes.as_mut_ptr(),
            byte_len: y_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::I64 as i32,
        },
    ];
    let sentinel0 = vec![0xAAu8; 8];
    let sentinel1 = vec![0xBBu8; 16];
    let mut out0 = sentinel0.clone();
    let mut out1 = sentinel1.clone();
    let mut outputs = [
        CastForgeTensor {
            data: out0.as_mut_ptr(),
            byte_len: out0.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: out1.as_mut_ptr(),
            byte_len: out1.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::I64 as i32,
        },
    ];
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            &raw mut err,
        )
    };
    assert_ne!(rc, 0, "expected narrowing error");
    let msg = take_c_string(err);
    assert!(msg.contains("i64"), "unexpected error: {msg}");
    assert_eq!(out0, sentinel0, "output 0 buffer was partially modified");
    assert_eq!(out1, sentinel1, "output 1 buffer was partially modified");
}

#[test]
fn test_run_into_rejects_out_error_overlapping_output_buffer() {
    let sess = create_session(ADD_MLIR, "add", r#"{"execution_mode":"interpreter"}"#);
    let mut a_bytes = f32_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let mut b_bytes = f32_to_le_bytes(&[5.0, 6.0, 7.0, 8.0]);
    let mut shape = [4i64];
    let inputs = [
        CastForgeTensor {
            data: a_bytes.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: b_bytes.as_mut_ptr(),
            byte_len: 16,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let mut out_buf = vec![0u8; 16];
    let mut outputs = [CastForgeTensor {
        data: out_buf.as_mut_ptr(),
        byte_len: 16,
        shape: shape.as_mut_ptr(),
        rank: 1,
        dtype: CastForgeDType::F32 as i32,
    }];
    let overlapping_err = out_buf.as_mut_ptr().cast::<*mut c_char>();
    let rc = unsafe {
        castforge_session_run_into(
            sess.0,
            inputs.as_ptr(),
            inputs.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            overlapping_err,
        )
    };
    assert_ne!(rc, 0, "expected overlap rejection");
    let err_ptr = unsafe { *overlapping_err };
    let msg = take_c_string(err_ptr);
    assert!(msg.contains("overlaps"), "unexpected error: {msg}");
}

#[cfg(unix)]
#[test]
fn test_compiled_v3_openmp_run_into_honors_runtime_num_threads() {
    use castforge::codegen::sha256_hex;
    use castforge::ffi::{build_artifact_metadata, castforge_session_create_from_lib_with_config};
    use castforge::ir::parse_mlir;
    use std::process::Command;

    let cc = ["cc", "gcc", "clang"]
        .into_iter()
        .find(|bin| Command::new(bin).arg("--version").output().is_ok());
    let Some(cc_bin) = cc else {
        return;
    };

    let mlir = r#"
module @threads_probe {
  func.func @probe(%x: tensor<1xi32>) -> tensor<1xi32> {
    func.return %x : tensor<1xi32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse mlir");
    let mut meta = build_artifact_metadata(&module, Some("probe"), None).expect("metadata");
    meta.openmp_enabled = true;
    meta.session_abi_version = 3;

    let dir = std::env::temp_dir().join(format!(
        "cf_run_into_threads_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let c_path = dir.join("probe.c");
    let so_path = dir.join("libprobe.so");
    let meta_path = dir.join("libprobe.so.castforge.json");
    let c_src = format!(
        "#include <stdint.h>\n\
         void {sym}(const void *const *ins, void *const *outs) {{\n\
           (void)ins;\n\
           (void)outs;\n\
         }}\n\
         void {sym}__cf_session_entry(\n\
             const void *const *ins, void *const *outs, int32_t cf_num_threads) {{\n\
           (void)ins;\n\
           ((int32_t *)outs[0])[0] = cf_num_threads;\n\
         }}\n",
        sym = meta.symbol
    );
    std::fs::write(&c_path, c_src).expect("write c");
    let out = Command::new(cc_bin)
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .arg(&so_path)
        .arg(&c_path)
        .output()
        .expect("compile probe");
    assert!(
        out.status.success(),
        "compile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let so_bytes = std::fs::read(&so_path).expect("read so");
    meta.lib_sha256 = sha256_hex(&so_bytes);
    std::fs::write(
        &meta_path,
        serde_json::to_vec(&meta).expect("serialize meta"),
    )
    .expect("write meta");

    let lib_c = CString::new(so_path.to_string_lossy().as_ref()).expect("lib_c");
    let meta_c = CString::new(meta_path.to_string_lossy().as_ref()).expect("meta_c");
    for requested_threads in [1i32, 3i32] {
        let cfg_c = CString::new(format!(r#"{{"intra_op_num_threads":{requested_threads}}}"#))
            .expect("cfg_c");
        let mut sess_ptr: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create_from_lib_with_config(
                lib_c.as_ptr(),
                meta_c.as_ptr(),
                cfg_c.as_ptr(),
                &raw mut sess_ptr,
                &raw mut err,
            )
        };
        assert_eq!(
            rc,
            0,
            "create_from_lib_with_config failed: {}",
            if err.is_null() {
                String::new()
            } else {
                take_c_string(err)
            }
        );
        let sess = SessionGuard(sess_ptr);
        let mut in_buf = 0i32.to_le_bytes();
        let mut out_buf = (-1i32).to_le_bytes();
        let mut shape = [1i64];
        let inputs = [CastForgeTensor {
            data: in_buf.as_mut_ptr(),
            byte_len: 4,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::I32 as i32,
        }];
        let mut outputs = [CastForgeTensor {
            data: out_buf.as_mut_ptr(),
            byte_len: 4,
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::I32 as i32,
        }];
        let run_rc = unsafe {
            castforge_session_run_into(
                sess.0,
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
                &raw mut err,
            )
        };
        assert_eq!(
            run_rc,
            0,
            "castforge_session_run_into failed: {}",
            if err.is_null() {
                String::new()
            } else {
                take_c_string(err)
            }
        );
        assert_eq!(i32::from_le_bytes(out_buf), requested_threads);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
