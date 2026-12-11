//! Property-based fuzzing, random pass-order invariance, and pass idempotency
//! tests across synthesized StableHLO DAGs.

use castforge::codegen::verify_module_numerics;
use castforge::ir::{parse_mlir, print_mlir};
use castforge::passes::{PassManager, PassRegistry};

/// Simple deterministic SplitMix64 PRNG for reproducible fuzzing without external crates.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// Synthesizes a random valid 2D `tensor<2x4xf32>` StableHLO DAG with `num_steps` operations.
fn synthesize_random_dag(rng: &mut Rng, num_steps: usize) -> String {
    let mut lines = vec![
        "module @fuzz_dag {".to_string(),
        "  func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>, %w: tensor<4x4xf32>) \
         -> tensor<2x4xf32> {"
            .to_string(),
        "    %c0 = stablehlo.constant dense<0.0> : tensor<2x4xf32>".to_string(),
        "    %c1 = stablehlo.constant dense<1.0> : tensor<2x4xf32>".to_string(),
        "    %ch = stablehlo.constant dense<0.5> : tensor<2x4xf32>".to_string(),
    ];

    let mut pool = vec![
        "%x".to_string(),
        "%y".to_string(),
        "%c0".to_string(),
        "%c1".to_string(),
        "%ch".to_string(),
    ];

    for step in 0..num_steps {
        let v = format!("%v{step}");
        let lhs = pool[rng.gen_range(pool.len())].clone();
        let rhs = pool[rng.gen_range(pool.len())].clone();
        match rng.gen_range(9) {
            0 => {
                lines.push(format!(
                    "    {v} = stablehlo.add {lhs}, {rhs} : tensor<2x4xf32>"
                ));
            }
            1 => {
                lines.push(format!(
                    "    {v} = stablehlo.subtract {lhs}, {rhs} : tensor<2x4xf32>"
                ));
            }
            2 => {
                lines.push(format!(
                    "    {v} = stablehlo.multiply {lhs}, {rhs} : tensor<2x4xf32>"
                ));
            }
            3 => {
                lines.push(format!(
                    "    {v} = stablehlo.maximum {lhs}, %c0 : tensor<2x4xf32>"
                ));
            }
            4 => {
                lines.push(format!("    {v} = stablehlo.tanh {lhs} : tensor<2x4xf32>"));
            }
            5 => {
                lines.push(format!("    {v} = stablehlo.abs {lhs} : tensor<2x4xf32>"));
            }
            6 => {
                // Double transpose back-to-back (canonicalizable to identity)
                let t = format!("%t{step}");
                lines.push(format!(
                    "    {t} = stablehlo.transpose {lhs}, dims = [1, 0] \
                     : (tensor<2x4xf32>) -> tensor<4x2xf32>"
                ));
                lines.push(format!(
                    "    {v} = stablehlo.transpose {t}, dims = [1, 0] \
                     : (tensor<4x2xf32>) -> tensor<2x4xf32>"
                ));
            }
            7 => {
                // Double reshape back-to-back (canonicalizable to identity)
                let r = format!("%r{step}");
                lines.push(format!(
                    "    {r} = stablehlo.reshape {lhs} : (tensor<2x4xf32>) -> tensor<8xf32>"
                ));
                lines.push(format!(
                    "    {v} = stablehlo.reshape {r} : (tensor<8xf32>) -> tensor<2x4xf32>"
                ));
            }
            _ => {
                // Matmul with %w: (2x4) x (4x4) -> (2x4)
                lines.push(format!(
                    "    {v} = stablehlo.dot_general {lhs}, %w, contracting_dims = [1] x [0] \
                     : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>"
                ));
            }
        }
        pool.push(v);
    }

    let last = pool.last().unwrap();
    lines.push(format!("    func.return {last} : tensor<2x4xf32>"));
    lines.push("  }".to_string());
    lines.push("}".to_string());
    lines.join("\n")
}

#[test]
fn test_random_dag_pass_order_numerical_invariance() {
    let registry = PassRegistry::with_builtin_passes();
    let candidate_passes = [
        "simplify-algebraic",
        "fold-views",
        "cse",
        "dce",
        "fuse-elementwise",
        "fuse-matmul-epilogue",
        "fuse-fma",
        "decompose-composites",
        "topological-sort",
        "normalize-ssa",
        "schedule-loops",
        "optimize-memory",
        "strip-attributes",
    ];

    for seed in 1..=30u64 {
        let mut rng = Rng::new(seed);
        let mlir = synthesize_random_dag(&mut rng, 10 + (seed as usize % 8));
        let orig = parse_mlir(&mlir).expect("parse synthesized DAG");
        orig.verify().expect("verify synthesized DAG");

        // Pick a random sequence of 6 passes + verify-shapes
        let mut chosen = Vec::with_capacity(7);
        for _ in 0..6 {
            chosen.push(candidate_passes[rng.gen_range(candidate_passes.len())]);
        }
        chosen.push("verify-shapes");
        let pipeline = chosen.join(",");

        let mut transformed = orig.clone();
        let mut pm = PassManager::from_pipeline_str(&registry, &pipeline)
            .unwrap_or_else(|e| panic!("seed {seed} pipeline `{pipeline}` build failed: {e}"));
        pm.run(&mut transformed)
            .unwrap_or_else(|e| panic!("seed {seed} pipeline `{pipeline}` run failed: {e}"));
        transformed.verify().expect("verify transformed DAG");

        // Also verify parser/printer round-trip on the transformed module
        let printed = print_mlir(&transformed);
        let reparsed = parse_mlir(&printed).expect("reparse transformed DAG");
        reparsed.verify().expect("verify reparsed DAG");

        let rep = verify_module_numerics(&orig, &reparsed, 1e-3)
            .unwrap_or_else(|e| panic!("seed {seed} numerics eval failed: {e}"));
        assert!(
            rep.passed,
            "seed {seed} `{pipeline}` drift: max_abs={}\nOrig:\n{mlir}\nOpt:\n{printed}",
            rep.max_abs_diff
        );
    }
}

#[test]
fn test_pass_fixed_point_idempotency() {
    let registry = PassRegistry::with_builtin_passes();
    let idempotent_passes = [
        "dce",
        "cse",
        "fold-views",
        "simplify-algebraic(mode=constants)",
        "topological-sort",
        "topological-sort(schedule=min_memory)",
        "fuse-rmsnorm",
        "fuse-layernorm",
        "fuse-softmax",
        "fuse-swiglu",
        "fuse-matmul-epilogue",
        "decompose-composites",
        "tile-loops",
        "permute-loops",
        "unroll-loops",
        "vectorize-loops",
        "pad-for-tiling",
        "strip-debuginfo",
        "strip-attributes",
    ];

    let mut rng = Rng::new(2026);
    let mlir = synthesize_random_dag(&mut rng, 14);
    let base_mod = parse_mlir(&mlir).expect("parse base DAG");

    for pass_spec in idempotent_passes {
        let mut m = base_mod.clone();
        let mut pm = PassManager::from_pipeline_str(&registry, pass_spec)
            .unwrap_or_else(|e| panic!("build `{pass_spec}` failed: {e}"));

        // Run #1 brings `m` to the pass's target state
        let _ = pm.run(&mut m).expect("first pass run");
        m.verify().expect("verify after first run");
        let printed1 = print_mlir(&m);

        // Run #2 on the already-transformed module must report `changed == false`
        // and leave printed IR identical.
        let res2 = pm.run(&mut m).expect("second pass run");
        assert!(
            !res2[0].changed,
            "expected pass `{pass_spec}` to be idempotent on second run, but changed=true"
        );
        assert_eq!(
            printed1,
            print_mlir(&m),
            "expected pass `{pass_spec}` printed IR to be unchanged on second run"
        );
    }
}

/// Synthesizes a live multi-shape DAG (`tensor<2x4xf32>` + `tensor<2x2x4xf32>`) where every
/// generated operation contributes to the final result (preventing trivial DCE elimination).
fn synthesize_live_multi_shape_dag(rng: &mut Rng, num_steps: usize) -> String {
    let mut lines = vec![
        "module @live_multi_fuzz {".to_string(),
        "  func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>, %w: tensor<4x4xf32>) \
         -> tensor<2x4xf32> {"
            .to_string(),
        "    %z = stablehlo.constant dense<0.0> : tensor<f32>".to_string(),
        "    %scale = stablehlo.constant dense<0.125> : tensor<2x4xf32>".to_string(),
        "    %acc0 = stablehlo.add %x, %y : tensor<2x4xf32>".to_string(),
    ];

    let mut pool = vec!["%x".to_string(), "%y".to_string(), "%acc0".to_string()];
    let mut acc_var = "%acc0".to_string();

    for step in 0..num_steps {
        let cur = format!("%s{step}");
        let a = pool[rng.gen_range(pool.len())].clone();
        let b = pool[rng.gen_range(pool.len())].clone();
        match rng.gen_range(5) {
            0 => {
                // 3D broadcast [2, 4] -> [2, 2, 4], tanh, then reduce middle axis back to [2, 4]
                let b3 = format!("%b3_{step}");
                let t3 = format!("%t3_{step}");
                lines.push(format!(
                    "    {b3} = stablehlo.broadcast_in_dim {a}, dims = [0, 2] \
                     : (tensor<2x4xf32>) -> tensor<2x2x4xf32>"
                ));
                lines.push(format!(
                    "    {t3} = stablehlo.tanh {b3} : tensor<2x2x4xf32>"
                ));
                lines.push(format!(
                    "    {cur} = stablehlo.reduce {t3}, %z \
                     {{dimensions = [1], reducer = \"stablehlo.add\"}} \
                     : (tensor<2x2x4xf32>, tensor<f32>) -> tensor<2x4xf32>"
                ));
            }
            1 => {
                // Transpose + dot_general [2,4] x [4,4]
                let tr = format!("%tr_{step}");
                let tr2 = format!("%tr2_{step}");
                lines.push(format!(
                    "    {tr} = stablehlo.transpose {a}, dims = [1, 0] \
                     : (tensor<2x4xf32>) -> tensor<4x2xf32>"
                ));
                lines.push(format!(
                    "    {tr2} = stablehlo.transpose {tr}, dims = [1, 0] \
                     : (tensor<4x2xf32>) -> tensor<2x4xf32>"
                ));
                lines.push(format!(
                    "    {cur} = stablehlo.dot_general {tr2}, %w, contracting_dims = [1] x [0] \
                     : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>"
                ));
            }
            2 => {
                // Reshape [2, 4] -> [4, 2] -> [2, 4] + elementwise scale
                let rs = format!("%rs_{step}");
                let rs2 = format!("%rs2_{step}");
                lines.push(format!(
                    "    {rs} = stablehlo.reshape {a} : (tensor<2x4xf32>) -> tensor<4x2xf32>"
                ));
                lines.push(format!(
                    "    {rs2} = stablehlo.reshape {rs} : (tensor<4x2xf32>) -> tensor<2x4xf32>"
                ));
                lines.push(format!(
                    "    {cur} = stablehlo.multiply {rs2}, %scale : tensor<2x4xf32>"
                ));
            }
            3 => {
                // Elementwise arithmetic + reverse along axis 1
                let neg = format!("%neg_{step}");
                lines.push(format!(
                    "    {neg} = stablehlo.negate {b} : tensor<2x4xf32>"
                ));
                lines.push(format!(
                    "    {cur} = \"stablehlo.reverse\"({neg}) {{dimensions = array<i64: 1>}} \
                     : (tensor<2x4xf32>) -> tensor<2x4xf32>"
                ));
            }
            _ => {
                lines.push(format!(
                    "    {cur} = stablehlo.multiply {a}, {b} : tensor<2x4xf32>"
                ));
            }
        }
        // Fold every step directly into live accumulator
        let next_acc = format!("%acc_{step}");
        let clamped = format!("%clamped_{step}");
        lines.push(format!(
            "    {clamped} = stablehlo.multiply {cur}, %scale : tensor<2x4xf32>"
        ));
        lines.push(format!(
            "    {next_acc} = stablehlo.add {acc_var}, {clamped} : tensor<2x4xf32>"
        ));
        pool.push(cur);
        acc_var = next_acc;
    }

    lines.push(format!("    func.return {acc_var} : tensor<2x4xf32>"));
    lines.push("  }".to_string());
    lines.push("}".to_string());
    lines.join("\n")
}

#[test]
fn test_live_multi_shape_dag_numerical_and_roundtrip_invariance() {
    let registry = PassRegistry::with_builtin_passes();
    let candidate_passes = [
        "simplify-algebraic",
        "fold-views",
        "cse",
        "dce",
        "fuse-elementwise",
        "fuse-matmul-epilogue",
        "fuse-fma",
        "decompose-composites",
        "topological-sort",
        "normalize-ssa",
        "schedule-loops",
        "optimize-memory",
    ];

    for seed in 100..125u64 {
        let mut rng = Rng::new(seed);
        let mlir = synthesize_live_multi_shape_dag(&mut rng, 6 + (seed as usize % 5));
        let orig = parse_mlir(&mlir).expect("parse live multi-shape DAG");
        orig.verify_strict().expect("verify_strict orig DAG");

        let mut chosen = Vec::with_capacity(7);
        for _ in 0..6 {
            chosen.push(candidate_passes[rng.gen_range(candidate_passes.len())]);
        }
        chosen.push("verify-shapes");
        let pipeline = chosen.join(",");

        let mut transformed = orig.clone();
        let mut pm = PassManager::from_pipeline_str(&registry, &pipeline)
            .unwrap_or_else(|e| panic!("seed {seed} `{pipeline}` build failed: {e}"));
        pm.run(&mut transformed)
            .unwrap_or_else(|e| panic!("seed {seed} `{pipeline}` run failed: {e}"));

        transformed
            .verify_strict()
            .unwrap_or_else(|e| panic!("seed {seed} `{pipeline}` verify_strict failed: {e:?}"));
        assert_eq!(
            transformed.audit_orphans(),
            (0, 0),
            "seed {seed} `{pipeline}` left orphaned IR arenas"
        );

        let printed = print_mlir(&transformed);
        let reparsed = parse_mlir(&printed).expect("reparse transformed DAG");
        reparsed
            .verify_strict()
            .expect("verify_strict reparsed DAG");

        let rep = verify_module_numerics(&orig, &reparsed, 1e-3)
            .unwrap_or_else(|e| panic!("seed {seed} numerics eval failed: {e}"));
        assert!(
            rep.passed,
            "seed {seed} `{pipeline}` drift: max_abs={}\nOrig:\n{mlir}\nOpt:\n{printed}",
            rep.max_abs_diff
        );
    }
}

fn mutate_bytes(seed_bytes: &[u8], rng: &mut Rng, iter: usize) -> Vec<u8> {
    if seed_bytes.is_empty() {
        return Vec::new();
    }
    let mut out = seed_bytes.to_vec();
    match iter % 5 {
        0 => {
            // Truncate to a pseudo-random prefix
            let cut = rng.gen_range(out.len().max(1));
            out.truncate(cut);
        }
        1 => {
            // Flip 1..4 bytes
            let flips = 1 + rng.gen_range(4);
            for _ in 0..flips {
                let idx = rng.gen_range(out.len());
                out[idx] ^= (rng.next_u64() & 0xff) as u8;
            }
        }
        2 => {
            // Duplicate a small slice to create deeply nested / repeated tokens
            let start = rng.gen_range(out.len());
            let end = (start + 1 + rng.gen_range(8)).min(out.len());
            let frag = out[start..end].to_vec();
            let reps = 2 + rng.gen_range(8);
            for _ in 0..reps {
                let pos = rng.gen_range(out.len().max(1));
                out.splice(pos..pos, frag.iter().copied());
            }
        }
        3 => {
            // Splice pathological delimiter/size tokens
            let needles: [&[u8]; 4] = [
                b"tensor<999999999999xf32>",
                b"{{{{}}}}",
                b"\xff\xff\xff\xff",
                b"\x00\x00",
            ];
            let frag = needles[rng.gen_range(needles.len())];
            let pos = rng.gen_range(out.len().max(1));
            out.splice(pos..pos, frag.iter().copied());
        }
        _ => {
            // Corrupt first 8 bytes (magic/header lengths)
            let span = out.len().min(8);
            for item in out.iter_mut().take(span) {
                if rng.gen_range(2) == 0 {
                    *item = (rng.next_u64() & 0xff) as u8;
                }
            }
        }
    }
    out
}

#[test]
fn test_importers_and_parsers_mutation_fuzz_no_panic() {
    use castforge::ir::{import_gguf_bytes, import_onnx_json, import_safetensors_bytes};

    let mlir_seed = concat!(
        "module @fuzz_seed {\n",
        "  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
        "    %c = stablehlo.constant dense<1.0> : tensor<2x2xf32>\n",
        "    %y = stablehlo.add %x, %c : tensor<2x2xf32>\n",
        "    func.return %y : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let onnx_seed = r#"{
  "name": "seed",
  "inputs": [{"name": "x", "shape": [2, 2], "dtype": "f32"}],
  "nodes": [{"op_type": "Relu", "inputs": ["x"], "outputs": ["y"], "output_shape": [2, 2]}],
  "outputs": [{"name": "y", "shape": [2, 2], "dtype": "f32"}]
}"#;

    let mut gguf_seed = Vec::new();
    gguf_seed.extend_from_slice(b"GGUF");
    gguf_seed.extend_from_slice(&3u32.to_le_bytes());
    gguf_seed.extend_from_slice(&0u64.to_le_bytes());
    gguf_seed.extend_from_slice(&0u64.to_le_bytes());

    let st_header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut st_seed = Vec::new();
    st_seed.extend_from_slice(&(st_header.len() as u64).to_le_bytes());
    st_seed.extend_from_slice(st_header);
    st_seed.extend_from_slice(&[0u8; 8]);

    let mut rng = Rng::new(0x5eed_cafe_1234_u64);
    for i in 0..128usize {
        let mlir_mut =
            String::from_utf8_lossy(&mutate_bytes(mlir_seed.as_bytes(), &mut rng, i)).into_owned();
        let _ = parse_mlir(&mlir_mut);

        let onnx_mut =
            String::from_utf8_lossy(&mutate_bytes(onnx_seed.as_bytes(), &mut rng, i)).into_owned();
        let _ = import_onnx_json(&onnx_mut);

        let gguf_mut = mutate_bytes(&gguf_seed, &mut rng, i);
        let _ = import_gguf_bytes(&gguf_mut);

        let st_mut = mutate_bytes(&st_seed, &mut rng, i);
        let _ = import_safetensors_bytes(&st_mut);
    }
}
