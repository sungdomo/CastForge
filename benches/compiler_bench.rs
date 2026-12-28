//! Zero-dependency compiler & codegen throughput benchmark suite (`cargo bench`).

use castforge::codegen::{
    CodegenTarget, LoopPass, OptimizeLoopIrPass, SimdIsa, TargetConfig, build_memory_plan,
    generate_code_multi_with_config, jit_execute_and_benchmark, lower_to_loop_ir,
};
use castforge::ir::{import_hf_config_json_with_options, parse_mlir, print_mlir};
use castforge::passes::{PassManager, PassRegistry};
use std::time::Instant;

fn llama_config_json(num_layers: usize) -> String {
    format!(
        r#"{{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": {num_layers},
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 128,
  "rms_norm_eps": 1e-5
}}"#
    )
}

fn bench_op<F: FnMut()>(name: &str, iters: usize, mut f: F) -> f64 {
    // Warmup
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let per_iter_us = elapsed.as_secs_f64() * 1e6 / (iters as f64);
    println!("{name:<48} | {iters:>4} iters | {per_iter_us:>9.2} us/iter");
    per_iter_us
}

fn main() {
    println!("============================================================================");
    println!("CastForge Compiler & Codegen Benchmark Suite");
    println!("============================================================================");

    let llama_8l_cfg = llama_config_json(8);
    let base_mod =
        import_hf_config_json_with_options(&llama_8l_cfg, None, true).expect("import 8L LLaMA");
    let mlir_text = print_mlir(&base_mod);
    let registry = PassRegistry::with_builtin_passes();

    bench_op("1. MLIR Parser + Printer Round-Trip (8L LLaMA)", 20, || {
        let m = parse_mlir(&mlir_text).unwrap();
        let s = print_mlir(&m);
        std::hint::black_box(s.len());
    });

    bench_op("2. Full O3 Optimization Pipeline (8L LLaMA)", 15, || {
        let mut m = base_mod.clone();
        let mut pm = PassManager::from_pipeline_str(&registry, "O3").unwrap();
        pm.run(&mut m).unwrap();
        std::hint::black_box(m.live_ops().len());
    });

    let mut opt_mod = base_mod;
    PassManager::from_pipeline_str(&registry, "O3")
        .unwrap()
        .run(&mut opt_mod)
        .unwrap();
    let cfg = TargetConfig::default();

    bench_op("3. Linear-Scan Arena Memory Planner (8L LLaMA)", 50, || {
        let plan = build_memory_plan(&opt_mod);
        std::hint::black_box(plan.total_activation_bytes);
    });

    bench_op(
        "4. Loop-IR Lowering + Polyhedral Opt (8L LLaMA)",
        30,
        || {
            let mut lm = lower_to_loop_ir(&opt_mod, &cfg);
            let mut opt = OptimizeLoopIrPass::default();
            let ch = opt.run(&mut lm);
            std::hint::black_box(ch);
        },
    );

    bench_op("5. Multi-Target Codegen (Rust/C/CUDA/WGSL/MSL)", 20, || {
        let outputs = generate_code_multi_with_config(
            &opt_mod,
            &[
                CodegenTarget::Rust,
                CodegenTarget::C,
                CodegenTarget::Cuda,
                CodegenTarget::Wgsl,
                CodegenTarget::Msl,
            ],
            &cfg,
        )
        .unwrap();
        for (_, code) in outputs {
            std::hint::black_box(code.len());
        }
    });

    // 6. Compiled Kernel Runtime & GFLOP/s (32x64 @ 64x64 GEMM on C99 & Rust)
    let gemm_mlir = r#"
module @gemm_bench {
  func.func @forward(%a: tensor<32x64xf32>, %b: tensor<64x64xf32>) -> tensor<32x64xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<32x64xf32>, tensor<64x64xf32>) -> tensor<32x64xf32>
    func.return %c : tensor<32x64xf32>
  }
}
"#;
    let gemm_mod = parse_mlir(gemm_mlir).expect("parse gemm_bench");
    let simd_cfg = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);
    let flops = (2u64 * 32 * 64 * 64) as f64;
    for (label, target) in [
        ("6a. C99 SIMD GEMM 32x64x64 Runtime", CodegenTarget::C),
        ("6b. Rust SIMD GEMM 32x64x64 Runtime", CodegenTarget::Rust),
    ] {
        match jit_execute_and_benchmark(&gemm_mod, target, &simd_cfg, 5, 30) {
            Ok(res) => {
                assert!(
                    res.max_abs_diff < 1e-3,
                    "{label} max_abs_diff={}",
                    res.max_abs_diff
                );
                let gflops = flops / (res.min_latency_ns.max(1.0) * 1e-9) / 1e9;
                println!(
                    "{label:<48} | min {:>7.2} us | {:>6.2} GFLOP/s",
                    res.min_latency_ns / 1e3,
                    gflops
                );
            }
            Err(e) => println!("{label:<48} | skipped: {e}"),
        }
    }

    let gemm128_mlir = r#"
module @gemm128_bench {
  func.func @forward(%a: tensor<128x128xf32>, %b: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    func.return %c : tensor<128x128xf32>
  }
}
"#;
    let gemm128_mod = parse_mlir(gemm128_mlir).expect("parse gemm128_bench");
    let tiled_simd_cfg = TargetConfig::cpu_tiled(32).with_simd_isa(SimdIsa::Avx2);
    let flops128 = (2u64 * 128 * 128 * 128) as f64;
    for (label, target, cfg) in [
        (
            "6c. C99 SIMD GEMM 128x128 Runtime",
            CodegenTarget::C,
            &simd_cfg,
        ),
        (
            "6d. C99 SIMD+Tile(32) GEMM 128x128 Runtime",
            CodegenTarget::C,
            &tiled_simd_cfg,
        ),
        (
            "6e. Rust SIMD GEMM 128x128 Runtime",
            CodegenTarget::Rust,
            &simd_cfg,
        ),
        (
            "6f. Rust SIMD+Tile(32) GEMM 128x128 Runtime",
            CodegenTarget::Rust,
            &tiled_simd_cfg,
        ),
    ] {
        match jit_execute_and_benchmark(&gemm128_mod, target, cfg, 5, 20) {
            Ok(res) => {
                assert!(
                    res.max_abs_diff < 1e-3,
                    "{label} max_abs_diff={}",
                    res.max_abs_diff
                );
                let gflops = flops128 / (res.min_latency_ns.max(1.0) * 1e-9) / 1e9;
                println!(
                    "{label:<48} | min {:>7.2} us | {:>6.2} GFLOP/s",
                    res.min_latency_ns / 1e3,
                    gflops
                );
            }
            Err(e) => println!("{label:<48} | skipped: {e}"),
        }
    }

    // 7. O3 Pipeline Compile-Time Scaling (8L / 32L / 64L LLaMA)
    println!("----------------------------------------------------------------------------");
    let mut us_8l = 0.0f64;
    let mut us_64l = 0.0f64;
    for (layers, iters) in [(8usize, 10usize), (32usize, 4usize), (64usize, 2usize)] {
        let cfg_json = llama_config_json(layers);
        let layer_mod = import_hf_config_json_with_options(&cfg_json, None, true)
            .expect("import LLaMA scaling");
        let label = format!("7. O3 Pipeline Scaling ({layers:>2}L LLaMA)");
        let us = bench_op(&label, iters, || {
            let mut m = layer_mod.clone();
            let mut pm = PassManager::from_pipeline_str(&registry, "O3").unwrap();
            pm.run(&mut m).unwrap();
            std::hint::black_box(m.live_ops().len());
        });
        let mut verified_mod = layer_mod;
        PassManager::from_pipeline_str(&registry, "O3")
            .unwrap()
            .run(&mut verified_mod)
            .unwrap();
        assert!(verified_mod.verify_strict().is_ok());
        assert_eq!(verified_mod.audit_orphans(), (0, 0));
        println!(
            "   -> {layers:>2}L: {:>8.2} us/layer ({} live ops)",
            us / (layers as f64),
            verified_mod.live_ops().len()
        );
        if layers == 8 {
            us_8l = us;
        } else if layers == 64 {
            us_64l = us;
        }
    }
    if us_8l > 0.0 {
        println!(
            "   -> 64L / 8L scaling ratio: {:.2}x (ideal linear = 8.00x, quadratic = 64.00x)",
            us_64l / us_8l
        );
    }

    println!("============================================================================");
}
