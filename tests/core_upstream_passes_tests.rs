//! Unit tests for the 4 StableHLO optimization passes upstreamed into core `castforge::passes`:
//! `sink-transposes`, `flatten-elementwise`, `fuse-reshape-epilogue`, and
//! `promote-narrow-accumulators`.

use castforge::ir::{parse_mlir, print_mlir};
use castforge::passes::{
    FlattenElementwisePass, FuseReshapeEpiloguePass, Pass, PromoteNarrowAccumulatorsPass,
    SinkTransposesPass,
};

#[test]
fn test_sink_transposes_through_unary_and_binary() {
    let mlir = r#"
module @sink_test {
  func.func @f(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<4x2xf32> {
    %xt = stablehlo.transpose %x, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %yt = stablehlo.transpose %y, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %sum = stablehlo.add %xt, %yt : tensor<4x2xf32>
    %out = stablehlo.tanh %sum : tensor<4x2xf32>
    func.return %out : tensor<4x2xf32>
  }
}
"#;
    let mut m = parse_mlir(mlir).expect("parse");
    let res = SinkTransposesPass.run(&mut m).expect("sink-transposes");
    assert!(res.changed);
    let printed = print_mlir(&m);
    assert_eq!(printed.matches("stablehlo.transpose").count(), 1);
    assert!(m.verify().is_ok());
}

#[test]
fn test_flatten_elementwise_chains() {
    let mlir = r#"
module @flat_test {
  func.func @f(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %a = stablehlo.add %x, %y : tensor<2x4xf32>
    %b = stablehlo.tanh %a : tensor<2x4xf32>
    func.return %b : tensor<2x4xf32>
  }
}
"#;
    let mut m = parse_mlir(mlir).expect("parse");
    let res = FlattenElementwisePass
        .run(&mut m)
        .expect("flatten-elementwise");
    assert!(res.changed);
    let printed = print_mlir(&m);
    assert!(printed.contains("tensor<8xf32>"));
    assert!(m.verify().is_ok());
}

#[test]
fn test_fuse_reshape_epilogue_commutes_across_reshape() {
    let mlir = r#"
module @resh_ep {
  func.func @f(%a: tensor<2x4xf32>, %b: tensor<4x3xf32>) -> tensor<6xf32> {
    %mm = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
    %r = stablehlo.reshape %mm : (tensor<2x3xf32>) -> tensor<6xf32>
    %t = stablehlo.tanh %r : tensor<6xf32>
    func.return %t : tensor<6xf32>
  }
}
"#;
    let mut m = parse_mlir(mlir).expect("parse");
    let res = FuseReshapeEpiloguePass
        .run(&mut m)
        .expect("fuse-reshape-epilogue");
    assert!(res.changed);
    let printed = print_mlir(&m);
    assert!(printed.contains("stablehlo.reshape"));
    assert!(m.verify().is_ok());
}

#[test]
fn test_promote_narrow_accumulators_stamps_f32_acc() {
    let mlir = r#"
module @narrow_acc {
  func.func @f(%a: tensor<2x4xf16>, %b: tensor<4x3xf16>) -> tensor<2x3xf16> {
    %mm = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<2x4xf16>, tensor<4x3xf16>) -> tensor<2x3xf16>
    func.return %mm : tensor<2x3xf16>
  }
}
"#;
    let mut m = parse_mlir(mlir).expect("parse");
    let res = PromoteNarrowAccumulatorsPass
        .run(&mut m)
        .expect("promote-narrow-accumulators");
    assert!(res.changed);
    let printed = print_mlir(&m);
    assert!(printed.contains("castforge.accumulator_dtype = \"f32\""));
    assert!(printed.contains("castforge.epilogue_downcast = \"f16\""));
}
