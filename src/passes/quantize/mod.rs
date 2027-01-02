//! Unified Quantization, Calibration, Mixed Precision & Outlier Suppression Passes
//! (`quantize`, `rotate-hadamard`).

pub mod calibration;
pub mod filter;
pub mod formats;
pub mod narrow_accum;
pub mod schemes;

pub use calibration::{
    CALIBRATION_HISTOGRAM_BINS, CalibrationConfig, CalibrationObserver, LoadedTensorF32,
    ObservedCalibration, StreamingObserver, calibrate_value_ranges_observed,
    expand_calibration_paths, load_f32_tensor_file, parse_calibration_data_option,
};
pub use filter::{
    FilterTracker, QuantizeConfig, QuantizeFilter, glob_match, parse_filter_list_option,
};
#[cfg(test)]
pub(crate) use formats::symmetric_int_quant_bounds;
pub use formats::{
    CalibrateQuantizePass, InsertQatStePass, LowerMixedPrecisionPass, QuantizeFp4Pass,
    RotateHadamardPass, quantize_symmetric_f32,
};
pub use narrow_accum::{PromoteNarrowAccumulatorsPass, promote_narrow_accumulators};
pub use schemes::{
    QuantizeFp8Pass, QuantizeGroupwisePass, QuantizePass, QuantizeWeightsPass, SmoothQuantizePass,
};
