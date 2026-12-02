//! The SPIR-V of the PyroWave shaders, built by `shader/compile.sh` from
//! `shader/pyrowave/`.

pub(crate) const DWT: &[u8] = include_bytes!("../../shader/pyrowave/dwt.spv");
pub(crate) const IDWT: &[u8] = include_bytes!("../../shader/pyrowave/idwt.spv");
pub(crate) const WAVELET_QUANT: &[u8] = include_bytes!("../../shader/pyrowave/wavelet_quant.spv");
pub(crate) const WAVELET_DEQUANT: &[u8] =
    include_bytes!("../../shader/pyrowave/wavelet_dequant.spv");
pub(crate) const BLOCK_PACKING: &[u8] = include_bytes!("../../shader/pyrowave/block_packing.spv");
pub(crate) const ANALYZE_RATE_CONTROL: &[u8] =
    include_bytes!("../../shader/pyrowave/analyze_rate_control.spv");
pub(crate) const ANALYZE_RATE_CONTROL_FINALIZE: &[u8] =
    include_bytes!("../../shader/pyrowave/analyze_rate_control_finalize.spv");
pub(crate) const RESOLVE_RATE_CONTROL: &[u8] =
    include_bytes!("../../shader/pyrowave/resolve_rate_control.spv");
