//! The quantizer and rate-distortion weights the encoder gives each band.
//!
//! These are upstream's (`pyrowave_encoder.cpp`) for its default precision:
//! FP32 arithmetic with FP16 storage of the largest bands.

use super::bitstream::{DECOMPOSITION_LEVELS, PyroWaveChroma, decode_quant, encode_quant};

/// The rate control splits the blocks into this many groups.
pub(crate) const BLOCK_SPACE_SUBDIVISION: u32 = 16;
/// Buckets of rate-distortion trade-offs.
pub(crate) const NUM_RDO_BUCKETS: u32 = 128;
/// Where the per-bucket savings start in the bucket buffer.
pub(crate) const RDO_BUCKET_OFFSET: u64 = 64;

/// The quantizer resolution that gives a flat noise spectrum: the low-pass
/// gain of CDF 9/7 is 6 dB (a bit) per level.
fn noise_normalized_resolution(level: usize, component: usize, band: usize) -> f32 {
    let mut bits = 8 + level as i32;
    bits += match band {
        0 => 2,
        1 | 2 => 1,
        _ => 0,
    };
    // Chroma starts a level down.
    if component != 0 {
        bits -= 1;
    }
    (1u32 << bits) as f32
}

/// The quantizer resolution of a band, as the code the bitstream carries
/// rounds it.
pub(crate) fn quant_resolution(level: usize, component: usize, band: usize) -> f32 {
    let resolution = noise_normalized_resolution(level, component, band).min(4096.0);
    1.0 / decode_quant(encode_quant(1.0 / resolution))
}

/// The code the block packing shader writes into each block header of a band.
pub(crate) fn quant_resolution_code(level: usize, component: usize, band: usize) -> u8 {
    let resolution = noise_normalized_resolution(level, component, band).min(4096.0);
    encode_quant(1.0 / resolution)
}

/// How much the rate control weighs distortion in a band: a contrast
/// sensitivity model of a 96 DPI screen at a metre, chroma discounted at 4:2:0.
pub(crate) fn rdo_distortion_scale(
    level: usize,
    component: usize,
    band: usize,
    chroma: PyroWaveChroma,
) -> f32 {
    let horiz_midpoint: f32 = if band & 1 != 0 { 0.75 } else { 0.25 };
    let vert_midpoint: f32 = if band & 2 != 0 { 0.75 } else { 0.25 };

    const DPI: f32 = 96.0;
    const VIEWING_DISTANCE: f32 = 1.0;
    const CPD_NYQUIST: f32 = 0.34 * VIEWING_DISTANCE * DPI;

    let cpd = (horiz_midpoint * horiz_midpoint + vert_midpoint * vert_midpoint).sqrt()
        * CPD_NYQUIST
        * (-(level as f32)).exp2();
    // Never quantize the LL band hard.
    let cpd = cpd.max(8.0);

    let mut csf = 2.6 * (0.0192 + 0.114 * cpd) * (-(0.114 * cpd).powf(1.1)).exp();
    if component != 0 && level != DECOMPOSITION_LEVELS - 1 && chroma == PyroWaveChroma::Yuv420 {
        csf *= 0.6;
    }

    // Distortion in lower bands spreads into more noise power after the
    // inverse transform; scaling by the resolution evens that out.
    let weighted = csf * noise_normalized_resolution(level, component, band);
    // In terms of power, not amplitude.
    weighted * weighted
}

/// Blocks per subdivision of the rate control, a power of two.
pub(crate) fn blocks_per_subdivision(block_count: u32) -> u32 {
    block_count
        .next_multiple_of(BLOCK_SPACE_SUBDIVISION)
        .div_ceil(BLOCK_SPACE_SUBDIVISION)
        .next_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolutions_are_powers_of_two_capped_at_4096() {
        assert_eq!(quant_resolution(0, 0, 3), 256.0);
        assert_eq!(quant_resolution(0, 0, 1), 512.0);
        assert_eq!(quant_resolution(4, 0, 0), 4096.0);
        assert_eq!(quant_resolution(4, 1, 0), 4096.0);
        assert_eq!(quant_resolution(2, 1, 3), 512.0);
    }

    #[test]
    fn chroma_matters_less_at_420() {
        let y = rdo_distortion_scale(1, 0, 3, PyroWaveChroma::Yuv420);
        let c420 = rdo_distortion_scale(1, 1, 3, PyroWaveChroma::Yuv420);
        let c444 = rdo_distortion_scale(1, 1, 3, PyroWaveChroma::Yuv444);
        assert!(c420 < c444);
        // Chroma's resolution is a bit lower: a quarter of the power.
        assert!((c444 * 4.0 - y).abs() < y * 1e-6);
    }

    #[test]
    fn subdivisions_round_up_to_powers_of_two() {
        assert_eq!(blocks_per_subdivision(1), 1);
        assert_eq!(blocks_per_subdivision(16), 1);
        assert_eq!(blocks_per_subdivision(17), 2);
        assert_eq!(blocks_per_subdivision(3000), 256);
    }
}
