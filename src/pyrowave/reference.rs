//! A decoder of coefficients written from `bitstream/bitstream.md`, not from
//! the shaders, to check both of them against.
//!
//! It stops at the dequantized wavelet coefficients: the transform after
//! that is floating point and specified only loosely at the edges, so the
//! device tests compare the inverse transform by the picture it gives.

use super::bitstream::{
    BlockHeader, DECOMPOSITION_LEVELS, NUM_BANDS, NUM_COMPONENTS, decode_quant, decode_quant_scale,
};
use super::layout::Layout;
use super::packet::blocks;

/// One band's coefficients, row by row.
#[derive(Debug, Clone)]
pub(crate) struct Band {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
    /// The size of the quantizer step at each coefficient, 0 where its 8x8
    /// block was not sent.
    pub steps: Vec<f32>,
}

/// Every coded band, by `[component][level][band]`; absent bands are empty.
pub(crate) type Coefficients = Vec<Vec<Vec<Band>>>;

/// The position in an 8x8 block of the `index`th coefficient, from the
/// specification's `unswizzle8x8`.
fn unswizzle8x8(index: u32) -> (u32, u32) {
    let y = (index & 1) | ((index >> 3) & 3) << 1;
    let x = ((index >> 1) & 3) | ((index >> 5) & 1) << 2;
    (x, y)
}

/// Decode every block of `frame`.
pub(crate) fn decode(frame: &[u8], layout: &Layout) -> Coefficients {
    let mut out: Coefficients = (0..NUM_COMPONENTS)
        .map(|_| {
            (0..DECOMPOSITION_LEVELS)
                .map(|level| {
                    (0..NUM_BANDS)
                        .map(|_| {
                            let (width, height) = layout.band_size(level);
                            Band {
                                width,
                                height,
                                values: vec![0.0; (width * height) as usize],
                                steps: vec![0.0; (width * height) as usize],
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();

    for (index, range) in blocks(frame) {
        let block = &frame[range];
        let header = BlockHeader::parse(block);
        let (component, level, band) = layout
            .coded_bands()
            .find(|&(c, l, b)| {
                let meta = layout.bands[c][l][b];
                (meta.offset_32x32..meta.offset_32x32 + meta.count_32x32).contains(&index)
            })
            .expect("block index in range");
        let meta = layout.bands[component][level][band];
        let local = index - meta.offset_32x32;
        let (block_x, block_y) = (local % meta.stride_32x32, local / meta.stride_32x32);
        let target = &mut out[component][level][band];

        let ballot = u32::from(header.ballot);
        let n = ballot.count_ones() as usize;
        let code_words = &block[8..8 + 2 * n];
        let q_scales = &block[8 + 2 * n..8 + 3 * n];
        let mut offset = 8 + 3 * n;

        // Magnitudes first, for every 8x8 block; signs after all of them.
        let mut decoded = Vec::new();
        for (i, bit) in (0..16).filter(|bit| ballot & (1 << bit) != 0).enumerate() {
            let code = u16::from_le_bytes([code_words[2 * i], code_words[2 * i + 1]]);
            let q_scale = q_scales[i];
            let step = decode_quant(header.quant_code) * decode_quant_scale((q_scale >> 4) & 0xf);
            for subblock in 0..8 {
                let planes = u32::from((code >> (2 * subblock)) & 3) + u32::from(q_scale & 0xf);
                let mut values = [0u32; 8];
                for _ in 0..planes {
                    let byte = block[offset];
                    offset += 1;
                    for (element, value) in values.iter_mut().enumerate() {
                        *value = (*value << 1) | u32::from(byte >> element & 1);
                    }
                }
                for (element, value) in values.into_iter().enumerate() {
                    let (x, y) = unswizzle8x8(subblock * 8 + element as u32);
                    decoded.push((bit, x, y, value, step));
                }
            }
        }

        let signs = &block[offset..];
        let mut sign_index = 0;
        for (bit, x, y, value, step) in decoded {
            let px = block_x * 32 + (bit & 3) * 8 + x;
            let py = block_y * 32 + (bit >> 2) * 8 + y;
            let mut v = value as f32;
            if value != 0 {
                let negative = signs[sign_index / 8] >> (sign_index % 8) & 1 != 0;
                sign_index += 1;
                v += 0.5;
                if negative {
                    v = -v;
                }
            }
            if px < target.width && py < target.height {
                let at = (py * target.width + px) as usize;
                target.values[at] = v * step;
                target.steps[at] = step;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unswizzle_follows_the_subblock_order() {
        // Subblock 0 is the top-left 4x2, column-major inside.
        assert_eq!(unswizzle8x8(0), (0, 0));
        assert_eq!(unswizzle8x8(1), (0, 1));
        assert_eq!(unswizzle8x8(2), (1, 0));
        assert_eq!(unswizzle8x8(7), (3, 1));
        // Subblocks 1 to 3 go down, 4 to 7 down the right half.
        assert_eq!(unswizzle8x8(8), (0, 2));
        assert_eq!(unswizzle8x8(24), (0, 6));
        assert_eq!(unswizzle8x8(32), (4, 0));
        assert_eq!(unswizzle8x8(63), (7, 7));
    }
}
