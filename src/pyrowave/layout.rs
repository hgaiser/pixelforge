//! Where every band and block of a frame lives: band sizes, and the numbering
//! of 8x8 and 32x32 blocks that the shaders and the bitstream share.

use super::bitstream::{
    ALIGNMENT, DECOMPOSITION_LEVELS, MAX_DIMENSION, MINIMUM_IMAGE_SIZE, NUM_BANDS, NUM_COMPONENTS,
    PyroWaveChroma,
};
use crate::error::{PixelForgeError, Result};

/// The blocks of one band of one component at one level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BandBlocks {
    /// Index of the band's first 8x8 block in the frame.
    pub offset_8x8: u32,
    /// 8x8 blocks per row of the band.
    pub stride_8x8: u32,
    /// Index of the band's first 32x32 block, which is its `block_index`.
    pub offset_32x32: u32,
    /// 32x32 blocks per row of the band.
    pub stride_32x32: u32,
    /// 32x32 blocks in the band.
    pub count_32x32: u32,
}

/// The 8x8 blocks a 32x32 block covers, which can be fewer than 4x4 at the
/// right and bottom edges of a band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockExtent {
    pub width_8x8: u32,
    pub height_8x8: u32,
}

impl BlockExtent {
    /// The ballot bits of the 8x8 blocks inside the extent.
    pub fn ballot_mask(&self) -> u32 {
        let row = (1u32 << self.width_8x8) - 1;
        (0..self.height_8x8).fold(0, |mask, y| mask | row << (4 * y))
    }
}

/// The block layout of a `width` x `height` frame.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub width: u32,
    pub height: u32,
    pub chroma: PyroWaveChroma,
    pub aligned_width: u32,
    pub aligned_height: u32,
    /// Indexed `[component][level][band]`. Absent bands (LL below the last
    /// level, and level 0 chroma at 4:2:0) are all zero.
    pub bands: [[[BandBlocks; NUM_BANDS]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    /// For each 32x32 block, by block index.
    pub extents: Vec<BlockExtent>,
    pub count_8x8: u32,
    pub count_32x32: u32,
}

impl Layout {
    pub fn new(width: u32, height: u32, chroma: PyroWaveChroma) -> Result<Self> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(PixelForgeError::InvalidInput(format!(
                "PyroWave frames are 1 to {MAX_DIMENSION} pixels wide and high, not {width}x{height}"
            )));
        }
        if chroma == PyroWaveChroma::Yuv420
            && (!width.is_multiple_of(2) || !height.is_multiple_of(2))
        {
            return Err(PixelForgeError::InvalidInput(format!(
                "a 4:2:0 PyroWave frame needs an even width and height, not {width}x{height}"
            )));
        }

        let aligned_width = width.next_multiple_of(ALIGNMENT).max(MINIMUM_IMAGE_SIZE);
        let aligned_height = height.next_multiple_of(ALIGNMENT).max(MINIMUM_IMAGE_SIZE);
        let mut layout = Self {
            width,
            height,
            chroma,
            aligned_width,
            aligned_height,
            bands: Default::default(),
            extents: Vec::new(),
            count_8x8: 0,
            count_32x32: 0,
        };

        for level in (0..DECOMPOSITION_LEVELS).rev() {
            for component in 0..NUM_COMPONENTS {
                if !layout.has_component(level, component) {
                    continue;
                }
                for band in first_band(level)..NUM_BANDS {
                    let (w, h) = layout.band_size(level);
                    let blocks_x_8x8 = w.div_ceil(8);
                    let blocks_y_8x8 = h.div_ceil(8);
                    let blocks_x_32x32 = w.div_ceil(32);
                    let blocks_y_32x32 = h.div_ceil(32);
                    layout.bands[component][level][band] = BandBlocks {
                        offset_8x8: layout.count_8x8,
                        stride_8x8: blocks_x_8x8,
                        offset_32x32: layout.count_32x32,
                        stride_32x32: blocks_x_32x32,
                        count_32x32: blocks_x_32x32 * blocks_y_32x32,
                    };
                    for y in 0..blocks_y_32x32 {
                        for x in 0..blocks_x_32x32 {
                            layout.extents.push(BlockExtent {
                                width_8x8: (blocks_x_8x8 - 4 * x).min(4),
                                height_8x8: (blocks_y_8x8 - 4 * y).min(4),
                            });
                        }
                    }
                    layout.count_32x32 += blocks_x_32x32 * blocks_y_32x32;
                    layout.count_8x8 += blocks_x_8x8 * blocks_y_8x8;
                }
            }
        }

        // The rate control packs a block index into 16 bits.
        if layout.count_32x32 > 1 << 16 {
            return Err(PixelForgeError::InvalidInput(format!(
                "{width}x{height} has {} PyroWave blocks, more than the 65536 the rate control can address",
                layout.count_32x32
            )));
        }
        Ok(layout)
    }

    /// Whether `component` has bands at `level`: not chroma at level 0 for 4:2:0.
    pub fn has_component(&self, level: usize, component: usize) -> bool {
        !(level == 0 && component != 0 && self.chroma == PyroWaveChroma::Yuv420)
    }

    /// Width and height of each band at `level`.
    pub fn band_size(&self, level: usize) -> (u32, u32) {
        (
            self.aligned_width >> (level + 1),
            self.aligned_height >> (level + 1),
        )
    }

    /// Every `(component, level, band)` that is coded, in the order the
    /// shaders are dispatched: by level from the largest bands.
    pub fn coded_bands(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..DECOMPOSITION_LEVELS).flat_map(move |level| {
            (0..NUM_COMPONENTS)
                .filter(move |&component| self.has_component(level, component))
                .flat_map(move |component| {
                    (first_band(level)..NUM_BANDS).map(move |band| (component, level, band))
                })
        })
    }

    /// The number of blocks that cover the first `bands` resolutions: 1 is
    /// the LL band, 2 adds the bands that rebuild the next LL, and so on.
    /// This is a prefix of the block indices.
    pub fn num_active_blocks(&self, bands: usize) -> u32 {
        if bands == 0 {
            return 0;
        }
        let bands = bands.min(DECOMPOSITION_LEVELS - 1);
        let last_band = if bands == 1 { 0 } else { 3 };
        let level = DECOMPOSITION_LEVELS - (bands - 1).max(1);
        let meta = self.bands[NUM_COMPONENTS - 1][level][last_band];
        meta.offset_32x32 + meta.count_32x32
    }
}

/// The first band coded at `level`: LL only exists at the last level.
pub(crate) fn first_band(level: usize) -> usize {
    if level == DECOMPOSITION_LEVELS - 1 {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block index loop of the specification, written out as it is there.
    fn spec_block_count(width: u32, height: u32, yuv420: bool) -> u32 {
        let align = |v: u32| v.next_multiple_of(32).max(128);
        let (aw, ah) = (align(width), align(height));
        let mut block_index = 0;
        for level in (0..5).rev() {
            for component in 0..3 {
                if level == 0 && component != 0 && yuv420 {
                    continue;
                }
                let first = if level == 4 { 0 } else { 1 };
                for _band in first..4 {
                    let lw = aw >> (level + 1);
                    let lh = ah >> (level + 1);
                    block_index += lw.div_ceil(32) * lh.div_ceil(32);
                }
            }
        }
        block_index
    }

    #[test]
    fn block_indices_follow_the_specification() {
        for (w, h) in [(1920, 1080), (1, 1), (334, 218), (3840, 2160), (16384, 16)] {
            for chroma in [PyroWaveChroma::Yuv420, PyroWaveChroma::Yuv444] {
                let (w, h) = if chroma == PyroWaveChroma::Yuv420 {
                    (w + w % 2, h + h % 2)
                } else {
                    (w, h)
                };
                let layout = Layout::new(w, h, chroma).unwrap();
                assert_eq!(
                    layout.count_32x32,
                    spec_block_count(w, h, chroma == PyroWaveChroma::Yuv420),
                    "{w}x{h} {chroma:?}"
                );
                assert_eq!(layout.extents.len() as u32, layout.count_32x32);
            }
        }
    }

    #[test]
    fn bands_are_numbered_from_the_last_level() {
        let layout = Layout::new(1920, 1080, PyroWaveChroma::Yuv420).unwrap();
        assert_eq!((layout.aligned_width, layout.aligned_height), (1920, 1088));
        // Y's LL band at the last level is first.
        assert_eq!(layout.bands[0][4][0].offset_32x32, 0);
        // At the last level the bands are 60x34: 2x2 blocks each.
        assert_eq!(layout.bands[0][4][1].offset_32x32, 4);
        assert_eq!(layout.bands[1][4][0].offset_32x32, 16);
        // 4:2:0 has no chroma at level 0, so Y's HH band there is last.
        let last = layout.bands[0][0][3];
        assert_eq!(last.offset_32x32 + last.count_32x32, layout.count_32x32);
        assert_eq!(layout.bands[1][0][1], BandBlocks::default());
        // The last block of a 960x544 band covers 4x4 8x8 blocks across and
        // 0 rows past 544 = 17 * 32: a full block.
        assert_eq!(
            *layout.extents.last().unwrap(),
            BlockExtent {
                width_8x8: 4,
                height_8x8: 4
            }
        );
        // At level 4 (60x34) the right column is 60 - 32 = 28 wide: 4 blocks
        // of 8, and the bottom row 2 high: 1 block of 8.
        assert_eq!(
            layout.extents[3],
            BlockExtent {
                width_8x8: 4,
                height_8x8: 1
            }
        );
    }

    #[test]
    fn active_blocks_are_a_prefix_of_whole_levels() {
        let layout = Layout::new(1920, 1080, PyroWaveChroma::Yuv444).unwrap();
        assert_eq!(layout.num_active_blocks(0), 0);
        // One band ends at Cr's LL band, which takes in Y's and Cb's other
        // level 4 bands on the way.
        let cr_ll = layout.bands[2][4][0];
        assert_eq!(
            layout.num_active_blocks(1),
            cr_ll.offset_32x32 + cr_ll.count_32x32
        );
        let level4 = layout.bands[2][4][3];
        assert_eq!(
            layout.num_active_blocks(2),
            level4.offset_32x32 + level4.count_32x32
        );
        let level3 = layout.bands[2][3][3];
        assert_eq!(
            layout.num_active_blocks(3),
            level3.offset_32x32 + level3.count_32x32
        );
    }

    #[test]
    fn ballot_masks_cover_the_extent() {
        let mask = |w, h| {
            BlockExtent {
                width_8x8: w,
                height_8x8: h,
            }
            .ballot_mask()
        };
        assert_eq!(mask(4, 4), 0xffff);
        assert_eq!(mask(1, 1), 0x1);
        assert_eq!(mask(2, 3), 0x333);
    }

    #[test]
    fn rejects_what_the_stream_cannot_carry() {
        assert!(Layout::new(0, 10, PyroWaveChroma::Yuv444).is_err());
        assert!(Layout::new(16385, 10, PyroWaveChroma::Yuv444).is_err());
        assert!(Layout::new(17, 10, PyroWaveChroma::Yuv420).is_err());
        assert!(Layout::new(17, 11, PyroWaveChroma::Yuv444).is_ok());
    }
}
