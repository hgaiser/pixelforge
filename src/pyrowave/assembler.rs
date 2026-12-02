//! Collecting a frame's packets on the CPU before it is decoded.

use super::bitstream::{
    BlockHeader, DECOMPOSITION_LEVELS, HEADER_SIZE, PyroWaveColor, SEQUENCE_MASK, SequenceHeader,
};
use super::layout::Layout;
use crate::error::{PixelForgeError, Result};

/// Marks a block that has not arrived, for the dequantization shader.
pub(crate) const MISSING: u32 = u32::MAX;

/// The packets of the frame being received.
///
/// Packets of a newer frame (by the 3-bit sequence counter) drop what was
/// collected; packets of an older one are ignored. A block that arrives
/// twice keeps its first copy.
pub(crate) struct Assembler {
    /// Where each block starts in [`Self::payload`], or [`MISSING`].
    pub offsets: Vec<u32>,
    /// The blocks received, as 32-bit words.
    pub payload: Vec<u32>,
    received: u32,
    total: u32,
    sequence: Option<u8>,
    decoded: bool,
    color: Option<PyroWaveColor>,
}

impl Assembler {
    pub fn new(layout: &Layout) -> Self {
        let mut assembler = Self {
            offsets: vec![MISSING; layout.count_32x32 as usize],
            payload: Vec::new(),
            received: 0,
            total: layout.count_32x32,
            sequence: None,
            decoded: false,
            color: None,
        };
        assembler.clear(layout);
        assembler
    }

    /// Drop everything received.
    pub fn clear(&mut self, layout: &Layout) {
        self.offsets.fill(MISSING);
        self.payload.clear();
        self.received = 0;
        self.total = layout.count_32x32;
        self.sequence = None;
        self.decoded = false;
    }

    /// The sequence counter of the frame being received.
    pub fn sequence(&self) -> Option<u8> {
        self.sequence
    }

    /// The colour description of the last start-of-frame header.
    pub fn color(&self) -> Option<PyroWaveColor> {
        self.color
    }

    /// Blocks received of the frame, and blocks it has.
    pub fn progress(&self) -> (u32, u32) {
        (self.received, self.total)
    }

    /// Mark the frame as decoded, so it is not ready again.
    pub fn set_decoded(&mut self) {
        self.decoded = true;
    }

    /// Whether `sequence` is older than the frame being received, and so
    /// ignored. Otherwise, start on its frame if it is newer.
    fn accept(&mut self, layout: &Layout, sequence: u8) -> bool {
        if let Some(current) = self.sequence {
            let diff = sequence.wrapping_sub(current) & SEQUENCE_MASK;
            if diff > SEQUENCE_MASK / 2 {
                return false;
            }
            if diff == 0 {
                return true;
            }
        }
        self.clear(layout);
        self.sequence = Some(sequence);
        true
    }

    /// Take one packet: any number of blocks and start-of-frame headers.
    pub fn push(&mut self, layout: &Layout, mut data: &[u8]) -> Result<()> {
        let invalid =
            |what: String| PixelForgeError::InvalidInput(format!("PyroWave packet: {what}"));

        while data.len() >= HEADER_SIZE {
            if BlockHeader::is_extended(data) {
                let header = SequenceHeader::parse(data);
                if !header.is_start_of_frame() {
                    return Err(invalid(format!(
                        "unknown extended header code {}",
                        header.code
                    )));
                }
                if header.chroma != layout.chroma {
                    return Err(invalid(format!(
                        "chroma {:?}, the decoder is for {:?}",
                        header.chroma, layout.chroma
                    )));
                }
                if (header.width, header.height) != (layout.width, layout.height) {
                    return Err(invalid(format!(
                        "frame is {}x{}, the decoder is for {}x{}",
                        header.width, header.height, layout.width, layout.height
                    )));
                }
                if !self.accept(layout, header.sequence) {
                    return Ok(());
                }
                self.total = header.total_blocks;
                self.color = Some(header.color);
                data = &data[HEADER_SIZE..];
                continue;
            }

            let header = BlockHeader::parse(data);
            let size = usize::from(header.payload_words) * 4;
            if size < HEADER_SIZE || size > data.len() {
                return Err(invalid(format!(
                    "block of {size} bytes with {} left",
                    data.len()
                )));
            }
            if !self.accept(layout, header.sequence) {
                return Ok(());
            }
            let Some(extent) = layout.extents.get(header.block_index as usize) else {
                return Err(invalid(format!(
                    "block index {} of {}",
                    header.block_index, layout.count_32x32
                )));
            };
            // An 8x8 block outside the band has no place to go. Contents
            // that do not match the block's size are not checked: walking
            // every plane costs as much as the decode, and the decoder pads
            // the payload so that a malformed block spoils only its own
            // coefficients (see `PAYLOAD_PADDING`).
            if u32::from(header.ballot) & !extent.ballot_mask() != 0 {
                return Err(invalid(format!(
                    "block {} has 8x8 blocks outside its band",
                    header.block_index
                )));
            }
            let block = &data[..size];

            let offset = &mut self.offsets[header.block_index as usize];
            if *offset == MISSING {
                *offset = self.payload.len() as u32;
                self.received += 1;
                self.payload.extend(
                    block
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| u32::from_le_bytes(*word)),
                );
            }
            data = &data[size..];
        }

        if !data.is_empty() {
            return Err(invalid(format!("{} bytes left over", data.len())));
        }
        Ok(())
    }

    /// Whether every block of the first `bands` resolutions has arrived (see
    /// [`Layout::num_active_blocks`]): without those, a frame is too broken
    /// to show.
    ///
    /// With `active`, a block whose bit there is clear was empty and so is not
    /// missing.
    fn has_pristine_bands(&self, layout: &Layout, bands: usize, active: Option<&[u32]>) -> bool {
        let expected = |index: u32| {
            active
                .and_then(|words| words.get(index as usize / 32))
                .is_none_or(|word| word & (1 << (index % 32)) != 0)
        };
        let missing = |offset: u32, count: u32| {
            (offset..offset + count)
                .any(|index| self.offsets[index as usize] == MISSING && expected(index))
        };
        for band in 0..bands.min(DECOMPOSITION_LEVELS - 1) {
            for component in &layout.bands {
                let incomplete = if band == 0 {
                    let meta = component[DECOMPOSITION_LEVELS - 1][0];
                    missing(meta.offset_32x32, meta.count_32x32)
                } else {
                    component[DECOMPOSITION_LEVELS - band][1..]
                        .iter()
                        .any(|meta| missing(meta.offset_32x32, meta.count_32x32))
                };
                if incomplete {
                    return false;
                }
            }
        }
        true
    }

    /// Whether the frame can be decoded: all of it has arrived, or with
    /// `allow_partial`, the first `pristine_bands` resolutions have and more
    /// than `min_ratio` of all blocks.
    pub fn is_ready(
        &self,
        layout: &Layout,
        allow_partial: bool,
        pristine_bands: usize,
        min_ratio: f32,
        active: Option<&[u32]>,
    ) -> bool {
        if self.decoded || self.sequence.is_none() {
            return false;
        }
        if self.received < self.total {
            return allow_partial
                && self.has_pristine_bands(layout, pristine_bands, active)
                && self.received as f32 > self.total as f32 * min_ratio;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::bitstream::PyroWaveChroma;
    use super::*;

    fn layout() -> Layout {
        Layout::new(128, 128, PyroWaveChroma::Yuv444).unwrap()
    }

    /// The smallest valid block: one 8x8 block whose 4x2 subblocks are empty.
    fn block(index: u32, sequence: u8) -> Vec<u8> {
        let mut bytes = BlockHeader {
            ballot: 1,
            payload_words: 3,
            sequence,
            quant_code: 0,
            block_index: index,
        }
        .to_bytes()
        .to_vec();
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes
    }

    fn start(sequence: u8, total: u32) -> Vec<u8> {
        SequenceHeader {
            width: 128,
            height: 128,
            sequence,
            total_blocks: total,
            code: 0,
            chroma: PyroWaveChroma::Yuv444,
            color: PyroWaveColor::HDR10,
        }
        .to_bytes()
        .to_vec()
    }

    #[test]
    fn a_frame_is_ready_once_all_its_blocks_are_in() {
        let layout = layout();
        let mut assembler = Assembler::new(&layout);
        assert!(!assembler.is_ready(&layout, true, 0, 0.0, None));
        assembler
            .push(&layout, &[block(0, 1), block(5, 1)].concat())
            .unwrap();
        // Without a start-of-frame header every block is expected.
        assert!(!assembler.is_ready(&layout, false, 2, 0.9, None));
        assembler.push(&layout, &start(1, 3)).unwrap();
        assert_eq!(assembler.color(), Some(PyroWaveColor::HDR10));
        assert!(!assembler.is_ready(&layout, false, 2, 0.9, None));
        // A duplicate does not count twice.
        assembler.push(&layout, &block(5, 1)).unwrap();
        assert_eq!(assembler.progress(), (2, 3));
        assembler.push(&layout, &block(7, 1)).unwrap();
        assert!(assembler.is_ready(&layout, false, 2, 0.9, None));
        assert_eq!(assembler.offsets[0], 0);
        assert_eq!(assembler.offsets[5], 3);
        assert_eq!(assembler.offsets[7], 6);
        assembler.set_decoded();
        assert!(!assembler.is_ready(&layout, false, 2, 0.9, None));
    }

    #[test]
    fn newer_frames_replace_and_older_ones_are_ignored() {
        let layout = layout();
        let mut assembler = Assembler::new(&layout);
        assembler
            .push(&layout, &[start(7, 2), block(0, 7)].concat())
            .unwrap();
        // 0 is one frame after 7, modulo 8.
        assembler
            .push(&layout, &[start(0, 1), block(1, 0)].concat())
            .unwrap();
        assert_eq!(assembler.sequence(), Some(0));
        assert_eq!(assembler.progress(), (1, 1));
        assert_eq!(assembler.offsets[0], MISSING);
        // A late block of frame 7 is dropped.
        assembler.push(&layout, &block(2, 7)).unwrap();
        assert_eq!(assembler.offsets[2], MISSING);
        assert!(assembler.is_ready(&layout, false, 0, 0.0, None));
    }

    #[test]
    fn partial_frames_need_their_lowest_bands() {
        let layout = layout();
        let mut assembler = Assembler::new(&layout);
        let ll_end = layout.num_active_blocks(1);
        let mut packet = start(3, layout.count_32x32);
        for index in 0..layout.count_32x32 - 1 {
            packet.extend_from_slice(&block(index, 3));
        }
        assembler.push(&layout, &packet).unwrap();
        assert!(!assembler.is_ready(&layout, false, 2, 0.5, None));
        assert!(assembler.is_ready(&layout, true, 2, 0.5, None));
        // Missing a block of the lowest band, the frame is not usable.
        let mut assembler = Assembler::new(&layout);
        let mut packet = start(3, layout.count_32x32);
        for index in (0..layout.count_32x32).filter(|&i| i != ll_end - 1) {
            packet.extend_from_slice(&block(index, 3));
        }
        assembler.push(&layout, &packet).unwrap();
        assert!(!assembler.is_ready(&layout, true, 2, 0.5, None));
        assert!(assembler.is_ready(&layout, true, 0, 0.5, None));
        // Unless the encoder said that block was empty.
        let mut active = vec![!0u32; ll_end.div_ceil(32) as usize];
        active[(ll_end - 1) as usize / 32] &= !(1 << ((ll_end - 1) % 32));
        assert!(assembler.is_ready(&layout, true, 2, 0.5, Some(&active)));
    }

    #[test]
    fn rejects_malformed_packets() {
        let layout = layout();
        let mut assembler = Assembler::new(&layout);
        // At 128x128, the level 4 bands are 4x4: one 8x8 block each.
        let mut outside = block(0, 0);
        outside[0] = 0b10;
        assert!(assembler.push(&layout, &outside).is_err());
        assert!(
            assembler
                .push(&layout, &block(layout.count_32x32, 0))
                .is_err()
        );
        assert!(assembler.push(&layout, &block(0, 0)[..10]).is_err());
        let mut wrong_size = start(0, 1);
        wrong_size[0] = 0;
        assert!(assembler.push(&layout, &wrong_size).is_err());
    }
}
