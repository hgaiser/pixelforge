//! Turning the encoder's blocks into a frame, and a frame into packets.

use std::ops::Range;

use super::bitstream::{BlockHeader, HEADER_SIZE, SequenceHeader};
#[cfg(test)]
use super::layout::{BlockExtent, Layout};
use crate::error::{PixelForgeError, Result};

/// Where the encoder put a 32x32 block in its bitstream buffer, as the block
/// packing shader writes it. Read back as two little-endian `u32`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockLocation {
    pub offset_words: u32,
    pub num_words: u32,
}

/// Build a frame from the blocks the encoder wrote: the start-of-frame header,
/// then every block with coefficients in block index order.
///
/// `meta` holds a [`BlockLocation`] per block index, `bitstream` the blocks.
pub(crate) fn assemble_frame(
    meta: &[u8],
    bitstream: &[u8],
    mut header: SequenceHeader,
    block_count: u32,
) -> Result<Vec<u8>> {
    let locations = meta
        .as_chunks::<8>()
        .0
        .iter()
        .take(block_count as usize)
        .map(|b| BlockLocation {
            offset_words: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            num_words: u32::from_le_bytes(b[4..8].try_into().unwrap()),
        });

    let mut total = HEADER_SIZE;
    let mut blocks = 0;
    for location in locations.clone() {
        if location.num_words == 0 {
            continue;
        }
        let end = (location.offset_words as usize + location.num_words as usize) * 4;
        if end > bitstream.len() {
            return Err(PixelForgeError::BufferOverflow {
                written: end,
                capacity: bitstream.len(),
            });
        }
        total += location.num_words as usize * 4;
        blocks += 1;
    }

    header.total_blocks = blocks;
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&header.to_bytes());
    for location in locations {
        if location.num_words == 0 {
            continue;
        }
        let start = location.offset_words as usize * 4;
        frame.extend_from_slice(&bitstream[start..start + location.num_words as usize * 4]);
    }
    Ok(frame)
}

/// Each block of a frame: its index and its bytes' range in the frame. The
/// start-of-frame header is not one of them.
pub(crate) fn blocks(frame: &[u8]) -> impl Iterator<Item = (u32, Range<usize>)> + '_ {
    let mut offset = 0;
    std::iter::from_fn(move || {
        while offset + HEADER_SIZE <= frame.len() {
            let start = offset;
            if BlockHeader::is_extended(&frame[start..]) {
                offset += HEADER_SIZE;
                continue;
            }
            let header = BlockHeader::parse(&frame[start..]);
            let size = (usize::from(header.payload_words) * 4).max(HEADER_SIZE);
            offset = (start + size).min(frame.len());
            return Some((header.block_index, start..offset));
        }
        None
    })
}

/// The start-of-frame headers in a packet, and the sequence counter of its
/// first header of either kind. Stops at anything that does not parse; the
/// decoder reports that when it takes the packet.
pub(crate) fn scan(packet: &[u8]) -> (Vec<SequenceHeader>, Option<u8>) {
    let mut headers = Vec::new();
    let mut first = None;
    let mut offset = 0;
    while offset + HEADER_SIZE <= packet.len() {
        let bytes = &packet[offset..];
        let size = if BlockHeader::is_extended(bytes) {
            let header = SequenceHeader::parse(bytes);
            first.get_or_insert(header.sequence);
            headers.push(header);
            HEADER_SIZE
        } else {
            let header = BlockHeader::parse(bytes);
            first.get_or_insert(header.sequence);
            usize::from(header.payload_words) * 4
        };
        if size < HEADER_SIZE {
            break;
        }
        offset += size;
    }
    (headers, first)
}

/// Split a frame into packets of at most `max_size` bytes, the first of which
/// also leaves `padding` bytes free. A packet holds whole blocks, so a block
/// larger than `max_size` gets a packet to itself, larger than asked.
pub(crate) fn split_packets(
    frame: &[u8],
    max_size: usize,
    mut padding: usize,
) -> Vec<Range<usize>> {
    let mut packets = Vec::new();
    let mut start = 0;
    let mut end = HEADER_SIZE.min(frame.len());
    for (_, range) in blocks(frame) {
        if (end - start) + range.len() + padding > max_size && end > start {
            packets.push(start..end);
            start = end;
            padding = 0;
        }
        end = range.end;
    }
    if end > start {
        packets.push(start..end);
    }
    packets
}

/// How many of [`split_packets`]'s packets hold a block with an index below
/// `active_blocks`: the ones worth protecting with error correction.
pub(crate) fn count_critical_packets(
    frame: &[u8],
    max_size: usize,
    padding: usize,
    active_blocks: u32,
) -> usize {
    let packets = split_packets(frame, max_size, padding);
    packets
        .iter()
        .take_while(|packet| {
            packet.start == 0
                || blocks(&frame[packet.start..packet.end])
                    .next()
                    .is_some_and(|(index, _)| index < active_blocks)
        })
        .count()
}

/// Where a block's sign bits start, in bytes, and how many there are, or
/// `None` if its contents run past its end or, given an `extent`, place an
/// 8x8 block outside it.
///
/// A block is the header, a 16-bit code word per 8x8 block, an 8-bit
/// quantizer per 8x8 block, the magnitude planes, then a sign bit per
/// non-zero coefficient.
#[cfg(test)]
fn sign_bits(block: &[u8], extent: Option<BlockExtent>) -> Option<(usize, usize)> {
    let mut ballot = u32::from(BlockHeader::parse(block).ballot);
    let count = ballot.count_ones() as usize;
    let planes_start = HEADER_SIZE + 3 * count;
    let codes = block.get(HEADER_SIZE..HEADER_SIZE + 2 * count)?;
    let q_bits = block.get(HEADER_SIZE + 2 * count..planes_start)?;

    let mut offset = planes_start;
    let mut significant = 0;
    for index in 0..count {
        let bit = ballot.trailing_zeros();
        ballot &= ballot - 1;
        if let Some(extent) = extent
            && ((bit & 3) >= extent.width_8x8 || (bit >> 2) >= extent.height_8x8)
        {
            return None;
        }
        let code = u16::from_le_bytes([codes[2 * index], codes[2 * index + 1]]);
        let shared = usize::from(q_bits[index] & 0xf);
        for subblock in 0..8 {
            let planes = shared + usize::from((code >> (2 * subblock)) & 3);
            // A coefficient is non-zero, and has a sign bit, if any of its
            // planes has its bit set.
            let mask = block
                .get(offset..offset + planes)?
                .iter()
                .fold(0u8, |mask, &plane| mask | plane);
            significant += mask.count_ones() as usize;
            offset += planes;
        }
    }
    Some((offset, significant))
}

/// The size in words a block must have for its contents, or `None` if its
/// contents are not a valid block of `extent`.
#[cfg(test)]
pub(crate) fn validate_block(block: &[u8], extent: BlockExtent) -> Option<usize> {
    let (start, signs) = sign_bits(block, Some(extent))?;
    Some((start + signs.div_ceil(8)).div_ceil(4))
}

/// Check every block of `frame` against `layout`, as a decoder would.
#[cfg(test)]
pub(crate) fn validate_frame(frame: &[u8], layout: &Layout) -> std::result::Result<u32, String> {
    let header = SequenceHeader::parse(frame);
    let mut blocks_seen = 0;
    let mut last_index = None;
    for (index, range) in blocks(frame) {
        let block = &frame[range.clone()];
        let parsed = BlockHeader::parse(block);
        if parsed.sequence != header.sequence {
            return Err(format!(
                "block {index}: sequence {} in frame {}",
                parsed.sequence, header.sequence
            ));
        }
        if last_index.is_some_and(|last| index <= last) {
            return Err(format!("block {index} after {last_index:?}"));
        }
        last_index = Some(index);
        let extent = layout
            .extents
            .get(index as usize)
            .ok_or(format!("block index {index} out of range"))?;
        // Nothing after the last sign bit: it would be stale memory.
        if let Some((start, signs)) = sign_bits(block, None) {
            let end = start + signs / 8;
            let partial = block.get(end).map_or(0, |&b| b >> (signs % 8));
            if partial != 0 || block.iter().skip(end + 1).any(|&b| b != 0) {
                return Err(format!("block {index}: padding is not zero"));
            }
        }
        match validate_block(block, *extent) {
            Some(words)
                if words == usize::from(parsed.payload_words) && words * 4 == range.len() => {}
            other => {
                return Err(format!(
                    "block {index}: contents need {other:?} words, header says {}",
                    parsed.payload_words
                ));
            }
        }
        blocks_seen += 1;
    }
    if blocks_seen != header.total_blocks {
        return Err(format!(
            "{blocks_seen} blocks, header says {}",
            header.total_blocks
        ));
    }
    Ok(blocks_seen)
}

#[cfg(test)]
mod tests {
    use super::super::bitstream::{PyroWaveChroma, PyroWaveColor};
    use super::*;

    fn block(index: u32, words: u16) -> Vec<u8> {
        let mut bytes = BlockHeader {
            ballot: 1,
            payload_words: words,
            sequence: 2,
            quant_code: 0,
            block_index: index,
        }
        .to_bytes()
        .to_vec();
        bytes.resize(usize::from(words) * 4, 0);
        bytes
    }

    fn header() -> SequenceHeader {
        SequenceHeader {
            width: 128,
            height: 128,
            sequence: 2,
            total_blocks: 0,
            code: 0,
            chroma: PyroWaveChroma::Yuv444,
            color: PyroWaveColor::SDR,
        }
    }

    #[test]
    fn assembles_blocks_in_index_order() {
        // Block 1 was written first, block 0 second; block 2 is empty.
        let bitstream: Vec<u8> = [block(1, 3), block(0, 2)].concat();
        let mut meta = Vec::new();
        for (offset, words) in [(3u32, 2u32), (0, 3), (0, 0)] {
            meta.extend_from_slice(&offset.to_le_bytes());
            meta.extend_from_slice(&words.to_le_bytes());
        }
        let frame = assemble_frame(&meta, &bitstream, header(), 3).unwrap();
        assert_eq!(frame.len(), 8 + 8 + 12);
        assert_eq!(SequenceHeader::parse(&frame).total_blocks, 2);
        let found: Vec<_> = blocks(&frame).collect();
        assert_eq!(found, vec![(0, 8..16), (1, 16..28)]);

        // A location past the buffer is an overflow, not a panic.
        meta[0..4].copy_from_slice(&100u32.to_le_bytes());
        assert!(assemble_frame(&meta, &bitstream, header(), 3).is_err());
    }

    #[test]
    fn splits_at_block_boundaries() {
        let frame: Vec<u8> = [
            header().to_bytes().to_vec(),
            block(0, 10),
            block(1, 10),
            block(2, 30),
            block(3, 2),
        ]
        .concat();
        // 8 + 40 + 40 fit in 100; the 120-byte block is alone and oversized.
        assert_eq!(
            split_packets(&frame, 100, 0),
            vec![0..88, 88..208, 208..216]
        );
        // Padding in the first packet pushes the second block out of it.
        assert_eq!(
            split_packets(&frame, 100, 20),
            vec![0..48, 48..88, 88..208, 208..216]
        );
        assert_eq!(count_critical_packets(&frame, 100, 0, 2), 1);
        assert_eq!(count_critical_packets(&frame, 100, 0, 3), 2);
        assert_eq!(count_critical_packets(&frame, 100, 20, 2), 2);
    }

    #[test]
    fn validates_block_contents() {
        let extent = BlockExtent {
            width_8x8: 4,
            height_8x8: 4,
        };
        // One 8x8 block, q_bits 1, code word 0: one plane byte per subblock.
        // Plane bytes 0b11 in the first subblock: two signs, one sign byte.
        let mut bytes = BlockHeader {
            ballot: 1,
            payload_words: 0,
            sequence: 0,
            quant_code: 0,
            block_index: 0,
        }
        .to_bytes()
        .to_vec();
        bytes.extend_from_slice(&[0, 0, 1]);
        bytes.extend_from_slice(&[0b11, 0, 0, 0, 0, 0, 0, 0]);
        bytes.push(0b10);
        // 8 + 3 + 8 + 1 = 20 bytes, 5 words.
        assert_eq!(validate_block(&bytes, extent), Some(5));
        // The same 8x8 block outside a band only 1 block wide is invalid.
        let mut outside = bytes.clone();
        outside[0] = 0b10;
        assert_eq!(
            validate_block(
                &outside,
                BlockExtent {
                    width_8x8: 1,
                    height_8x8: 1
                }
            ),
            None
        );
        // Truncated contents are invalid.
        assert_eq!(validate_block(&bytes[..12], extent), None);
    }

    #[test]
    fn layout_extents_bound_blocks() {
        let layout = Layout::new(128, 128, PyroWaveChroma::Yuv444).unwrap();
        // 128x128 bands at level 4 are 4x4: one 8x8 block per 32x32 block.
        assert_eq!(
            layout.extents[0],
            BlockExtent {
                width_8x8: 1,
                height_8x8: 1
            }
        );
    }
}
