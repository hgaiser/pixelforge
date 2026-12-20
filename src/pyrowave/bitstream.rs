//! The PyroWave bitstream (v1): block and frame headers, the quantizer code,
//! and the `PWV1` file header.
//!
//! The layouts are those of `bitstream/bitstream.md` in the upstream
//! repository. Every multi-byte value is little-endian, and C bitfields fill
//! each word from its least significant bit.

/// Decomposition levels of the wavelet transform.
pub(crate) const DECOMPOSITION_LEVELS: usize = 5;
/// Image dimensions are aligned to this.
pub(crate) const ALIGNMENT: u32 = 1 << DECOMPOSITION_LEVELS;
/// Below this the last band is so small that the mirroring breaks.
pub(crate) const MINIMUM_IMAGE_SIZE: u32 = 4 << DECOMPOSITION_LEVELS;
/// Y, Cb and Cr.
pub(crate) const NUM_COMPONENTS: usize = 3;
/// LL, HL, LH and HH.
pub(crate) const NUM_BANDS: usize = 4;
/// The largest width or height the headers can carry.
pub const MAX_DIMENSION: u32 = 1 << 14;
/// The frame sequence counter wraps at 8.
pub(crate) const SEQUENCE_MASK: u8 = 0x7;
/// Size of both header kinds.
pub(crate) const HEADER_SIZE: usize = 8;

const EXTENDED_CODE_START_OF_FRAME: u32 = 0;
const MAX_SCALE_EXP: i32 = 4;

/// Chroma subsampling of a PyroWave stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyroWaveChroma {
    /// 4:2:0: chroma at half the width and half the height. The width and
    /// height must be even.
    Yuv420,
    /// 4:4:4: chroma at full resolution.
    Yuv444,
}

impl PyroWaveChroma {
    /// The width and height of the chroma planes of a `width` x `height`
    /// frame.
    pub fn chroma_size(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Yuv420 => (width.div_ceil(2), height.div_ceil(2)),
            Self::Yuv444 => (width, height),
        }
    }
}

/// How the samples of a stream are to be read. None of it changes how a
/// stream decodes: it is carried in every frame header for the receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PyroWaveColor {
    /// BT.2020 primaries rather than sRGB (BT.709).
    pub bt2020_primaries: bool,
    /// The PQ (SMPTE ST 2084) transfer function rather than sRGB.
    pub pq_transfer: bool,
    /// The BT.2020 (non-constant luminance) YCbCr matrix rather than BT.709.
    pub bt2020_matrix: bool,
    /// Limited ("TV") range rather than full range.
    pub limited_range: bool,
    /// Chroma sited on the left sample rather than in the centre.
    pub chroma_siting_left: bool,
    /// The HLG (ARIB STD-B67) transfer function, with `pq_transfer` off. The
    /// frame header has no bit for it, so frames read as sRGB transfer to a
    /// receiver that goes by the header alone: the receiver must know from
    /// elsewhere (its stream setup) that the samples are HLG. It decides only
    /// what an RGB source is converted to.
    pub hlg_transfer: bool,
}

impl PyroWaveColor {
    /// sRGB primaries and transfer, BT.709 matrix, full range: what an SDR
    /// desktop capture converted to YCbCr usually is.
    pub const SDR: Self = Self {
        bt2020_primaries: false,
        pq_transfer: false,
        bt2020_matrix: false,
        limited_range: false,
        chroma_siting_left: false,
        hlg_transfer: false,
    };

    /// BT.2020 primaries and matrix with PQ, full range: HDR10.
    pub const HDR10: Self = Self {
        bt2020_primaries: true,
        pq_transfer: true,
        bt2020_matrix: true,
        limited_range: false,
        chroma_siting_left: false,
        hlg_transfer: false,
    };

    /// BT.2020 primaries and matrix with HLG, full range, for a 1000 nit
    /// display. See [`PyroWaveColor::hlg_transfer`].
    pub const HLG: Self = Self {
        bt2020_primaries: true,
        pq_transfer: false,
        bt2020_matrix: true,
        limited_range: false,
        chroma_siting_left: false,
        hlg_transfer: true,
    };
}

/// The 8-byte header in front of every 32x32 block of coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockHeader {
    /// One bit per 8x8 block in the 32x32 block, set when it has coefficients.
    pub ballot: u16,
    /// Size of the block in 32-bit words, this header included.
    pub payload_words: u16,
    /// The frame counter, modulo 8.
    pub sequence: u8,
    /// The 32x32 block's quantizer, see [`decode_quant`].
    pub quant_code: u8,
    /// The block's index in the frame, see [`super::layout::Layout`].
    pub block_index: u32,
}

impl BlockHeader {
    /// Whether the 8 bytes at the start of `bytes` are an extended header
    /// (a [`SequenceHeader`]) rather than a block.
    pub fn is_extended(bytes: &[u8]) -> bool {
        bytes[3] & 0x80 != 0
    }

    pub fn parse(bytes: &[u8]) -> Self {
        let w0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        Self {
            ballot: w0 as u16,
            payload_words: ((w0 >> 16) & 0xfff) as u16,
            sequence: ((w0 >> 28) & 0x7) as u8,
            quant_code: w1 as u8,
            block_index: w1 >> 8,
        }
    }

    #[cfg(test)]
    pub fn to_bytes(self) -> [u8; 8] {
        let w0 = u32::from(self.ballot)
            | (u32::from(self.payload_words) & 0xfff) << 16
            | (u32::from(self.sequence) & 0x7) << 28;
        let w1 = u32::from(self.quant_code) | (self.block_index & 0xff_ffff) << 8;
        let mut out = [0; 8];
        out[0..4].copy_from_slice(&w0.to_le_bytes());
        out[4..8].copy_from_slice(&w1.to_le_bytes());
        out
    }
}

/// The start-of-frame header, sent once per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    pub width: u32,
    pub height: u32,
    /// The frame counter, modulo 8.
    pub sequence: u8,
    /// The number of 32x32 blocks with coefficients in this frame.
    pub total_blocks: u32,
    /// The extended header's kind. Only 0, start of frame, is defined.
    pub code: u8,
    pub chroma: PyroWaveChroma,
    pub color: PyroWaveColor,
}

impl SequenceHeader {
    pub fn parse(bytes: &[u8]) -> Self {
        let w0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let bit = |n: u32| (w1 >> n) & 1 != 0;
        Self {
            width: (w0 & 0x3fff) + 1,
            height: ((w0 >> 14) & 0x3fff) + 1,
            sequence: ((w0 >> 28) & 0x7) as u8,
            total_blocks: w1 & 0xff_ffff,
            code: ((w1 >> 24) & 0x3) as u8,
            chroma: if bit(26) {
                PyroWaveChroma::Yuv444
            } else {
                PyroWaveChroma::Yuv420
            },
            color: PyroWaveColor {
                bt2020_primaries: bit(27),
                pq_transfer: bit(28),
                bt2020_matrix: bit(29),
                limited_range: bit(30),
                chroma_siting_left: bit(31),
                hlg_transfer: false,
            },
        }
    }

    pub fn is_start_of_frame(&self) -> bool {
        u32::from(self.code) == EXTENDED_CODE_START_OF_FRAME
    }

    /// The header with `extended` set, as it goes into a frame.
    pub fn to_bytes(self) -> [u8; 8] {
        self.to_bytes_with(true)
    }

    /// The header as the `PWV1` file header carries it: `sequence`,
    /// `extended`, `total_blocks` and `code` are reserved there and zero.
    fn to_file_bytes(self) -> [u8; 8] {
        Self {
            sequence: 0,
            total_blocks: 0,
            code: 0,
            ..self
        }
        .to_bytes_with(false)
    }

    fn to_bytes_with(self, extended: bool) -> [u8; 8] {
        let w0 = ((self.width - 1) & 0x3fff)
            | ((self.height - 1) & 0x3fff) << 14
            | (u32::from(self.sequence) & 0x7) << 28
            | u32::from(extended) << 31;
        let c = &self.color;
        let w1 = (self.total_blocks & 0xff_ffff)
            | (u32::from(self.code) & 0x3) << 24
            | u32::from(self.chroma == PyroWaveChroma::Yuv444) << 26
            | u32::from(c.bt2020_primaries) << 27
            | u32::from(c.pq_transfer) << 28
            | u32::from(c.bt2020_matrix) << 29
            | u32::from(c.limited_range) << 30
            | u32::from(c.chroma_siting_left) << 31;
        let mut out = [0; 8];
        out[0..4].copy_from_slice(&w0.to_le_bytes());
        out[4..8].copy_from_slice(&w1.to_le_bytes());
        out
    }
}

/// The scale a 32x32 block's `quant_code` stands for.
pub(crate) fn decode_quant(quant_code: u8) -> f32 {
    let e = MAX_SCALE_EXP - i32::from(quant_code >> 3);
    let m = i32::from(quant_code & 0x7);
    (1.0 / (8.0 * 1024.0 * 1024.0)) * ((8 + m) * (1 << (20 + e))) as f32
}

/// The code for `scale`, rounded down to the 3 mantissa bits the code keeps.
pub(crate) fn encode_quant(scale: f32) -> u8 {
    let v = scale.to_bits();
    let e = ((v >> 23) & 0xff) as i32 - 127 - MAX_SCALE_EXP;
    let m = ((v >> 20) & 0x7) as i32;
    let e = -e;
    debug_assert!(
        (0..=20).contains(&e),
        "quantizer scale {scale} out of range"
    );
    ((e << 3) | m) as u8
}

/// The per-8x8-block quantizer scale (4 bits) the encoder picked.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn decode_quant_scale(code: u8) -> f32 {
    f32::from(code) / 8.0 + 0.25
}

/// The header of a `.pwv` file: the start-of-frame header's fields that hold
/// for the whole stream, and a frame rate. Each frame follows as a little-endian
/// `u32` size and that many bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pwv1Header {
    /// Width of the frames.
    pub width: u32,
    /// Height of the frames.
    pub height: u32,
    /// Chroma subsampling.
    pub chroma: PyroWaveChroma,
    /// Colour description.
    pub color: PyroWaveColor,
    /// Frame rate numerator. 0 means the frames have no timing.
    pub frame_rate_num: u32,
    /// Frame rate denominator.
    pub frame_rate_den: u32,
    /// The bit depth the samples were taken at: 0 (unspecified), 8, 10 or 16.
    pub reference_bit_depth: u8,
}

impl Pwv1Header {
    /// Size of the header in a file.
    pub const SIZE: usize = 24;
    const MAGIC: u32 = u32::from_le_bytes(*b"PWV1");

    /// The header's bytes.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let seq = SequenceHeader {
            width: self.width,
            height: self.height,
            sequence: 0,
            total_blocks: 0,
            code: 0,
            chroma: self.chroma,
            color: self.color,
        };
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&Self::MAGIC.to_le_bytes());
        out[4..12].copy_from_slice(&seq.to_file_bytes());
        out[12..16].copy_from_slice(&self.frame_rate_num.to_le_bytes());
        out[16..20].copy_from_slice(&self.frame_rate_den.to_le_bytes());
        out[20] = self.reference_bit_depth;
        out[21] = 1;
        out
    }

    /// Parse a header, or `None` if `bytes` does not start with one.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE
            || u32::from_le_bytes(bytes[0..4].try_into().unwrap()) != Self::MAGIC
            || bytes[21] != 1
        {
            return None;
        }
        let seq = SequenceHeader::parse(&bytes[4..12]);
        Some(Self {
            width: seq.width,
            height: seq.height,
            chroma: seq.chroma,
            color: seq.color,
            frame_rate_num: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            frame_rate_den: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            reference_bit_depth: bytes[20],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_header_round_trips() {
        let header = BlockHeader {
            ballot: 0xa5c3,
            payload_words: 0xabc,
            sequence: 5,
            quant_code: 0x7e,
            block_index: 0x12_3456,
        };
        let bytes = header.to_bytes();
        assert!(!BlockHeader::is_extended(&bytes));
        assert_eq!(BlockHeader::parse(&bytes), header);
        // The ballot is the first u16, then payload words, sequence, extended.
        assert_eq!(&bytes[0..2], &0xa5c3u16.to_le_bytes());
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 0xabc | 5 << 12);
        assert_eq!(bytes[4], 0x7e);
    }

    #[test]
    fn sequence_header_matches_the_c_bitfields() {
        let header = SequenceHeader {
            width: 1920,
            height: 1080,
            sequence: 3,
            total_blocks: 1234,
            code: 0,
            chroma: PyroWaveChroma::Yuv444,
            color: PyroWaveColor::HDR10,
        };
        let bytes = header.to_bytes();
        assert!(BlockHeader::is_extended(&bytes));
        assert_eq!(SequenceHeader::parse(&bytes), header);
        let w0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(w0, 1919 | 1079 << 14 | 3 << 28 | 1 << 31);
        let w1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(w1, 1234 | 1 << 26 | 1 << 27 | 1 << 28 | 1 << 29);
    }

    #[test]
    fn quant_codes_round_trip_and_round_down() {
        for code in 0..=(20u8 << 3 | 7) {
            assert_eq!(encode_quant(decode_quant(code)), code, "code {code}");
        }
        // Scale 1/4096 is 2^-12: exponent 16, mantissa 0.
        assert_eq!(encode_quant(1.0 / 4096.0), 16 << 3);
        // A scale between two codes takes the lower one.
        let between = decode_quant(16 << 3 | 3) * 1.01;
        assert_eq!(encode_quant(between), 16 << 3 | 3);
        assert_eq!(decode_quant_scale(6), 1.0);
    }

    #[test]
    fn pwv1_header_round_trips() {
        let header = Pwv1Header {
            width: 333,
            height: 218,
            chroma: PyroWaveChroma::Yuv420,
            color: PyroWaveColor::SDR,
            frame_rate_num: 60,
            frame_rate_den: 1,
            reference_bit_depth: 8,
        };
        let bytes = header.to_bytes();
        assert_eq!(&bytes[0..4], b"PWV1");
        assert_eq!(Pwv1Header::parse(&bytes), Some(header));
        // The reserved fields of the embedded header stay zero.
        let w0 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(w0 >> 28, 0);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) & 0x3ff_ffff,
            0
        );
    }
}
