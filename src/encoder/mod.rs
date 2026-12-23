//! Encoder types, configuration, and shared utilities.
//!
//! This module provides:
//! - Core encoder types and configuration (`EncodeConfig`, `EncodedPacket`, etc.)
//! - GOP structure management (`gop` module) - reusable for H.264/H.265.

pub(crate) mod api;
pub(crate) mod av1;
mod bframes;
pub(crate) mod codec;
#[cfg(feature = "dmabuf")]
pub mod external;
pub(crate) mod frame;
pub(crate) mod gop;
pub(crate) mod h264;
pub(crate) mod h265;
pub(crate) mod input;
pub(crate) mod pipeline;
pub(crate) mod profile;
pub(crate) mod references;
pub(crate) mod resources;
pub(crate) mod rgb;
mod source;
mod source_image;
pub(crate) mod support;

use ash::vk;

use crate::converter::ColorRange;

// Default encoder configuration constants.

/// Default frame rate (frames per second).
pub(crate) const DEFAULT_FRAME_RATE: u32 = 30;

/// Default GOP (Group of Pictures) size.
pub(crate) const DEFAULT_GOP_SIZE: u32 = 30;

/// Default QP (quantization parameter) for H.264.
pub(crate) const DEFAULT_H264_QP: u32 = 26;

/// Default QP (quantization parameter) for H.265.
pub(crate) const DEFAULT_H265_QP: u32 = 28;

/// Default quantizer index for AV1.
pub(crate) const DEFAULT_AV1_Q_INDEX: u32 = 128;

/// Default maximum number of reference frames.
pub(crate) const DEFAULT_MAX_REFERENCE_FRAMES: u32 = 4;

/// Video codec types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// H.264/AVC codec.
    H264,
    /// H.265/HEVC codec.
    H265,
    /// AV1 codec.
    AV1,
}

/// Chroma subsampling: how many chroma samples there are per luma sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaFormat {
    /// YUV 4:2:0 (half horizontal and vertical chroma resolution).
    #[default]
    Yuv420,
    /// YUV 4:2:2 (half horizontal chroma resolution).
    Yuv422,
    /// YUV 4:4:4 (full chroma resolution).
    Yuv444,
}

impl From<ChromaFormat> for vk::VideoChromaSubsamplingFlagsKHR {
    fn from(format: ChromaFormat) -> Self {
        match format {
            ChromaFormat::Yuv420 => vk::VideoChromaSubsamplingFlagsKHR::TYPE_420,
            ChromaFormat::Yuv422 => vk::VideoChromaSubsamplingFlagsKHR::TYPE_422,
            ChromaFormat::Yuv444 => vk::VideoChromaSubsamplingFlagsKHR::TYPE_444,
        }
    }
}

impl ChromaFormat {
    /// Calculate frame size in bytes for given dimensions.
    pub fn frame_size(&self, width: u32, height: u32) -> usize {
        let luma_size = (width * height) as usize;
        match self {
            ChromaFormat::Yuv420 => luma_size * 3 / 2, // Y + U/4 + V/4
            ChromaFormat::Yuv422 => luma_size * 2,     // Y + U/2 + V/2
            ChromaFormat::Yuv444 => luma_size * 3,     // Y + U + V
        }
    }

    /// Returns chroma divisor (horizontal, vertical) for the chroma format.
    pub fn chroma_div(&self) -> (u32, u32) {
        match self {
            ChromaFormat::Yuv444 => (1, 1),
            ChromaFormat::Yuv422 => (2, 1),
            ChromaFormat::Yuv420 => (2, 2),
        }
    }
}

/// Bit depth for video encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BitDepth {
    /// 8-bit per component (standard).
    #[default]
    Eight,
    /// 10-bit per component (HDR, Main10 profile).
    Ten,
}

impl From<BitDepth> for vk::VideoComponentBitDepthFlagsKHR {
    fn from(depth: BitDepth) -> Self {
        match depth {
            BitDepth::Eight => vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            BitDepth::Ten => vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
        }
    }
}

/// How the encoder spends bits, with the values that mode needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControl {
    /// Every frame at one quantizer, and no bitrate target.
    Cqp {
        /// The QP, 0 to 51, for H.264 and H.265; the quantizer index, 0 to
        /// 255, for AV1. Lower is better quality and more bits.
        qp: u32,
    },
    /// A constant bitrate.
    Cbr {
        /// Bits per second.
        bitrate: u32,
    },
    /// A variable bitrate around a target, up to a peak.
    Vbr {
        /// Average bits per second.
        target: u32,
        /// Peak bits per second, at least `target`.
        max: u32,
    },
}

impl RateControl {
    /// The default for `codec`: a constant quantizer of middling quality.
    pub fn default_for(codec: Codec) -> Self {
        Self::Cqp {
            qp: match codec {
                Codec::H264 => DEFAULT_H264_QP,
                Codec::H265 => DEFAULT_H265_QP,
                Codec::AV1 => DEFAULT_AV1_Q_INDEX,
            },
        }
    }

    /// Why this cannot be used for `codec`, if it cannot.
    pub(crate) fn check(&self, codec: Codec) -> crate::error::Result<()> {
        let invalid = |reason: String| Err(crate::error::PixelForgeError::InvalidInput(reason));
        match *self {
            Self::Cqp { qp } => {
                let max = if codec == Codec::AV1 { 255 } else { 51 };
                if qp > max {
                    return invalid(format!(
                        "{codec:?} takes a quantizer of 0 to {max}, not {qp}"
                    ));
                }
            }
            Self::Cbr { bitrate: 0 } | Self::Vbr { target: 0, .. } => {
                return invalid("a bitrate of 0".to_string());
            }
            Self::Vbr { target, max } if max < target => {
                return invalid(format!(
                    "a peak bitrate of {max} is below the target of {target}"
                ));
            }
            Self::Cbr { .. } | Self::Vbr { .. } => {}
        }
        Ok(())
    }

    /// Why an encoder made with `initial` cannot change to this, if it
    /// cannot: the mode has to stay, and the peak cannot go above the one it
    /// was made with.
    pub(crate) fn check_change_from(&self, initial: RateControl) -> crate::error::Result<()> {
        let invalid = |reason: String| Err(crate::error::PixelForgeError::InvalidInput(reason));
        match (initial, *self) {
            (Self::Cqp { .. }, Self::Cqp { .. }) => Ok(()),
            (Self::Cbr { bitrate: limit }, Self::Cbr { bitrate: peak })
            | (Self::Vbr { max: limit, .. }, Self::Vbr { max: peak, .. }) => {
                if peak > limit {
                    return invalid(format!(
                        "a peak bitrate of {peak} is above the {limit} the encoder was made with"
                    ));
                }
                Ok(())
            }
            _ => invalid(format!(
                "the rate control mode cannot change, from {initial:?} to {self:?}"
            )),
        }
    }
}

/// Encode usage hints.
/// Allows encoder to potentially make smarter choices with appropriate usage hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncodeUsageHint {
    /// Default usage - no specific usage hint given to encoder.
    #[default]
    Default,
    /// Transcoding usage - hint that encoding will be done in conjunction with decoding.
    Transcoding,
    /// Streaming usage - hint that the output will be sent over network.
    Streaming,
    /// Recording usage - hint that the output will be used for offline consumption.
    Recording,
    /// Conferencing usage - hint that the output will be used for video conferencing.
    Conferencing,
}

impl From<EncodeUsageHint> for vk::VideoEncodeUsageFlagsKHR {
    fn from(hint: EncodeUsageHint) -> Self {
        match hint {
            EncodeUsageHint::Default => vk::VideoEncodeUsageFlagsKHR::DEFAULT,
            EncodeUsageHint::Transcoding => vk::VideoEncodeUsageFlagsKHR::TRANSCODING,
            EncodeUsageHint::Streaming => vk::VideoEncodeUsageFlagsKHR::STREAMING,
            EncodeUsageHint::Recording => vk::VideoEncodeUsageFlagsKHR::RECORDING,
            EncodeUsageHint::Conferencing => vk::VideoEncodeUsageFlagsKHR::CONFERENCING,
        }
    }
}

/// Encode content hints.
/// Allows encoder to potentially make smarter choices with appropriate content hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncodeContentHint {
    /// Default content - no specific content hint given to encoder.
    #[default]
    Default,
    /// Camera content - hint that the content is from a camera.
    Camera,
    /// Desktop content - hint that the content is from desktop.
    Desktop,
    /// Rendered content - hint that the content is rendered (i.e. game).
    Rendered,
}

impl From<EncodeContentHint> for vk::VideoEncodeContentFlagsKHR {
    fn from(hint: EncodeContentHint) -> Self {
        match hint {
            EncodeContentHint::Default => vk::VideoEncodeContentFlagsKHR::DEFAULT,
            EncodeContentHint::Camera => vk::VideoEncodeContentFlagsKHR::CAMERA,
            EncodeContentHint::Desktop => vk::VideoEncodeContentFlagsKHR::DESKTOP,
            EncodeContentHint::Rendered => vk::VideoEncodeContentFlagsKHR::RENDERED,
        }
    }
}

/// Encoder tuning modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncoderTuningMode {
    /// Default mode - encoder specific default tuning.
    #[default]
    Default,
    /// High-quality mode - focus on quality over encoding speed.
    HighQuality,
    /// Low-latency mode - focus on encoding speed over quality.
    LowLatency,
    /// Ultra-low-latency mode - focus on highest encoding speed with a hit to quality.
    UltraLowLatency,
    /// Lossless mode - tune encoder for lossless output.
    Lossless,
}

impl From<EncoderTuningMode> for vk::VideoEncodeTuningModeKHR {
    fn from(mode: EncoderTuningMode) -> Self {
        match mode {
            EncoderTuningMode::Default => vk::VideoEncodeTuningModeKHR::DEFAULT,
            EncoderTuningMode::HighQuality => vk::VideoEncodeTuningModeKHR::HIGH_QUALITY,
            EncoderTuningMode::LowLatency => vk::VideoEncodeTuningModeKHR::LOW_LATENCY,
            EncoderTuningMode::UltraLowLatency => vk::VideoEncodeTuningModeKHR::ULTRA_LOW_LATENCY,
            EncoderTuningMode::Lossless => vk::VideoEncodeTuningModeKHR::LOSSLESS,
        }
    }
}

/// Frame types in encoded stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    /// Instantaneous Decoder Refresh frame.
    Idr,
    /// Intra-coded frame.
    I,
    /// Predicted frame.
    P,
    /// Bi-predicted frame.
    B,
}

/// Video dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Frames per second, as a fraction: 30000/1001 for 29.97.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRate {
    /// Frames.
    pub numerator: u32,
    /// Seconds.
    pub denominator: u32,
}

/// What the stream says about its colours: for an RGB source, also what the
/// encoder converts to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamColor {
    /// SDR: BT.709 primaries, transfer and matrix.
    Sdr {
        /// The luma and chroma range.
        range: ColorRange,
    },
    /// SDR in BT.601 (525 lines): primaries, transfer and matrix.
    Sdr601 {
        /// The luma and chroma range.
        range: ColorRange,
    },
    /// HDR10: BT.2020 primaries and matrix, with the PQ transfer.
    Hdr10 {
        /// The luma and chroma range.
        range: ColorRange,
    },
    /// HLG: BT.2020 primaries and matrix, with the HLG transfer.
    Hlg {
        /// The luma and chroma range.
        range: ColorRange,
    },
    /// Any other H.273 description, for a YUV source whose pixels already
    /// are in it. No conversion from RGB produces one, so [`Encoder::new`]
    /// refuses it for [`Source::Rgb`].
    Other(ColorDescription),
}

impl Default for StreamColor {
    /// SDR, limited range: what players assume when a stream says nothing.
    fn default() -> Self {
        Self::Sdr {
            range: ColorRange::Limited,
        }
    }
}

impl StreamColor {
    /// The H.273 description written into the stream.
    pub fn description(&self) -> ColorDescription {
        match *self {
            Self::Sdr { range } => ColorDescription::bt709().with_full_range(range.is_full()),
            Self::Sdr601 { range } => ColorDescription::bt601().with_full_range(range.is_full()),
            Self::Hdr10 { range } => ColorDescription::bt2020_pq().with_full_range(range.is_full()),
            Self::Hlg { range } => ColorDescription::bt2020_hlg().with_full_range(range.is_full()),
            Self::Other(desc) => desc,
        }
    }
}

/// Video signal color description for VUI parameters.
///
/// Describes how color is encoded in the video stream, allowing decoders
/// to correctly interpret the color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct ColorDescription {
    /// Color primaries (1=BT.709, 6=BT.601, 9=BT.2020).
    pub color_primaries: u8,
    /// Transfer characteristics (1=BT.709, 6=BT.601, 16=ST2084/PQ).
    pub transfer_characteristics: u8,
    /// Matrix coefficients (1=BT.709, 6=BT.601, 9=BT.2020 NCL).
    pub matrix_coefficients: u8,
    /// Full range (true) or limited/TV range (false).
    pub full_range: bool,
}

impl ColorDescription {
    // H.273 code points for the fields above.
    const PRIMARIES_BT709: u8 = 1;
    const PRIMARIES_BT601: u8 = 6;
    const PRIMARIES_BT2020: u8 = 9;
    const TRANSFER_BT709: u8 = 1;
    const TRANSFER_BT601: u8 = 6;
    const TRANSFER_ST2084_PQ: u8 = 16;
    const TRANSFER_ARIB_STD_B67: u8 = 18;
    const MATRIX_BT709: u8 = 1;
    const MATRIX_BT601: u8 = 6;
    const MATRIX_BT2020_NCL: u8 = 9;

    /// BT.709 color description (standard SDR, limited range).
    pub fn bt709() -> Self {
        Self {
            color_primaries: Self::PRIMARIES_BT709,
            transfer_characteristics: Self::TRANSFER_BT709,
            matrix_coefficients: Self::MATRIX_BT709,
            full_range: false,
        }
    }

    /// BT.601 color description (525-line SDR, limited range).
    pub fn bt601() -> Self {
        Self {
            color_primaries: Self::PRIMARIES_BT601,
            transfer_characteristics: Self::TRANSFER_BT601,
            matrix_coefficients: Self::MATRIX_BT601,
            full_range: false,
        }
    }

    /// BT.2020 with PQ transfer function (HDR10).
    pub fn bt2020_pq() -> Self {
        Self {
            color_primaries: Self::PRIMARIES_BT2020,
            transfer_characteristics: Self::TRANSFER_ST2084_PQ,
            matrix_coefficients: Self::MATRIX_BT2020_NCL,
            full_range: false,
        }
    }

    /// BT.2020 with the HLG transfer function (ARIB STD-B67).
    pub fn bt2020_hlg() -> Self {
        Self {
            transfer_characteristics: Self::TRANSFER_ARIB_STD_B67,
            ..Self::bt2020_pq()
        }
    }

    /// Set full range (0-255) rather than limited/TV range (16-235).
    pub fn with_full_range(mut self, full_range: bool) -> Self {
        self.full_range = full_range;
        self
    }

    /// Whether this description makes the stream HDR.
    ///
    /// The transfer function (PQ or HLG) is what decides it; primaries and
    /// luma range do not.
    pub fn is_hdr(&self) -> bool {
        matches!(
            self.transfer_characteristics,
            Self::TRANSFER_ST2084_PQ | Self::TRANSFER_ARIB_STD_B67
        )
    }
}

/// Encode configuration.
#[derive(Debug, Clone)]
#[must_use]
pub struct EncodeConfig {
    /// Video codec to use.
    pub codec: Codec,
    /// Video dimensions.
    pub dimensions: Dimensions,
    /// Chroma format (chroma subsampling).
    pub chroma_format: ChromaFormat,
    /// Bit depth per component.
    pub bit_depth: BitDepth,
    /// How the encoder spends bits. Checked by [`Encoder::new`].
    pub rate_control: RateControl,
    /// Frames per second.
    pub frame_rate: FrameRate,
    /// GOP size (distance between IDR frames).
    pub gop_size: u32,
    /// Maximum number of reference frames kept in the DPB: the window that
    /// [`Encoder::invalidate_reference_frames`](crate::Encoder::invalidate_reference_frames)
    /// can recover from. Each frame predicts from only as many of the newest
    /// as the device allows, which can be fewer. The device's DPB size can
    /// also lower it.
    pub max_reference_frames: u32,
    /// The most references one frame predicts from, capped at the device's limit;
    /// `None` predicts from as many as the device allows. Fewer cost less to
    /// encode, and the rest of the window stays for invalidation. B-frames
    /// still predict from one reference on each side.
    pub active_reference_frames: Option<u32>,
    /// Whether the encoder asks the client to acknowledge frames, and keeps
    /// the newest one acknowledged for recovery; see
    /// [`Self::with_acknowledged_references`].
    pub acknowledged_references: bool,
    /// How many B-frames go between two reference frames; see
    /// [`Self::with_b_frames`].
    pub b_frames: u32,
    /// Whether B-frames are references; see
    /// [`Self::with_b_frame_references`].
    pub b_frame_references: BFrameReferences,
    /// VBV/HRD virtual buffer size in milliseconds, for
    /// [`RateControl::Cbr`] and [`RateControl::Vbr`].
    /// Controls how much the encoder can deviate from the target bitrate
    /// on a per-frame basis. Smaller values produce more uniform frame
    /// sizes.
    pub virtual_buffer_size_ms: u32,
    /// Initial VBV buffer fullness in milliseconds, for
    /// [`RateControl::Cbr`] and [`RateControl::Vbr`].
    /// Controls how much budget the encoder has for IDR/I-frames.
    /// Setting this to 0 constrains IDR frames to the same budget as
    /// P-frames. Setting it equal to `virtual_buffer_size_ms` gives
    /// IDR frames maximum headroom.
    pub initial_virtual_buffer_size_ms: u32,
    /// What the stream says about its colours. SDR, limited range, by
    /// default; see [`Self::with_color`].
    pub color: StreamColor,
    /// What the frames handed to the encoder are. YUV by default; see
    /// [`Self::with_source`].
    pub source: Source,
    /// The picture's size, for a stream that carries it as packed 4:4:4; see
    /// [`Self::with_packed_yuv444`].
    pub packed_picture: Option<(u32, u32)>,
    /// Which conversion to use for an RGB source; see
    /// [`Self::with_conversion`].
    pub conversion: ConversionPreference,
    /// Usage hint for encoding.
    pub encode_usage_hint: EncodeUsageHint,
    /// Content hint for encoding.
    pub encode_content_hint: EncodeContentHint,
    /// Encoder tuning mode.
    pub encoder_tuning_mode: EncoderTuningMode,
    /// The driver's quality level; see [`Self::with_quality_level`].
    pub quality_level: u32,
}

/// The size of the 4:2:0 picture that carries a picture of `width` × `height`
/// as packed 4:4:4, see [`EncodeConfig::with_packed_yuv444`].
pub fn packed_yuv444_size(width: u32, height: u32) -> (u32, u32) {
    (
        width.next_multiple_of(64),
        height.next_multiple_of(8).saturating_mul(2),
    )
}

impl EncodeConfig {
    /// Create a new `codec` encode configuration with default settings.
    pub fn new(codec: Codec, width: u32, height: u32) -> Self {
        assert!(width > 0, "width must be non-zero");
        assert!(height > 0, "height must be non-zero");

        Self {
            codec,
            dimensions: Dimensions { width, height },
            chroma_format: ChromaFormat::Yuv420,
            bit_depth: BitDepth::Eight,
            rate_control: RateControl::default_for(codec),
            frame_rate: FrameRate {
                numerator: DEFAULT_FRAME_RATE,
                denominator: 1,
            },
            gop_size: DEFAULT_GOP_SIZE,
            max_reference_frames: DEFAULT_MAX_REFERENCE_FRAMES,
            active_reference_frames: None,
            acknowledged_references: false,
            b_frames: 0,
            b_frame_references: BFrameReferences::Flat,
            virtual_buffer_size_ms: 1000,
            initial_virtual_buffer_size_ms: 1000,
            color: StreamColor::default(),
            source: Source::Yuv,
            packed_picture: None,
            conversion: ConversionPreference::Auto,
            encode_usage_hint: EncodeUsageHint::Default,
            encode_content_hint: EncodeContentHint::Default,
            encoder_tuning_mode: EncoderTuningMode::Default,
            quality_level: 0,
        }
    }

    /// Create a new H.264 encode configuration with default settings.
    pub fn h264(width: u32, height: u32) -> Self {
        Self::new(Codec::H264, width, height)
    }

    /// Create a new H.265/HEVC encode configuration with default settings.
    pub fn h265(width: u32, height: u32) -> Self {
        Self::new(Codec::H265, width, height)
    }

    /// Create a new AV1 encode configuration with default settings.
    pub fn av1(width: u32, height: u32) -> Self {
        Self::new(Codec::AV1, width, height)
    }

    /// Set how the encoder spends bits.
    pub fn with_rate_control(mut self, rate_control: RateControl) -> Self {
        self.rate_control = rate_control;
        self
    }

    /// Set the chroma format (chroma subsampling).
    pub fn with_chroma_format(mut self, format: ChromaFormat) -> Self {
        self.chroma_format = format;
        self
    }

    /// Set the bit depth (8 or 10 bit).
    pub fn with_bit_depth(mut self, depth: BitDepth) -> Self {
        self.bit_depth = depth;
        self
    }

    /// Set the frame rate.
    pub fn with_frame_rate(mut self, numerator: u32, denominator: u32) -> Self {
        self.frame_rate = FrameRate {
            numerator,
            denominator,
        };
        self
    }

    /// Set the GOP size.
    pub fn with_gop_size(mut self, size: u32) -> Self {
        self.gop_size = size;
        self
    }

    /// Set the maximum reference frames kept in the DPB (see
    /// [`max_reference_frames`](Self::max_reference_frames)).
    pub fn with_max_reference_frames(mut self, count: u32) -> Self {
        self.max_reference_frames = count;
        self
    }

    /// Ask the client to acknowledge frames, and keep the newest frame it
    /// acknowledged as a reference for as long as the codec allows.
    ///
    /// Now and then a packet has
    /// [`EncodedPacket::asks_acknowledgement`] set. When the client has
    /// decoded that frame, pass its `pts` to
    /// [`Encoder::acknowledge_reference`](crate::Encoder::acknowledge_reference).
    /// The encoder then keeps that frame, the anchor, outside the window of
    /// [`max_reference_frames`](Self::max_reference_frames), until a newer one
    /// is acknowledged. So
    /// [`Encoder::invalidate_reference_frames`](crate::Encoder::invalidate_reference_frames)
    /// can recover from the anchor when the loss covers the whole window,
    /// where it would otherwise fall back to an IDR.
    ///
    /// The anchor and the frame that waits for its acknowledgement take two
    /// DPB slots, which come out of the window when the device has no more.
    /// The anchor is let go when the codec can no longer refer back to it:
    /// after about 240 frames in H.264 and H.265, 120 in AV1. This is
    /// Moonlight's "LTR frame" acknowledgement, done with ordinary
    /// references.
    pub fn with_acknowledged_references(mut self, enabled: bool) -> Self {
        self.acknowledged_references = enabled;
        self
    }

    /// Set the most references a frame predicts from (see
    /// [`active_reference_frames`](Self::active_reference_frames)).
    pub fn with_active_reference_frames(mut self, count: u32) -> Self {
        self.active_reference_frames = Some(count);
        self
    }

    /// Encode `count` B-frames between two reference frames, at most
    /// [`MAX_B_FRAMES`]. 0, the default, encodes none and adds no latency.
    ///
    /// A B-frame predicts from a frame shown after it, so it is encoded only
    /// once that frame was submitted. That adds `count` frames of latency,
    /// and it changes what [`Encoder::submit`] gives back: the future of the
    /// k-th submit resolves with the k-th packet of the stream, in decode
    /// order, which is the packet of another frame. So a future may resolve
    /// only after later submits, and `block_on(encoder.submit(frame)?)`
    /// never returns. Keep the futures in a queue, and call
    /// [`Encoder::flush`] at the end of the stream before draining it.
    ///
    /// Three more things change. [`Encoder::invalidate_reference_frames`]
    /// makes the next frame an IDR. A DMA-BUF is copied at submit and not
    /// read directly. And a frame written into an
    /// [`InputSlot`] cannot ask for a release sync_file,
    /// because the encode that reads it may come later than the call.
    ///
    /// [`Encoder::new`] returns an error if the device cannot encode
    /// B-frames for the profile; see
    /// [`VideoContext::supports_b_frames`](crate::VideoContext::supports_b_frames).
    pub fn with_b_frames(mut self, count: u32) -> Self {
        self.b_frames = count;
        self
    }

    /// Choose whether B-frames are references, see [`BFrameReferences`].
    pub fn with_b_frame_references(mut self, references: BFrameReferences) -> Self {
        self.b_frame_references = references;
        self
    }

    /// Set the VBV/HRD virtual buffer size in milliseconds.
    /// Smaller values produce more uniform frame sizes at the cost of
    /// quality variation during scene changes.
    pub fn with_virtual_buffer_size_ms(mut self, ms: u32) -> Self {
        self.virtual_buffer_size_ms = ms;
        self
    }

    /// Set the initial VBV buffer fullness in milliseconds.
    /// Use 0 to tightly constrain IDR/I-frame sizes.
    pub fn with_initial_virtual_buffer_size_ms(mut self, ms: u32) -> Self {
        self.initial_virtual_buffer_size_ms = ms;
        self
    }

    /// Set what the stream says about its colours.
    ///
    /// For [`Source::Rgb`] it is also what the encoder converts to:
    /// any [`StreamColor`] but [`StreamColor::Other`].
    pub fn with_color(mut self, color: StreamColor) -> Self {
        self.color = color;
        self
    }

    /// Say what the frames handed to the encoder are.
    ///
    /// For [`Source::Rgb`], the encoder converts them to the YUV that
    /// [`Self::color`] says. [`Encoder::new`] picks how, see [`Conversion`].
    pub fn with_source(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    /// Carry the picture's full-resolution chroma in a 4:2:0 stream, for a
    /// decoder that has no 4:4:4: "packed 4:4:4", as Nightjar unpacks it.
    ///
    /// The configuration's size is the picture's, and becomes the coded
    /// picture's: [`packed_yuv444_size`]. The luma of the upper half is the
    /// picture's. The chroma planes hold the chroma of the even columns, and
    /// the luma of the lower half that of the odd columns, U left and V right.
    ///
    /// [`Self::color`] still says what the samples are. The stream itself says
    /// SDR, whatever that is, so that no player treats the coded picture as an
    /// HDR one: tell the decoder's side in another way.
    ///
    /// Needs [`Source::Rgb`] and [`ChromaFormat::Yuv420`].
    pub fn with_packed_yuv444(mut self) -> Self {
        let Dimensions { width, height } = self.dimensions;
        self.packed_picture = Some((width, height));
        let (width, height) = packed_yuv444_size(width, height);
        self.dimensions = Dimensions { width, height };
        self
    }

    /// What the stream says its colour is.
    pub(crate) fn stream_color(&self) -> StreamColor {
        match (self.packed_picture, self.color) {
            // Already SDR, and the matrix has to be the one of the samples.
            (None, color) | (Some(_), color @ StreamColor::Sdr601 { .. }) => color,
            (Some(_), color) => StreamColor::Sdr {
                range: match color.description().full_range {
                    true => ColorRange::Full,
                    false => ColorRange::Limited,
                },
            },
        }
    }

    /// Choose the conversion for an RGB source, rather than let
    /// [`Encoder::new`] pick. For tests, and for comparing the two.
    pub fn with_conversion(mut self, preference: ConversionPreference) -> Self {
        self.conversion = preference;
        self
    }

    /// Set the usage hint for encoding.
    pub fn with_encode_usage_hint(mut self, hint: EncodeUsageHint) -> Self {
        self.encode_usage_hint = hint;
        self
    }

    /// Set the content hint for encoding.
    pub fn with_encode_content_hint(mut self, hint: EncodeContentHint) -> Self {
        self.encode_content_hint = hint;
        self
    }

    /// Set the encoder tuning mode.
    pub fn with_encoder_tuning_mode(mut self, mode: EncoderTuningMode) -> Self {
        self.encoder_tuning_mode = mode;
        self
    }

    /// Set the driver's quality level. 0 (the default) is the fastest. A
    /// higher level searches more: the stream is smaller at the same quality,
    /// and each frame takes longer to encode. No level adds frames of delay.
    ///
    /// The highest level is one less than what
    /// [`VideoContext::encode_quality_levels`](crate::VideoContext::encode_quality_levels)
    /// returns, and it differs between devices and codecs. [`Encoder::new`]
    /// returns an error for a level the device does not have.
    ///
    /// On an NVIDIA RTX 5080 (driver 615.78.08) at 1080p, AV1 at level 6
    /// needs about 5% fewer bits than at level 0, and each frame takes about
    /// 1.9 ms more.
    pub fn with_quality_level(mut self, level: u32) -> Self {
        self.quality_level = level;
        self
    }
}

pub use api::Encoder;
pub use bframes::{BFrameReferences, BFrameSupport, MAX_B_FRAMES};
pub use frame::{Frame, InputSlot};
pub use pipeline::EncodeFuture;
pub use source::{Conversion, ConversionPreference, RgbSource, Source};

pub use source_image::{Handoff, SourceImage};

/// Statistic about the encoded video packet.
#[derive(Debug, Clone, Default)]
pub struct EncodedPacketStats {
    /// GPU encode time in nanoseconds, or `None` when the video encode queue
    /// has no timestamps.
    pub gpu_time_ns: Option<u64>,
    /// CPU wall time in nanoseconds (submission + fence wait + readback)
    pub frame_latency_ns: u64,
    /// Wall latency in nanoseconds, from the start of the encode submit until
    /// the bitstream is read back.
    pub wall_latency_ns: u64,
}

/// Encoded video packet.
#[derive(Debug, Clone)]
pub struct EncodedPacket {
    /// Encoded bitstream data.
    pub data: Vec<u8>,
    /// Frame type.
    pub frame_type: FrameType,
    /// Whether this is the first frame shown after
    /// [`Encoder::invalidate_reference_frames`](crate::Encoder::invalidate_reference_frames)
    /// returned `true`: it predicts only from frames before the loss, so a
    /// client that stopped decoding at the loss can start again here.
    /// Moonlight's protocol marks it as frame type 5. Never set on a key frame.
    pub is_recovery_frame: bool,
    /// Whether the client should acknowledge this frame once it has decoded
    /// it, with
    /// [`Encoder::acknowledge_reference`](crate::Encoder::acknowledge_reference).
    /// Only with
    /// [`EncodeConfig::with_acknowledged_references`]. Moonlight's protocol
    /// calls it an LTR frame.
    pub asks_acknowledgement: bool,
    /// Presentation timestamp: the number of the frame in the order it was
    /// submitted.
    pub pts: u64,
    /// Decode timestamp. Equal to `pts` without B-frames, and for AV1,
    /// whose packets are in display order. With B-frames in H.264 and H.265
    /// it counts the packets, and starts below zero so that it is never
    /// after `pts`.
    pub dts: i64,
    /// Stats about the packet.
    pub stats: EncodedPacketStats,
}

impl EncodedPacket {
    /// Whether a decoder can start at this packet: an IDR frame.
    pub fn is_key_frame(&self) -> bool {
        self.frame_type == FrameType::Idr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ChromaFormat tests.
    mod chroma_format_tests {
        use super::*;

        #[test]
        fn test_yuv420_frame_size() {
            // YUV420: Y = width * height, U = Y/4, V = Y/4 -> total = Y * 1.5
            let size = ChromaFormat::Yuv420.frame_size(1920, 1080);
            let expected = (1920 * 1080) * 3 / 2; // 3110400
            assert_eq!(size, expected);
        }

        #[test]
        fn test_yuv422_frame_size() {
            // YUV422: Y = width * height, U = Y/2, V = Y/2 -> total = Y * 2
            let size = ChromaFormat::Yuv422.frame_size(1920, 1080);
            let expected = (1920 * 1080) * 2; // 4147200
            assert_eq!(size, expected);
        }

        #[test]
        fn test_yuv444_frame_size() {
            // YUV444: Y = width * height, U = Y, V = Y -> total = Y * 3
            let size = ChromaFormat::Yuv444.frame_size(1920, 1080);
            let expected = (1920 * 1080) * 3; // 6220800
            assert_eq!(size, expected);
        }

        #[test]
        fn test_small_resolution() {
            // Test with small resolution.
            let size = ChromaFormat::Yuv420.frame_size(320, 240);
            let expected = (320 * 240) * 3 / 2; // 115200
            assert_eq!(size, expected);
        }

        #[test]
        fn test_4k_resolution() {
            // Test with 4K resolution.
            let size = ChromaFormat::Yuv420.frame_size(3840, 2160);
            let expected = (3840 * 2160) * 3 / 2; // 12441600
            assert_eq!(size, expected);
        }

        #[test]
        fn test_default() {
            assert_eq!(ChromaFormat::default(), ChromaFormat::Yuv420);
        }

        #[test]
        fn test_vk_chroma_subsampling_conversion() {
            let vk_420: vk::VideoChromaSubsamplingFlagsKHR = ChromaFormat::Yuv420.into();
            assert_eq!(vk_420, vk::VideoChromaSubsamplingFlagsKHR::TYPE_420);

            let vk_422: vk::VideoChromaSubsamplingFlagsKHR = ChromaFormat::Yuv422.into();
            assert_eq!(vk_422, vk::VideoChromaSubsamplingFlagsKHR::TYPE_422);

            let vk_444: vk::VideoChromaSubsamplingFlagsKHR = ChromaFormat::Yuv444.into();
            assert_eq!(vk_444, vk::VideoChromaSubsamplingFlagsKHR::TYPE_444);
        }
    }

    // BitDepth tests.
    mod bit_depth_tests {
        use super::*;

        #[test]
        fn test_default() {
            assert_eq!(BitDepth::default(), BitDepth::Eight);
        }

        #[test]
        fn test_vk_bit_depth_conversion() {
            let vk_8: vk::VideoComponentBitDepthFlagsKHR = BitDepth::Eight.into();
            assert_eq!(vk_8, vk::VideoComponentBitDepthFlagsKHR::TYPE_8);

            let vk_10: vk::VideoComponentBitDepthFlagsKHR = BitDepth::Ten.into();
            assert_eq!(vk_10, vk::VideoComponentBitDepthFlagsKHR::TYPE_10);
        }
    }

    // RateControl tests.
    mod rate_control_tests {
        use super::*;

        #[test]
        fn a_change_keeps_the_mode_and_stays_below_the_peak() {
            let cbr = RateControl::Cbr { bitrate: 8_000_000 };
            let vbr = RateControl::Vbr {
                target: 6_000_000,
                max: 8_000_000,
            };
            let cqp = RateControl::Cqp { qp: 26 };

            assert!(
                RateControl::Cbr { bitrate: 2_000_000 }
                    .check_change_from(cbr)
                    .is_ok()
            );
            assert!(cbr.check_change_from(cbr).is_ok());
            assert!(
                RateControl::Cbr { bitrate: 8_000_001 }
                    .check_change_from(cbr)
                    .is_err()
            );

            let lower = RateControl::Vbr {
                target: 1_000_000,
                max: 2_000_000,
            };
            assert!(lower.check_change_from(vbr).is_ok());
            let above = RateControl::Vbr {
                target: 6_000_000,
                max: 9_000_000,
            };
            assert!(above.check_change_from(vbr).is_err());

            assert!(RateControl::Cqp { qp: 40 }.check_change_from(cqp).is_ok());

            assert!(cbr.check_change_from(vbr).is_err());
            assert!(vbr.check_change_from(cbr).is_err());
            assert!(cqp.check_change_from(cbr).is_err());
            assert!(cbr.check_change_from(cqp).is_err());
        }

        #[test]
        fn defaults_are_a_constant_quantizer() {
            assert_eq!(
                RateControl::default_for(Codec::H264),
                RateControl::Cqp { qp: 26 }
            );
            assert_eq!(
                RateControl::default_for(Codec::AV1),
                RateControl::Cqp { qp: 128 }
            );
        }

        #[test]
        fn check_refuses_what_cannot_work() {
            assert!(RateControl::Cqp { qp: 51 }.check(Codec::H264).is_ok());
            assert!(RateControl::Cqp { qp: 52 }.check(Codec::H265).is_err());
            assert!(RateControl::Cqp { qp: 255 }.check(Codec::AV1).is_ok());
            assert!(RateControl::Cbr { bitrate: 0 }.check(Codec::H264).is_err());
            assert!(
                RateControl::Vbr {
                    target: 8_000_000,
                    max: 6_000_000
                }
                .check(Codec::H264)
                .is_err()
            );
            assert!(
                RateControl::Vbr {
                    target: 6_000_000,
                    max: 8_000_000
                }
                .check(Codec::H264)
                .is_ok()
            );
        }
    }

    // EncodeConfig tests.
    mod encode_config_tests {
        use super::*;

        #[test]
        fn test_h264_defaults() {
            let config = EncodeConfig::h264(1920, 1080);

            assert_eq!(config.codec, Codec::H264);
            assert_eq!(config.dimensions.width, 1920);
            assert_eq!(config.dimensions.height, 1080);
            assert_eq!(config.chroma_format, ChromaFormat::Yuv420);
            assert_eq!(config.bit_depth, BitDepth::Eight);
            assert_eq!(config.rate_control, RateControl::Cqp { qp: 26 });
            assert_eq!(config.gop_size, 30);
            assert_eq!(config.frame_rate.numerator, 30);
            assert_eq!(config.frame_rate.denominator, 1);
            // The fastest level, for the lowest latency.
            assert_eq!(config.quality_level, 0);
        }

        #[test]
        fn test_with_quality_level() {
            let config = EncodeConfig::av1(1920, 1080).with_quality_level(6);
            assert_eq!(config.quality_level, 6);
        }

        #[test]
        fn test_h265_defaults() {
            let config = EncodeConfig::h265(3840, 2160);

            assert_eq!(config.codec, Codec::H265);
            assert_eq!(config.dimensions.width, 3840);
            assert_eq!(config.dimensions.height, 2160);
            // H.265 uses slightly higher QP.
            assert_eq!(config.rate_control, RateControl::Cqp { qp: 28 });
        }

        #[test]
        fn test_with_rate_control() {
            let rate_control = RateControl::Cbr { bitrate: 8_000_000 };
            let config = EncodeConfig::h264(1920, 1080).with_rate_control(rate_control);

            assert_eq!(config.rate_control, rate_control);
        }

        #[test]
        fn test_with_chroma_format() {
            let config = EncodeConfig::h264(1920, 1080).with_chroma_format(ChromaFormat::Yuv444);

            assert_eq!(config.chroma_format, ChromaFormat::Yuv444);
        }

        #[test]
        fn test_with_bit_depth() {
            let config = EncodeConfig::h265(1920, 1080).with_bit_depth(BitDepth::Ten);

            assert_eq!(config.bit_depth, BitDepth::Ten);
        }

        #[test]
        fn test_with_frame_rate() {
            let config = EncodeConfig::h264(1920, 1080).with_frame_rate(60, 1);

            assert_eq!(config.frame_rate.numerator, 60);
            assert_eq!(config.frame_rate.denominator, 1);
        }

        #[test]
        fn test_with_gop_size() {
            let config = EncodeConfig::h264(1920, 1080).with_gop_size(60);

            assert_eq!(config.gop_size, 60);
        }

        #[test]
        fn test_with_max_reference_frames() {
            let config = EncodeConfig::h264(1920, 1080).with_max_reference_frames(8);

            assert_eq!(config.max_reference_frames, 8);
        }

        #[test]
        fn test_av1_defaults() {
            let config = EncodeConfig::av1(2560, 1440);

            assert_eq!(config.codec, Codec::AV1);
            assert_eq!(config.dimensions.width, 2560);
            assert_eq!(config.dimensions.height, 1440);
            assert_eq!(config.chroma_format, ChromaFormat::Yuv420);
            assert_eq!(config.bit_depth, BitDepth::Eight);
            // AV1 uses a 0-255 quantizer index.
            assert_eq!(config.rate_control, RateControl::Cqp { qp: 128 });
            assert_eq!(config.gop_size, 30);
            assert_eq!(config.frame_rate.numerator, 30);
            assert_eq!(config.frame_rate.denominator, 1);
        }

        #[test]
        fn test_av1_builder_chaining() {
            let config = EncodeConfig::av1(1920, 1080)
                .with_rate_control(RateControl::Cqp { qp: 100 })
                .with_gop_size(60)
                .with_frame_rate(60, 1)
                .with_max_reference_frames(2);

            assert_eq!(config.codec, Codec::AV1);
            assert_eq!(config.rate_control, RateControl::Cqp { qp: 100 });
            assert_eq!(config.gop_size, 60);
            assert_eq!(config.frame_rate.numerator, 60);
            assert_eq!(config.max_reference_frames, 2);
        }

        #[test]
        fn test_builder_chaining() {
            let config = EncodeConfig::h264(1920, 1080)
                .with_rate_control(RateControl::Vbr {
                    target: 6_000_000,
                    max: 10_000_000,
                })
                .with_gop_size(120)
                .with_frame_rate(60, 1)
                .with_chroma_format(ChromaFormat::Yuv420)
                .with_bit_depth(BitDepth::Eight);

            assert_eq!(
                config.rate_control,
                RateControl::Vbr {
                    target: 6_000_000,
                    max: 10_000_000
                }
            );
            assert_eq!(config.gop_size, 120);
            assert_eq!(config.frame_rate.numerator, 60);
        }
    }

    // FrameType tests.
    mod frame_type_tests {
        use super::*;

        #[test]
        fn test_frame_types() {
            // Just test the enum variants exist and are distinct.
            assert_ne!(FrameType::Idr, FrameType::I);
            assert_ne!(FrameType::I, FrameType::P);
            assert_ne!(FrameType::P, FrameType::B);
        }
    }

    // EncodedPacket tests.
    mod encoded_packet_tests {
        use super::*;

        #[test]
        fn test_packet_creation() {
            let packet = EncodedPacket {
                data: vec![0x00, 0x00, 0x00, 0x01, 0x67],
                frame_type: FrameType::Idr,
                is_recovery_frame: false,
                asks_acknowledgement: false,
                pts: 0,
                dts: 0,
                stats: EncodedPacketStats::default(),
            };

            assert!(packet.is_key_frame());
            assert_eq!(packet.data.len(), 5);

            let packet = EncodedPacket {
                frame_type: FrameType::P,
                ..packet
            };
            assert!(!packet.is_key_frame());
        }
    }

    // Codec tests.
    mod codec_tests {
        use super::*;

        #[test]
        fn test_codec_variants() {
            assert_ne!(Codec::H264, Codec::H265);
            assert_ne!(Codec::H265, Codec::AV1);
        }
    }

    // ColorDescription tests.
    mod color_description_tests {
        use super::*;

        #[test]
        fn test_bt709() {
            let cd = ColorDescription::bt709();
            assert_eq!(cd.color_primaries, 1);
            assert_eq!(cd.transfer_characteristics, 1);
            assert_eq!(cd.matrix_coefficients, 1);
            assert!(!cd.full_range);
        }

        #[test]
        fn test_bt2020_pq() {
            let cd = ColorDescription::bt2020_pq();
            assert_eq!(cd.color_primaries, 9);
            assert_eq!(cd.transfer_characteristics, 16);
            assert_eq!(cd.matrix_coefficients, 9);
            assert!(!cd.full_range);
        }

        #[test]
        fn test_with_full_range() {
            let cd = ColorDescription::bt709().with_full_range(true);
            assert!(cd.full_range);
            // Only the range changes; the preset stays intact.
            assert_eq!(cd.with_full_range(false), ColorDescription::bt709());
        }

        #[test]
        fn test_is_hdr() {
            // The luma range doesn't decide it.
            for full_range in [false, true] {
                assert!(
                    ColorDescription::bt2020_pq()
                        .with_full_range(full_range)
                        .is_hdr()
                );
                assert!(
                    !ColorDescription::bt709()
                        .with_full_range(full_range)
                        .is_hdr()
                );
            }

            // Neither do the primaries: PQ on BT.709 primaries is still HDR.
            // 16 is the H.273 code point for ST 2084, written literally so the
            // test pins the constant rather than echoing it.
            let pq_709 = ColorDescription {
                transfer_characteristics: 16,
                ..ColorDescription::bt709()
            };
            assert!(pq_709.is_hdr());
        }
    }
}
