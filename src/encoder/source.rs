//! What the frames an encoder is given are, and how they become YUV.
//!
//! The caller describes the source once, in [`EncodeConfig::source`]. The
//! encoder then picks the [`Conversion`] that gets it to the stream's YUV, so
//! a caller never chooses between the colour converter and the encoder's own
//! RGB conversion, and always submits frames the same way.

use super::rgb::rgb_input_bit_depth;
use super::{BitDepth, ChromaFormat, EncodeConfig, StreamColor};
use crate::converter::{ColorConverterConfig, ColorRange, ColorSpec, OutputFormat, RgbFormat};
use crate::error::{PixelForgeError, Result};
use crate::vulkan::VideoContext;

/// What the frames handed to an [`Encoder`](crate::Encoder) are.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Source {
    /// YUV frames, already in the encoder's chroma format and bit depth.
    #[default]
    Yuv,
    /// RGB frames, which pixelforge converts to YUV.
    Rgb(RgbSource),
}

/// RGB frames, and what their pixels mean.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbSource {
    /// How the pixels are laid out.
    pub format: RgbFormat,
    /// What the pixel values mean.
    pub color: ColorSpec,
    /// How bright the source's white is, in nits, overriding
    /// [`ColorSpec::reference_white_nits`]. Only used when encoding SDR
    /// content to HDR.
    pub reference_white_nits: Option<f32>,
    /// The brightest light of an HDR source, in nits (1000 by default). Only
    /// used when encoding HDR content to SDR, which tone maps it to white.
    pub peak_nits: Option<f32>,
    /// The frames' size, when it is not the encoder's. The colour converter
    /// then scales each frame to fit the encoded picture, keeping its aspect
    /// ratio, with black bars where the shapes differ.
    pub size: Option<(u32, u32)>,
}

impl RgbSource {
    /// RGB frames in `format`, holding colours in `color`.
    pub fn new(format: RgbFormat, color: ColorSpec) -> Self {
        Self {
            format,
            color,
            reference_white_nits: None,
            peak_nits: None,
            size: None,
        }
    }

    /// Frames of `width` × `height`, which the encoder scales to its own
    /// size where that differs.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width, height));
        self
    }

    /// Whether frames of this source have to be scaled for an encoder of
    /// `width` × `height`.
    pub(crate) fn scales_to(&self, width: u32, height: u32) -> bool {
        self.size.is_some_and(|size| size != (width, height))
    }

    /// Override how bright the source's white is, in nits.
    pub fn with_reference_white_nits(mut self, nits: f32) -> Self {
        self.reference_white_nits = Some(nits);
        self
    }

    /// Say how bright an HDR source gets, in nits, such as its mastering
    /// display's peak.
    pub fn with_peak_nits(mut self, nits: f32) -> Self {
        self.peak_nits = Some(nits);
        self
    }
}

/// Which conversion an encoder should use for an RGB [`Source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConversionPreference {
    /// The encoder's own conversion where the device can do it, the colour
    /// converter otherwise.
    #[default]
    Auto,
    /// The encoder's own conversion, or fail.
    Encoder,
    /// The colour converter's compute shader, even where the encoder could
    /// convert.
    Shader,
}

/// The conversion an [`Encoder`](crate::Encoder) uses, see
/// [`Encoder::conversion`](crate::Encoder::conversion).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conversion {
    /// The source is already YUV.
    None,
    /// The encoder converts RGB itself, through
    /// `VK_VALVE_video_encode_rgb_conversion`. Its input image is RGB.
    Encoder,
    /// The colour converter converts RGB into the encoder's YUV input image.
    Shader,
}

/// The conversion an encoder will use, and what it needs for it.
pub(crate) struct Plan {
    pub conversion: Conversion,
    /// The RGB format the encoder converts from, for [`Conversion::Encoder`].
    pub rgb_input: Option<RgbFormat>,
    /// The colour converter's configuration, for [`Conversion::Shader`].
    pub converter: Option<ColorConverterConfig>,
}

/// The colour space and range a conversion from RGB writes for `color`, if
/// one can.
pub(crate) fn target_space(color: &StreamColor) -> Option<(ColorSpec, ColorRange)> {
    match *color {
        StreamColor::Sdr { range } => Some((ColorSpec::Srgb, range)),
        StreamColor::Sdr601 { range } => Some((ColorSpec::Bt601, range)),
        StreamColor::Hdr10 { range } => Some((ColorSpec::Bt2020Pq, range)),
        StreamColor::Hlg { range } => Some((ColorSpec::Bt2020Hlg, range)),
        StreamColor::Other(_) => None,
    }
}

/// The YUV the colour converter has to write for this encoder.
fn shader_output(chroma_format: ChromaFormat, bit_depth: BitDepth) -> Option<OutputFormat> {
    match (chroma_format, bit_depth) {
        (ChromaFormat::Yuv420, BitDepth::Eight) => Some(OutputFormat::NV12),
        (ChromaFormat::Yuv420, BitDepth::Ten) => Some(OutputFormat::P010),
        (ChromaFormat::Yuv444, BitDepth::Eight) => Some(OutputFormat::YUV444),
        (ChromaFormat::Yuv444, BitDepth::Ten) => Some(OutputFormat::YUV444P10),
        _ => None,
    }
}

/// Check that a packed picture and the coded size agree: both are public.
fn check_packed_size(config: &EncodeConfig) -> Result<()> {
    let Some((width, height)) = config.packed_picture else {
        return Ok(());
    };
    let coded = (config.dimensions.width, config.dimensions.height);
    let expected = super::packed_yuv444_size(width, height);
    if width == 0 || height == 0 || coded != expected {
        return Err(PixelForgeError::InvalidInput(format!(
            "a {width}x{height} picture packs into {}x{}, not {}x{}",
            expected.0, expected.1, coded.0, coded.1
        )));
    }
    Ok(())
}

/// Pick the conversion for `config` on this device.
pub(crate) fn plan(context: &VideoContext, config: &EncodeConfig) -> Result<Plan> {
    let rgb = match config.source {
        Source::Yuv => {
            if config.packed_picture.is_some() {
                return Err(PixelForgeError::InvalidInput(
                    "packing 4:4:4 needs an RGB source".to_string(),
                ));
            }
            if config.conversion != ConversionPreference::Auto {
                return Err(PixelForgeError::InvalidInput(format!(
                    "conversion preference {:?} needs an RGB source",
                    config.conversion
                )));
            }
            return Ok(Plan {
                conversion: Conversion::None,
                rgb_input: None,
                converter: None,
            });
        }
        Source::Rgb(rgb) => rgb,
    };

    let (target, range) = target_space(&config.color).ok_or_else(|| {
        PixelForgeError::InvalidInput(format!(
            "no conversion from RGB produces {:?}; use StreamColor::Sdr or StreamColor::Hdr10",
            config.color
        ))
    })?;
    if config.packed_picture.is_some() && config.chroma_format != ChromaFormat::Yuv420 {
        return Err(PixelForgeError::InvalidInput(
            "packed 4:4:4 is carried in a 4:2:0 stream".to_string(),
        ));
    }
    check_packed_size(config)?;
    let encoder = encoder_conversion(context, config, &rgb, target);
    let shader = shader_conversion(context, config, &rgb, target, range);

    let use_encoder = match config.conversion {
        ConversionPreference::Encoder => {
            encoder?;
            true
        }
        ConversionPreference::Shader => false,
        ConversionPreference::Auto => match &encoder {
            Ok(()) => true,
            Err(e) => {
                tracing::debug!("RGB input: the encoder cannot convert ({e}); using the shader");
                false
            }
        },
    };
    if use_encoder {
        return Ok(Plan {
            conversion: Conversion::Encoder,
            rgb_input: Some(rgb.format),
            converter: None,
        });
    }
    Ok(Plan {
        conversion: Conversion::Shader,
        rgb_input: None,
        converter: Some(shader?),
    })
}

/// Why the encoder cannot do this conversion itself, if it cannot.
fn encoder_conversion(
    context: &VideoContext,
    config: &EncodeConfig,
    rgb: &RgbSource,
    target: ColorSpec,
) -> Result<()> {
    // What no device can do is the configuration's fault; what this one
    // cannot is the device's.
    let no = |reason: String| {
        Err(PixelForgeError::InvalidInput(format!(
            "RGB input: {reason}"
        )))
    };
    let not_here = |reason: String| {
        Err(PixelForgeError::NoSuitableDevice(format!(
            "RGB input: {reason}"
        )))
    };
    if config.packed_picture.is_some() {
        return no("only the colour converter packs 4:4:4".to_string());
    }
    if rgb.scales_to(config.dimensions.width, config.dimensions.height) {
        return no(format!(
            "{:?} frames have to be scaled to {}x{}, which only the colour converter does",
            rgb.size, config.dimensions.width, config.dimensions.height
        ));
    }
    if !context.has_video_encode_rgb_conversion() {
        return not_here("the device has no VK_VALVE_video_encode_rgb_conversion".to_string());
    }
    // BT.601 is sRGB with another matrix.
    let only_matrix =
        rgb.color == target || (rgb.color == ColorSpec::Srgb && target == ColorSpec::Bt601);
    if !only_matrix {
        return no(format!(
            "{:?} to {target:?} needs more than a YUV matrix",
            rgb.color
        ));
    }
    match rgb_input_bit_depth(rgb.format) {
        Some(depth)
            if config.chroma_format == ChromaFormat::Yuv420 && config.bit_depth == depth => {}
        Some(depth) => {
            return no(format!(
                "{:?} converts to {depth:?} 4:2:0, the encoder is set up for {:?} {:?}",
                rgb.format, config.bit_depth, config.chroma_format
            ));
        }
        None => return no(format!("{:?} needs tone mapping first", rgb.format)),
    }
    if !context.supports_rgb_encode_input(config.codec, rgb.format, config.color) {
        return not_here(format!(
            "the driver does not convert {:?} to {:?} for {:?}",
            rgb.format, config.color, config.codec
        ));
    }
    Ok(())
}

/// The colour converter's configuration for this conversion, or why the
/// shader cannot do it.
fn shader_conversion(
    context: &VideoContext,
    config: &EncodeConfig,
    rgb: &RgbSource,
    target: ColorSpec,
    range: ColorRange,
) -> Result<ColorConverterConfig> {
    if !context.has_push_descriptor() {
        return Err(PixelForgeError::NoSuitableDevice(
            "RGB input: the colour converter needs VK_KHR_push_descriptor".to_string(),
        ));
    }
    let output = shader_output(config.chroma_format, config.bit_depth).ok_or_else(|| {
        PixelForgeError::InvalidInput(format!(
            "RGB input: the colour converter does not write {:?} {:?}",
            config.chroma_format, config.bit_depth
        ))
    })?;
    let mut converter = ColorConverterConfig::new(
        config.dimensions.width,
        config.dimensions.height,
        rgb.format,
        output,
        rgb.color,
        target,
        range,
    );
    converter.reference_white_nits = rgb.reference_white_nits;
    if let Some(peak) = rgb.peak_nits {
        converter.source_peak_nits = peak;
    }
    converter.input_size = rgb.size;
    converter.packed_picture = config.packed_picture;
    if !converter.conversion_supported() {
        return Err(converter.unsupported_conversion());
    }
    Ok(converter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::ColorDescription;

    #[test]
    fn target_space_follows_the_stream_colour() {
        assert_eq!(
            target_space(&StreamColor::default()),
            Some((ColorSpec::Srgb, ColorRange::Limited))
        );
        assert_eq!(
            target_space(&StreamColor::Hdr10 {
                range: ColorRange::Full
            }),
            Some((ColorSpec::Bt2020Pq, ColorRange::Full))
        );
        assert_eq!(
            target_space(&StreamColor::Sdr601 {
                range: ColorRange::Limited
            }),
            Some((ColorSpec::Bt601, ColorRange::Limited))
        );
        assert_eq!(
            target_space(&StreamColor::Other(ColorDescription::bt601())),
            None
        );
        // Even when the codes say BT.709: an RGB source names its target.
        assert_eq!(
            target_space(&StreamColor::Other(ColorDescription::bt709())),
            None
        );
    }

    #[test]
    fn a_source_of_another_size_is_scaled() {
        let rgb = RgbSource::new(RgbFormat::BGRx, ColorSpec::Srgb);
        assert!(!rgb.scales_to(1280, 720));
        assert!(!rgb.with_size(1280, 720).scales_to(1280, 720));
        assert!(rgb.with_size(3840, 2160).scales_to(1280, 720));
    }

    #[test]
    fn a_packed_stream_says_sdr() {
        let color = StreamColor::Hdr10 {
            range: ColorRange::Full,
        };
        let config = EncodeConfig::h265(1920, 1080).with_color(color);
        assert_eq!(config.stream_color(), color);
        let packed = config.with_packed_yuv444();
        assert_eq!(packed.packed_picture, Some((1920, 1080)));
        assert_eq!(
            (packed.dimensions.width, packed.dimensions.height),
            (1920, 2160)
        );
        assert_eq!(
            packed.stream_color(),
            StreamColor::Sdr {
                range: ColorRange::Full
            }
        );
        let bt601 = StreamColor::Sdr601 {
            range: ColorRange::Limited,
        };
        assert_eq!(packed.with_color(bt601).stream_color(), bt601);
    }

    #[test]
    fn a_packed_picture_has_to_fit_the_coded_size() {
        let mut config = EncodeConfig::h265(1920, 1080);
        assert!(check_packed_size(&config).is_ok());
        config = config.with_packed_yuv444();
        assert!(check_packed_size(&config).is_ok());
        config.dimensions.height = 1080;
        assert!(check_packed_size(&config).is_err());
    }

    #[test]
    fn shader_output_matches_the_encoder() {
        assert_eq!(
            shader_output(ChromaFormat::Yuv420, BitDepth::Ten),
            Some(OutputFormat::P010)
        );
        assert_eq!(shader_output(ChromaFormat::Yuv422, BitDepth::Eight), None);
    }
}
