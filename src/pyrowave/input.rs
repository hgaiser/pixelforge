//! Frames from pixelforge's shared input path: [`Frame`](crate::Frame)s of
//! [`SourceImage`](crate::SourceImage)s, YUV or RGB, for the PyroWave
//! encoder.
//!
//! Such a frame lands in two images of the encoder's own, a luma plane and
//! a plane of interleaved Cb and Cr, the semi-planar layout of NV12 and
//! P010. The colour converter writes exactly that, and a two-plane YUV image
//! copies into it plane for plane. The encoder reads the chroma plane twice,
//! through views that swizzle Cb and then Cr into the first component, as
//! upstream reads NV12.

use ash::vk;

use super::bitstream::{PyroWaveChroma, PyroWaveColor};
use super::encoder::PyroWaveConfig;
use super::gpu::{Commands, Image};
use super::planes::PyroWavePlaneFormat;
use crate::converter::{ColorConverter, ColorConverterConfig, ColorRange, ColorSpec, OutputFormat};
use crate::encoder::Source;
use crate::encoder::input::SourceOwnership;
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::vulkan::VideoContext;

/// The colour space and range a conversion from RGB writes for `color`.
fn target_space(color: &PyroWaveColor) -> Result<(ColorSpec, ColorRange)> {
    let range = if color.limited_range {
        ColorRange::Limited
    } else {
        ColorRange::Full
    };
    match (
        color.bt2020_primaries,
        color.pq_transfer,
        color.hlg_transfer,
        color.bt2020_matrix,
    ) {
        (false, false, false, false) => Ok((ColorSpec::Srgb, range)),
        (true, true, false, true) => Ok((ColorSpec::Bt2020Pq, range)),
        (true, false, true, true) => Ok((ColorSpec::Bt2020Hlg, range)),
        _ => Err(PixelForgeError::InvalidInput(format!(
            "no conversion from RGB produces {color:?}; use the primaries, transfer and \
             matrix of PyroWaveColor::SDR, PyroWaveColor::HDR10 or PyroWaveColor::HLG"
        ))),
    }
}

/// The colour converter's configuration for `config`, if it has an RGB source.
pub(crate) fn converter_config(config: &PyroWaveConfig) -> Result<Option<ColorConverterConfig>> {
    let Source::Rgb(rgb) = config.source else {
        return Ok(None);
    };
    let (target, range) = target_space(&config.color)?;
    if matches!(target, ColorSpec::Bt2020Pq | ColorSpec::Bt2020Hlg)
        && config.input_format == PyroWavePlaneFormat::Unorm8
    {
        return Err(PixelForgeError::InvalidInput(
            "HDR needs 16-bit planes: set the input format to PyroWavePlaneFormat::Unorm16"
                .to_string(),
        ));
    }
    let output = match (config.chroma, config.input_format) {
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm8) => OutputFormat::NV12,
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm16) => OutputFormat::P010,
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm8) => OutputFormat::YUV444,
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm16) => OutputFormat::YUV444P10,
    };
    let mut converter = ColorConverterConfig::new(
        config.width,
        config.height,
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
    if !converter.conversion_supported() {
        return Err(converter.unsupported_conversion());
    }
    Ok(Some(converter))
}

/// The colour description the frames carry: `config.color`, except that
/// frames the converter made from RGB at 4:2:0 have their chroma sited on
/// the left sample, which is where the converter puts it.
pub(crate) fn header_color(config: &PyroWaveConfig) -> PyroWaveColor {
    let converted = matches!(config.source, Source::Rgb(_));
    PyroWaveColor {
        chroma_siting_left: config.color.chroma_siting_left
            || (converted && config.chroma == PyroWaveChroma::Yuv420),
        ..config.color
    }
}

/// The encoder's own luma and chroma images, and the converter that fills
/// them from RGB.
pub(crate) struct FrameInputs {
    luma: Image,
    chroma: Image,
    views: [vk::ImageView; 3],
    luma_size: (u32, u32),
    chroma_size: (u32, u32),
    converter: Option<ColorConverter>,
}

impl FrameInputs {
    pub fn new(context: &VideoContext, config: &PyroWaveConfig) -> Result<Self> {
        let (luma_format, chroma_format) = match config.input_format {
            PyroWavePlaneFormat::Unorm8 => (vk::Format::R8_UNORM, vk::Format::R8G8_UNORM),
            PyroWavePlaneFormat::Unorm16 => (vk::Format::R16_UNORM, vk::Format::R16G16_UNORM),
        };
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let luma_size = (config.width, config.height);
        let chroma_size = config.chroma.chroma_size(config.width, config.height);
        let mut luma = Image::new(context, luma_format, luma_size, 1, 1, usage)?;
        let mut chroma = Image::new(context, chroma_format, chroma_size, 1, 1, usage)?;
        let identity = vk::ComponentMapping::default();
        let only = |c| vk::ComponentMapping {
            r: c,
            g: c,
            b: c,
            a: c,
        };
        let views = [
            luma.view_with(luma_format, identity)?,
            chroma.view_with(chroma_format, only(vk::ComponentSwizzle::R))?,
            chroma.view_with(chroma_format, only(vk::ComponentSwizzle::G))?,
        ];
        let converter = converter_config(config)?
            .map(|c| ColorConverter::new(context.clone(), c))
            .transpose()?;

        // Into GENERAL once, where they stay.
        let mut commands = Commands::new(context)?;
        commands.begin()?;
        let barriers = [luma.image, chroma.image].map(|image| {
            vk::ImageMemoryBarrier2::default()
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color_range())
        });
        commands.image_barriers(&barriers);
        commands.submit(&[])?;
        commands.wait()?;

        Ok(Self {
            luma,
            chroma,
            views,
            luma_size,
            chroma_size,
            converter,
        })
    }

    /// Y, Cb and Cr, in `GENERAL`.
    pub fn views(&self) -> [vk::ImageView; 3] {
        self.views
    }

    /// Whether frames are converted from RGB.
    pub fn converts(&self) -> bool {
        self.converter.is_some()
    }

    /// Convert `image` into the planes after `waits`, in a submission of its
    /// own. Returns the point after which the planes are written and `image`
    /// is free.
    pub fn convert(
        &mut self,
        image: vk::Image,
        ownership: SourceOwnership,
        waits: &[vk::SemaphoreSubmitInfo<'static>],
        signals: &[vk::SemaphoreSubmitInfo<'static>],
    ) -> Result<TimelinePoint> {
        let converter = self
            .converter
            .as_mut()
            .expect("convert is only called with an RGB source");
        converter.convert_into_planes(
            image,
            ownership,
            self.luma.image,
            self.chroma.image,
            waits,
            signals,
        )
    }

    /// Record the copy of `image`, a two-plane YUV image, into the planes,
    /// with its acquire and release as `ownership` says, ready for the
    /// encoder's shaders to sample.
    pub fn record_copy(
        &self,
        context: &VideoContext,
        commands: &Commands,
        image: vk::Image,
        ownership: SourceOwnership,
    ) {
        let family = context.compute_queue_family();
        commands.image_barriers(&[ownership.acquire_barrier(
            image,
            family,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        )]);
        // The last frame's reads of the planes finish first.
        commands.barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let copy = |plane, target, (width, height)| {
            let region = vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: plane,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_offset: vk::Offset3D::default(),
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
            };
            (target, region)
        };
        for (target, region) in [
            copy(
                vk::ImageAspectFlags::PLANE_0,
                self.luma.image,
                self.luma_size,
            ),
            copy(
                vk::ImageAspectFlags::PLANE_1,
                self.chroma.image,
                self.chroma_size,
            ),
        ] {
            unsafe {
                context.device().cmd_copy_image(
                    commands.cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    vk::ImageLayout::GENERAL,
                    &[region],
                )
            };
        }
        commands.image_barriers(&[ownership.release_barrier(
            image,
            family,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COPY,
        )]);
        commands.barrier(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RgbFormat, RgbSource};

    fn rgb(chroma: PyroWaveChroma) -> PyroWaveConfig {
        PyroWaveConfig::new(64, 64, chroma).with_source(Source::Rgb(RgbSource::new(
            RgbFormat::BGRA,
            ColorSpec::Srgb,
        )))
    }

    #[test]
    fn rgb_converts_to_the_semi_planar_outputs() {
        let config = converter_config(&rgb(PyroWaveChroma::Yuv420))
            .unwrap()
            .unwrap();
        assert_eq!(config.output_format, OutputFormat::NV12);
        let config = rgb(PyroWaveChroma::Yuv444).with_input_format(PyroWavePlaneFormat::Unorm16);
        let config = converter_config(&config).unwrap().unwrap();
        assert_eq!(config.output_format, OutputFormat::YUV444P10);
        assert!(
            converter_config(&PyroWaveConfig::new(64, 64, PyroWaveChroma::Yuv420))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn hdr_needs_16_bits_and_a_known_space() {
        let hdr = rgb(PyroWaveChroma::Yuv420).with_color(PyroWaveColor::HDR10);
        assert!(converter_config(&hdr).is_err());
        let hdr = hdr.with_input_format(PyroWavePlaneFormat::Unorm16);
        let config = converter_config(&hdr).unwrap().unwrap();
        assert_eq!(config.target, ColorSpec::Bt2020Pq);
        let hlg = rgb(PyroWaveChroma::Yuv420).with_color(PyroWaveColor::HLG);
        assert!(converter_config(&hlg).is_err());
        let hlg = hlg.with_input_format(PyroWavePlaneFormat::Unorm16);
        assert_eq!(
            converter_config(&hlg).unwrap().unwrap().target,
            ColorSpec::Bt2020Hlg
        );
        let mixed = rgb(PyroWaveChroma::Yuv420).with_color(PyroWaveColor {
            bt2020_primaries: true,
            ..PyroWaveColor::SDR
        });
        assert!(converter_config(&mixed).is_err());
        // HDR is tone mapped to SDR.
        let linear = PyroWaveConfig::new(64, 64, PyroWaveChroma::Yuv420).with_source(Source::Rgb(
            RgbSource::new(RgbFormat::RGBA16F, ColorSpec::Bt709Linear),
        ));
        let config = converter_config(&linear).unwrap().unwrap();
        assert_eq!(config.target, ColorSpec::Srgb);
    }

    #[test]
    fn converted_420_frames_say_their_chroma_is_on_the_left() {
        assert!(header_color(&rgb(PyroWaveChroma::Yuv420)).chroma_siting_left);
        assert!(!header_color(&rgb(PyroWaveChroma::Yuv444)).chroma_siting_left);
        let yuv = PyroWaveConfig::new(64, 64, PyroWaveChroma::Yuv420);
        assert!(!header_color(&yuv).chroma_siting_left);
    }
}
