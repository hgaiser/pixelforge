//! DMA-BUF input for the PyroWave encoder: the video encoder's import and
//! allocation, for images the colour converter samples (an RGB source) or
//! that are copied into the encoder's planes (a YUV one).

use ash::vk;

use super::bitstream::PyroWaveChroma;
use super::encoder::PyroWaveEncoder;
use super::planes::PyroWavePlaneFormat;
use crate::encoder::Source;
use crate::encoder::external::{Access, DmaBuf, DmaBufFormat, DmaBufImage, InputPlan, Reader};
use crate::error::{PixelForgeError, Result};

impl PyroWaveEncoder {
    /// What this encoder reads as a DMA-BUF, and how.
    fn reader(&self) -> Result<Reader<'_>> {
        let config = self.config();
        let plan = match config.source {
            Source::Rgb(rgb) => InputPlan {
                vk_format: rgb.format.vk_format(),
                zero_copy: Access::Sample,
                fallback: None,
            },
            Source::Yuv => InputPlan {
                vk_format: match (config.chroma, config.input_format) {
                    (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm8) => {
                        vk::Format::G8_B8R8_2PLANE_420_UNORM
                    }
                    (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm16) => {
                        vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
                    }
                    (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm8) => {
                        vk::Format::G8_B8R8_2PLANE_444_UNORM
                    }
                    (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm16) => {
                        return Err(PixelForgeError::InvalidInput(
                            "DMA-BUF input: no DRM format for 16-bit 4:4:4 YUV".to_string(),
                        ));
                    }
                },
                // The planes are copied into the encoder's own.
                zero_copy: Access::Copy,
                fallback: None,
            },
        };
        Ok(Reader {
            context: self.context(),
            size: vk::Extent2D {
                width: config.width,
                height: config.height,
            },
            profile: None,
            owner: (self.id(), 0),
            plan,
        })
    }

    /// The DRM format this encoder takes as a DMA-BUF, and what it can do
    /// with each modifier the device knows for it.
    ///
    /// The format follows [`PyroWaveConfig::source`](super::PyroWaveConfig::source):
    /// the RGB format of an RGB source, which the colour converter reads
    /// where it is (`zero_copy`); for a YUV source NV12, P010 or NV24 by
    /// [`PyroWaveConfig::input_format`](super::PyroWaveConfig::input_format)
    /// and chroma, which is copied into the encoder's planes.
    pub fn dmabuf_format(&self) -> Result<DmaBufFormat> {
        self.reader()?.dmabuf_format()
    }

    /// Allocate a DMA-BUF of the encoder's size and format for a producer to
    /// write into, with one of `modifiers`. Export it with
    /// [`DmaBufImage::export`].
    pub fn allocate_input(&self, modifiers: &[u64]) -> Result<DmaBufImage> {
        self.reader()?.allocate_input(modifiers)
    }

    /// Import a producer's DMA-BUF, to submit with
    /// [`Frame::external`](crate::Frame::external). Only this encoder can
    /// read it.
    pub fn import(&self, buffer: &DmaBuf) -> Result<DmaBufImage> {
        self.reader()?.import(buffer)
    }
}
