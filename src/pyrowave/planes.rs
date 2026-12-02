//! Three-plane YCbCr images, the frames PyroWave encodes and decodes.

use ash::vk;

use super::bitstream::PyroWaveChroma;
use super::gpu::{Buffer, Commands, Image, Memory};
use crate::error::{PixelForgeError, Result};
use crate::vulkan::VideoContext;

/// The sample format of each plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyroWavePlaneFormat {
    /// 8 bits per sample, `R8_UNORM`.
    Unorm8,
    /// 16 bits per sample, `R16_UNORM`, little-endian on the CPU. 10-bit
    /// samples go in the high bits, as in P010, so that the full range of
    /// the plane is the full range of the samples.
    Unorm16,
}

impl PyroWavePlaneFormat {
    /// The Vulkan format of a plane.
    pub fn vk_format(self) -> vk::Format {
        match self {
            Self::Unorm8 => vk::Format::R8_UNORM,
            Self::Unorm16 => vk::Format::R16_UNORM,
        }
    }

    /// Bytes per sample.
    pub fn sample_size(self) -> usize {
        match self {
            Self::Unorm8 => 1,
            Self::Unorm16 => 2,
        }
    }
}

/// Y, Cb and Cr as three images on the GPU, always in `GENERAL` layout.
///
/// The images can be sampled (the encoder reads them), written as storage
/// images (the decoder writes them) and copied to and from. On the CPU, a
/// frame is the three planes one after the other, each row tightly packed.
pub struct PyroWavePlanes {
    context: VideoContext,
    images: [Image; 3],
    views: [vk::ImageView; 3],
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    format: PyroWavePlaneFormat,
    commands: Commands,
    staging: Option<Buffer>,
}

impl PyroWavePlanes {
    /// Planes for `width` x `height` frames.
    pub fn new(
        context: &VideoContext,
        width: u32,
        height: u32,
        chroma: PyroWaveChroma,
        format: PyroWavePlaneFormat,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PixelForgeError::InvalidInput(format!(
                "planes of {width}x{height}"
            )));
        }
        let vk_format = format.vk_format();
        let features = unsafe {
            context
                .instance()
                .get_physical_device_format_properties(context.physical_device(), vk_format)
        }
        .optimal_tiling_features;
        let needed = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST;
        if !features.contains(needed) {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "{vk_format:?} images cannot be sampled, stored and copied on this device"
            )));
        }

        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let chroma_size = chroma.chroma_size(width, height);
        let sizes = [(width, height), chroma_size, chroma_size];
        let mut images = [
            Image::new(context, vk_format, sizes[0], 1, 1, usage)?,
            Image::new(context, vk_format, sizes[1], 1, 1, usage)?,
            Image::new(context, vk_format, sizes[2], 1, 1, usage)?,
        ];
        let mut views = [vk::ImageView::null(); 3];
        for (view, image) in views.iter_mut().zip(&mut images) {
            *view = image.view(vk_format, vk::ImageViewType::TYPE_2D, 0, 0, 1)?;
        }

        let mut planes = Self {
            context: context.clone(),
            images,
            views,
            width,
            height,
            chroma,
            format,
            commands: Commands::new(context)?,
            staging: None,
        };
        // Into GENERAL once, where they stay.
        planes.commands.begin()?;
        planes.transition(
            vk::ImageLayout::UNDEFINED,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        planes.commands.submit(&[])?;
        planes.commands.wait()?;
        Ok(planes)
    }

    /// The image of each plane.
    pub fn images(&self) -> [vk::Image; 3] {
        [
            self.images[0].image,
            self.images[1].image,
            self.images[2].image,
        ]
    }

    /// A view of each plane.
    pub fn views(&self) -> [vk::ImageView; 3] {
        self.views
    }

    /// Width and height of the luma plane.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Chroma subsampling.
    pub fn chroma(&self) -> PyroWaveChroma {
        self.chroma
    }

    /// Sample format.
    pub fn format(&self) -> PyroWavePlaneFormat {
        self.format
    }

    fn plane_sizes(&self) -> [(u32, u32); 3] {
        let chroma = self.chroma.chroma_size(self.width, self.height);
        [(self.width, self.height), chroma, chroma]
    }

    /// The size in bytes of a frame on the CPU.
    pub fn frame_size(&self) -> usize {
        self.plane_sizes()
            .iter()
            .map(|&(w, h)| (w * h) as usize * self.format.sample_size())
            .sum()
    }

    fn transition(
        &self,
        old_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barriers = self.images().map(|image| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        });
        self.commands.image_barriers(&barriers);
    }

    fn staging(&mut self, usage: vk::BufferUsageFlags, memory: Memory) -> Result<&mut Buffer> {
        let size = self.frame_size() as u64;
        // One buffer does for both directions, in memory the CPU reads fast.
        if self.staging.is_none() {
            self.staging = Some(Buffer::new(
                &self.context,
                size,
                usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                memory,
            )?);
        }
        Ok(self.staging.as_mut().unwrap())
    }

    fn copy_regions(&self) -> Vec<(vk::Image, vk::BufferImageCopy)> {
        let mut offset = 0u64;
        self.plane_sizes()
            .iter()
            .zip(self.images())
            .map(|(&(w, h), image)| {
                let region = vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                };
                offset += (w * h) as u64 * self.format.sample_size() as u64;
                (image, region)
            })
            .collect()
    }

    /// Copy a frame from the CPU: the Y plane, then Cb, then Cr, rows tightly
    /// packed, 16-bit samples little-endian. Waits until the copy is done.
    pub fn upload(&mut self, data: &[u8]) -> Result<()> {
        if data.len() != self.frame_size() {
            return Err(PixelForgeError::InvalidInput(format!(
                "a frame of these planes is {} bytes, not {}",
                self.frame_size(),
                data.len()
            )));
        }
        self.commands.begin()?;
        self.staging(vk::BufferUsageFlags::empty(), Memory::Readback)?
            .write(0, data)?;
        let staging = self.staging.as_ref().unwrap().buffer;
        // Everything before (a read by the encoder, say) finishes first.
        self.commands.barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        for (image, region) in self.copy_regions() {
            unsafe {
                self.context.device().cmd_copy_buffer_to_image(
                    self.commands.cmd,
                    staging,
                    image,
                    vk::ImageLayout::GENERAL,
                    &[region],
                )
            };
        }
        self.commands.barrier(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        self.commands.submit(&[])?;
        self.commands.wait()
    }

    /// Copy the frame to the CPU, laid out as [`Self::upload`] takes it.
    /// Waits for all work submitted before on the compute queue.
    pub fn download(&mut self) -> Result<Vec<u8>> {
        self.commands.begin()?;
        self.staging(vk::BufferUsageFlags::empty(), Memory::Readback)?;
        let staging = self.staging.as_ref().unwrap().buffer;
        self.commands.barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        for (image, region) in self.copy_regions() {
            unsafe {
                self.context.device().cmd_copy_image_to_buffer(
                    self.commands.cmd,
                    image,
                    vk::ImageLayout::GENERAL,
                    staging,
                    &[region],
                )
            };
        }
        self.commands.barrier(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        self.commands.submit(&[])?;
        self.commands.wait()?;
        let size = self.frame_size();
        Ok(self.staging.as_ref().unwrap().read()?[..size].to_vec())
    }
}
