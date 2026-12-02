//! The PyroWave decoder.

use ash::vk;

use super::assembler::Assembler;
use super::bitstream::{DECOMPOSITION_LEVELS, PyroWaveChroma, PyroWaveColor};
use super::encoder::require_support;
use super::gpu::{
    Binding, Buffer, Commands, Kernel, KernelInfo, Memory, Samplers, WaveletImages, push_bytes,
    wait_infos,
};
use super::layout::Layout;
use super::planes::{PyroWavePlaneFormat, PyroWavePlanes};
use super::shaders;
use crate::error::Result;
use crate::sync::TimelinePoint;
use crate::vulkan::VideoContext;

/// Zero bytes after the payload, so that no block makes the dequantization
/// shader read past the buffer, whatever its contents say.
///
/// The shader finds a block's planes and signs from its code words alone. At
/// most it reads 8 + 3 * 16 bytes of header and code words, 16 * 144 bytes
/// of planes (each 8x8 block: 24 bytes for the 4x2 subblocks' own planes
/// and 8 * 15 for the shared ones), 128 bytes of signs and one word more:
/// under 2500 bytes from the start of the block. Past the payload, a
/// malformed block reads these zeros; inside it, other blocks' bytes, which
/// spoils its own coefficients only.
const PAYLOAD_PADDING: usize = 4096;

/// What a frame needs before [`PyroWaveDecoder::is_ready_with`] decodes it
/// with blocks missing.
#[derive(Debug, Clone, Copy)]
pub struct PartialFrame<'a> {
    /// How many of the lowest resolutions must be complete: 1 is the LL
    /// band, each one more adds the bands that double the resolution. 2 is
    /// the default.
    pub pristine_bands: usize,
    /// The share of all blocks that must have arrived, 0.0 to 1.0. 0.9 is
    /// the default.
    pub min_ratio: f32,
    /// The encoder's [`active_block_mask`](super::PyroWaveFrame::active_block_mask)
    /// for the frame, if it was sent: blocks it marks empty are not counted
    /// as lost.
    pub active_blocks: Option<&'a [u32]>,
}

impl Default for PartialFrame<'_> {
    fn default() -> Self {
        Self {
            pristine_bands: 2,
            min_ratio: 0.9,
            active_blocks: None,
        }
    }
}

/// Where to decode a frame: one view per plane, Y, Cb and Cr.
///
/// The views must be of single-channel images with storage usage, in
/// `GENERAL` layout, usable on the context's compute queue, and sized as
/// [`PyroWaveInput`](super::PyroWaveInput) describes.
#[derive(Debug, Clone, Copy)]
pub struct PyroWaveOutput {
    /// The planes.
    pub views: [vk::ImageView; 3],
    /// Work on another queue to wait for before writing them.
    pub wait: Option<TimelinePoint>,
}

/// Decodes PyroWave frames on the context's compute queue.
///
/// Packets go in with [`Self::push_packet`], in any order and from any
/// number of frames: those of a newer frame replace what was collected,
/// those of an older one are dropped. Once [`Self::is_ready`] says so, decode.
///
/// Newer and older are by a 3-bit frame counter, so the decoder follows one
/// encoder's stream. When the sender starts a new stream, [`Self::clear`].
pub struct PyroWaveDecoder {
    context: VideoContext,
    layout: Layout,
    format: PyroWavePlaneFormat,
    assembler: Assembler,
    commands: Commands,
    wavelets: WaveletImages,
    samplers: Samplers,
    dequant: Kernel,
    /// Inverse transform without and with the DC shift of the output.
    idwt: [Kernel; 2],
    /// Where each block is in the payload, and the blocks, as the shader
    /// reads them: in the GPU's memory, copied from the staging buffers
    /// the CPU writes. The shader reads the payload a byte at a time, which
    /// is slow across PCIe.
    offsets: Buffer,
    payload: Buffer,
    offsets_staging: Buffer,
    payload_staging: Buffer,
    /// Bytes of the payload to copy for the next decode.
    payload_size: u64,
    output: Option<PyroWavePlanes>,
}

/// The shader's payload buffer and the staging buffer for it, of `size` bytes.
fn payload_buffers(context: &VideoContext, size: u64) -> Result<(Buffer, Buffer)> {
    Ok((
        Buffer::new(
            context,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            Memory::Device,
        )?,
        Buffer::new(
            context,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Memory::Upload,
        )?,
    ))
}

impl PyroWaveDecoder {
    /// A decoder for `width` x `height` frames, whose own output planes
    /// (see [`Self::decode`]) are `format`.
    pub fn new(
        context: VideoContext,
        width: u32,
        height: u32,
        chroma: PyroWaveChroma,
        format: PyroWavePlaneFormat,
    ) -> Result<Self> {
        Self::with_range_scale(context, width, height, chroma, format, 1.0)
    }

    /// As [`Self::new`], with the decoded samples scaled by `range_scale`
    /// before they are stored: 1023/65535 stores 10-bit values in the low
    /// bits of 16-bit planes, rounded once, as upstream's 10-bit output does.
    pub(crate) fn with_range_scale(
        context: VideoContext,
        width: u32,
        height: u32,
        chroma: PyroWaveChroma,
        format: PyroWavePlaneFormat,
        range_scale: f32,
    ) -> Result<Self> {
        let support = require_support(&context)?;
        let layout = Layout::new(width, height, chroma)?;
        let sampled = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let storage_image = vk::DescriptorType::STORAGE_IMAGE;
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        let idwt = |dc_shift: bool| {
            Kernel::new(
                &context,
                &KernelInfo {
                    name: "idwt",
                    spirv: shaders::IDWT,
                    bindings: &[sampled, storage_image],
                    push_size: 16,
                    // Upstream scales the range only where the output is
                    // written, the last level; earlier levels stay as they are.
                    specialization: &[
                        (0, dc_shift.into()),
                        (1, if dc_shift { range_scale } else { 1.0 }.to_bits()),
                    ],
                    // It indexes by local invocation, not by subgroup.
                    subgroup: None,
                },
            )
        };
        let dequant_subgroup = support
            .subgroup_config(4, 7)
            .or_else(|| support.subgroup_config(2, 7));
        let (payload, payload_staging) = payload_buffers(&context, 64 * 1024)?;
        Ok(Self {
            dequant: Kernel::new(
                &context,
                &KernelInfo {
                    name: "wavelet_dequant",
                    spirv: shaders::WAVELET_DEQUANT,
                    bindings: &[storage_image, buffer, buffer],
                    push_size: 20,
                    specialization: &[],
                    subgroup: dequant_subgroup,
                },
            )?,
            idwt: [idwt(false)?, idwt(true)?],
            offsets: Buffer::new(
                &context,
                u64::from(layout.count_32x32) * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                Memory::Device,
            )?,
            offsets_staging: Buffer::new(
                &context,
                u64::from(layout.count_32x32) * 4,
                vk::BufferUsageFlags::TRANSFER_SRC,
                Memory::Upload,
            )?,
            payload,
            payload_staging,
            payload_size: 0,
            commands: Commands::new(&context)?,
            wavelets: WaveletImages::new(&context, &layout)?,
            samplers: Samplers::new(&context)?,
            assembler: Assembler::new(&layout),
            output: None,
            context,
            layout,
            format,
        })
    }

    /// The context the decoder runs on.
    pub fn context(&self) -> &VideoContext {
        &self.context
    }

    /// Take a packet: any part of a frame split at block boundaries, such as
    /// one of [`PyroWaveFrame::packets`](super::PyroWaveFrame::packets), or a
    /// whole frame. A malformed packet is an error; the blocks before the
    /// fault are kept.
    pub fn push_packet(&mut self, packet: &[u8]) -> Result<()> {
        self.assembler.push(&self.layout, packet)
    }

    /// Drop the packets collected so far, and forget the frame counter.
    ///
    /// Call it when the stream starts again, such as when the sender makes a
    /// new encoder: that encoder's counter starts again at 1, and without a
    /// clear its first frames can look like ones already decoded (and are
    /// then not ready) or like older ones (and are then dropped).
    pub fn clear(&mut self) {
        self.assembler.clear(&self.layout);
    }

    /// Whether the frame being collected can be decoded: it is complete, or
    /// with `allow_partial`, complete enough by [`PartialFrame::default`].
    /// A frame is ready once.
    pub fn is_ready(&self, allow_partial: bool) -> bool {
        self.is_ready_with(allow_partial, &PartialFrame::default())
    }

    /// As [`Self::is_ready`], with the conditions for a partial frame.
    pub fn is_ready_with(&self, allow_partial: bool, partial: &PartialFrame) -> bool {
        self.assembler.is_ready(
            &self.layout,
            allow_partial,
            partial.pristine_bands,
            partial.min_ratio,
            partial.active_blocks,
        )
    }

    /// Blocks received of the frame being collected, and blocks it has (all
    /// possible blocks until its start-of-frame header arrives).
    pub fn progress(&self) -> (u32, u32) {
        self.assembler.progress()
    }

    /// The frame counter of the frame being collected, modulo 8.
    pub fn sequence(&self) -> Option<u8> {
        self.assembler.sequence()
    }

    /// The colour description of the last start-of-frame header.
    pub fn color(&self) -> Option<PyroWaveColor> {
        self.assembler.color()
    }

    /// Decode what has arrived of the frame into the decoder's own planes,
    /// and return them. Missing blocks decode as no detail. Returns once the
    /// GPU is done.
    pub fn decode(&mut self) -> Result<&mut PyroWavePlanes> {
        if self.output.is_none() {
            self.output = Some(PyroWavePlanes::new(
                &self.context,
                self.layout.width,
                self.layout.height,
                self.layout.chroma,
                self.format,
            )?);
        }
        let output = PyroWaveOutput {
            views: self.output.as_ref().unwrap().views(),
            wait: None,
        };
        self.decode_into(&output)?;
        Ok(self.output.as_mut().unwrap())
    }

    /// Decode what has arrived of the frame into `output`. Returns once the
    /// GPU is done.
    pub fn decode_into(&mut self, output: &PyroWaveOutput) -> Result<()> {
        self.decode_with(output, |_| {})
    }

    /// As [`Self::decode_into`], recording `after` behind the decode in the
    /// same submission, once the output is written.
    pub(crate) fn decode_with(
        &mut self,
        output: &PyroWaveOutput,
        after: impl FnOnce(&Commands),
    ) -> Result<()> {
        self.commands.begin()?;
        self.upload()?;
        self.record(output);
        after(&self.commands);
        self.commands.submit(&wait_infos(output.wait))?;
        self.commands.wait()?;
        self.assembler.set_decoded();
        Ok(())
    }

    fn upload(&mut self) -> Result<()> {
        let offsets: Vec<u8> = self
            .assembler
            .offsets
            .iter()
            .flat_map(|offset| offset.to_le_bytes())
            .collect();
        self.offsets_staging.write(0, &offsets)?;

        let mut payload: Vec<u8> = self
            .assembler
            .payload
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        payload.resize(payload.len() + PAYLOAD_PADDING, 0);
        if payload.len() as u64 > self.payload.size {
            // The last submission is done: `begin` waited for it.
            (self.payload, self.payload_staging) =
                payload_buffers(&self.context, (payload.len() as u64 * 2).max(64 * 1024))?;
        }
        self.payload_size = payload.len() as u64;
        self.payload_staging.write(0, &payload)
    }

    fn record(&self, output: &PyroWaveOutput) {
        let cmd = &self.commands;
        let layout = &self.layout;
        // The last decode read these buffers before this one writes them.
        cmd.barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        unsafe {
            let device = self.context.device();
            device.cmd_copy_buffer(
                cmd.cmd,
                self.offsets_staging.buffer,
                self.offsets.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.offsets.size,
                }],
            );
            device.cmd_copy_buffer(
                cmd.cmd,
                self.payload_staging.buffer,
                self.payload.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.payload_size,
                }],
            );
        }
        cmd.barrier(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        cmd.image_barriers(&self.wavelets.discard_barriers());
        // Earlier work on this queue that reads the output, such as a copy.
        cmd.barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        for (component, level, band) in layout.coded_bands() {
            let (w, h) = layout.band_size(level);
            let blocks = layout.bands[component][level][band];
            self.dequant.dispatch(
                cmd,
                &[
                    Binding::Storage(self.wavelets.bands[component][level]),
                    Binding::Buffer(self.offsets.buffer),
                    Binding::Buffer(self.payload.buffer),
                ],
                &push_bytes(&[w, h, band as u32, blocks.offset_32x32, blocks.stride_32x32]),
                (w.div_ceil(32), h.div_ceil(32)),
            );
        }
        cmd.barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        let mirror = self.samplers.mirror;
        let general = vk::ImageLayout::GENERAL;
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            // The shader transposes: x runs down the band.
            let (w, h) = layout.band_size(level);
            let push = push_bytes(&[h, w, (1.0 / h as f32).to_bits(), (1.0 / w as f32).to_bits()]);
            for component in 0..3 {
                if !layout.has_component(level, component) {
                    continue;
                }
                // The last level of each component goes to the output.
                let to_output = level == 0 || !layout.has_component(level - 1, component);
                let target = if to_output {
                    output.views[component]
                } else {
                    self.wavelets.ll[component][level - 1]
                };
                self.idwt[usize::from(to_output)].dispatch(
                    cmd,
                    &[
                        Binding::Sampled(self.wavelets.bands[component][level], mirror, general),
                        Binding::Storage(target),
                    ],
                    &push,
                    (h.div_ceil(16), w.div_ceil(16)),
                );
            }
            // The next level samples this one's LL bands.
            cmd.barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        // Whatever reads the output next, on this queue.
        cmd.barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ,
        );
    }

    /// The wavelet images, for the device tests.
    #[cfg(test)]
    pub(crate) fn wavelets(&self) -> &WaveletImages {
        &self.wavelets
    }
}
