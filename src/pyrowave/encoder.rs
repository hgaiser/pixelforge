//! The PyroWave encoder.

use ash::vk;

use super::bitstream::{
    DECOMPOSITION_LEVELS, HEADER_SIZE, PyroWaveChroma, PyroWaveColor, SEQUENCE_MASK, SequenceHeader,
};
use super::device::PyroWaveSupport;
use super::gpu::{
    Binding, Buffer, Commands, Kernel, KernelInfo, Memory, Samplers, WaveletImages, push_bytes,
    wait_infos,
};
use super::input::{FrameInputs, converter_config, header_color};
use super::layout::Layout;
use super::packet::{self, assemble_frame};
use super::planes::{PyroWavePlaneFormat, PyroWavePlanes};
use super::rate::{
    BLOCK_SPACE_SUBDIVISION, NUM_RDO_BUCKETS, RDO_BUCKET_OFFSET, blocks_per_subdivision,
    quant_resolution, quant_resolution_code, rdo_distortion_scale,
};
use super::shaders;
use crate::Frame;
use crate::encoder::Source;
use crate::encoder::frame::FrameSource;
use crate::encoder::input::SourceOwnership;
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::vulkan::VideoContext;

/// Bytes per 8x8 block of the encoder's rate statistics (`BlockStats`).
const BLOCK_STATS_SIZE: u64 = 64;
/// The most bit planes a 4x2 subblock can have: 4 bits of shared planes and
/// 2 bits of its own.
const MAX_PLANES: u64 = 15 + 3;

/// What to encode, and at what size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyroWaveConfig {
    /// Width of the frames, 1 to 16384. Even for 4:2:0.
    pub width: u32,
    /// Height of the frames, 1 to 16384. Even for 4:2:0.
    pub height: u32,
    /// Chroma subsampling.
    pub chroma: PyroWaveChroma,
    /// The colour description written into every frame.
    pub color: PyroWaveColor,
    /// The most bytes a frame may take, headers included. The rate control
    /// meets it in one pass by dropping the least visible detail.
    pub max_frame_bytes: usize,
    /// What the frames given to [`PyroWaveEncoder::submit`] are: two-plane
    /// YUV images, or RGB images that the colour converter turns into YUV.
    /// [`PyroWaveEncoder::encode`] takes planes, whatever this says.
    pub source: Source,
    /// The sample size frames given to [`PyroWaveEncoder::submit`] are
    /// handled at: the converter writes this, and a YUV source image has
    /// planes of it (8-bit NV12, or 16-bit like P010).
    pub input_format: PyroWavePlaneFormat,
}

impl PyroWaveConfig {
    /// A configuration for `width` x `height` frames, SDR, at 2 bits per
    /// pixel: about 250 Mbit/s for 1080p at 60 frames per second.
    pub fn new(width: u32, height: u32, chroma: PyroWaveChroma) -> Self {
        Self {
            width,
            height,
            chroma,
            color: PyroWaveColor::SDR,
            max_frame_bytes: (width as usize * height as usize / 4).max(4096),
            source: Source::Yuv,
            input_format: PyroWavePlaneFormat::Unorm8,
        }
    }

    /// Set what the frames given to [`PyroWaveEncoder::submit`] are.
    ///
    /// An RGB source is converted to the colour description of
    /// [`Self::color`], which must be [`PyroWaveColor::SDR`] or
    /// [`PyroWaveColor::HDR10`] in primaries, transfer and matrix, as for
    /// the video encoders. HDR10 needs 16-bit planes.
    pub fn with_source(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    /// Set the sample size of the frames given to [`PyroWaveEncoder::submit`].
    pub fn with_input_format(mut self, format: PyroWavePlaneFormat) -> Self {
        self.input_format = format;
        self
    }

    /// Set the colour description.
    pub fn with_color(mut self, color: PyroWaveColor) -> Self {
        self.color = color;
        self
    }

    /// Set the largest frame, in bytes.
    pub fn with_max_frame_bytes(mut self, bytes: usize) -> Self {
        self.max_frame_bytes = bytes;
        self
    }

    /// Set the largest frame from a bit rate and a frame rate.
    pub fn with_bit_rate(self, bits_per_second: u64, frames_per_second: f64) -> Self {
        self.with_max_frame_bytes((bits_per_second as f64 / 8.0 / frames_per_second) as usize)
    }
}

/// The frame to encode: one view per plane, Y, Cb and Cr.
///
/// The views must be of single-channel `UNORM` (or `SFLOAT`) images with
/// sampled usage, usable on the context's compute queue, and sized for the
/// configuration: the luma plane `width` x `height`, the chroma planes half
/// that in each direction (rounded up) for 4:2:0. Upstream also reads a
/// two-plane NV12 or P010 image this way, its chroma plane passed twice
/// through views that swizzle R, and then G, to every component (the image
/// needs `MUTABLE_FORMAT` for plane views); pixelforge has not tested that.
#[derive(Debug, Clone, Copy)]
pub struct PyroWaveInput {
    /// The planes.
    pub views: [vk::ImageView; 3],
    /// Their layout: `GENERAL` or `SHADER_READ_ONLY_OPTIMAL`.
    pub layout: vk::ImageLayout,
    /// Work on another queue to wait for before reading them.
    pub wait: Option<TimelinePoint>,
}

impl PyroWaveInput {
    /// The frame in `planes`.
    pub fn planes(planes: &PyroWavePlanes) -> Self {
        Self {
            views: planes.views(),
            layout: vk::ImageLayout::GENERAL,
            wait: None,
        }
    }
}

/// An encoded frame: its start-of-frame header and its blocks, ready to be
/// split into packets.
#[derive(Debug, Clone)]
pub struct PyroWaveFrame {
    data: Vec<u8>,
    sequence: u8,
    active_blocks: [u32; DECOMPOSITION_LEVELS],
}

impl PyroWaveFrame {
    /// The frame's bytes. A decoder takes them in one piece or split at any
    /// block boundary, such as by [`Self::packets`].
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The frame's bytes, owned.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// The frame counter in the headers, modulo 8.
    pub fn sequence(&self) -> u8 {
        self.sequence
    }

    /// Split the frame into packets of at most `max_size` bytes, such as a
    /// network MTU less the protocol headers. Packets hold whole 32x32
    /// blocks, so a block larger than `max_size` (at very high bit rates)
    /// gets a packet of its own, larger than asked.
    pub fn packets(&self, max_size: usize) -> impl Iterator<Item = &[u8]> {
        self.packets_with_padding(max_size, 0)
    }

    /// As [`Self::packets`], keeping `padding` bytes free in the first
    /// packet for the application's own use.
    pub fn packets_with_padding(
        &self,
        max_size: usize,
        padding: usize,
    ) -> impl Iterator<Item = &[u8]> {
        packet::split_packets(&self.data, max_size, padding)
            .into_iter()
            .map(|range| &self.data[range])
    }

    /// How many of the first packets of [`Self::packets_with_padding`] carry
    /// the first `bands` resolutions (1 to 4; see
    /// [`PyroWaveDecoder::is_ready_with`](super::PyroWaveDecoder::is_ready_with)).
    /// A frame without them is not worth showing, so these are the ones to
    /// protect with forward error correction.
    pub fn critical_packet_count(&self, bands: usize, max_size: usize, padding: usize) -> usize {
        let active = self.active_blocks[bands.min(DECOMPOSITION_LEVELS - 1)];
        packet::count_critical_packets(&self.data, max_size, padding, active)
    }

    /// For each block of the first `bands` resolutions, a bit that is set if
    /// the frame has it, 32 to a word. Sent alongside the frame, it tells a
    /// decoder which missing blocks were lost rather than empty.
    pub fn active_block_mask(&self, bands: usize) -> Vec<u32> {
        let active = self.active_blocks[bands.min(DECOMPOSITION_LEVELS - 1)];
        let mut words = vec![0u32; active.div_ceil(32) as usize];
        for (index, _) in packet::blocks(&self.data) {
            if index < active {
                words[index as usize / 32] |= 1 << (index % 32);
            }
        }
        words
    }
}

/// The encoder's per-frame GPU buffers.
struct Buffers {
    /// Per 8x8 block: its code word and where its planes are in `payload`.
    block_meta: Buffer,
    /// Per 8x8 block: rate and distortion at each quantizer.
    block_stats: Buffer,
    /// Counters, then every 8x8 block's bit planes before rate control.
    payload: Buffer,
    /// Per 32x32 block: the quantizer the rate control chose.
    quant: Buffer,
    /// The rate control's buckets of trade-offs.
    buckets: Buffer,
    /// Per 32x32 block: where it is in `bitstream`.
    meta: Buffer,
    /// The blocks, in the order the shader finished them.
    bitstream: Buffer,
    /// `meta`, copied for the CPU.
    meta_readback: Buffer,
    /// The start of `bitstream`, copied for the CPU: as much as a frame
    /// within budget takes.
    bitstream_readback: Buffer,
}

impl Buffers {
    fn new(context: &VideoContext, layout: &Layout, max_frame_bytes: usize) -> Result<Self> {
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        // The shader writes the bitstream with 8-bit stores, which are slow
        // straight into host memory over PCIe (upstream found the same on
        // NVIDIA), so it writes to the GPU's memory and that is copied.
        // Zeroed before each frame, so also a transfer destination.
        let output = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let blocks_8x8 = u64::from(layout.count_8x8);
        let blocks_32x32 = u64::from(layout.count_32x32);
        let per_subdivision = u64::from(blocks_per_subdivision(layout.count_32x32));
        let device = |size| Buffer::new(context, size, storage, Memory::Device);
        Ok(Self {
            block_meta: device(blocks_8x8 * 8)?,
            block_stats: device(blocks_8x8 * BLOCK_STATS_SIZE)?,
            // A sign byte and the planes of each 4x2 subblock.
            payload: device(8 + blocks_8x8 * 8 * (1 + MAX_PLANES))?,
            quant: device(blocks_32x32 * 4)?,
            buckets: device(
                RDO_BUCKET_OFFSET
                    + u64::from(NUM_RDO_BUCKETS * BLOCK_SPACE_SUBDIVISION) * 4
                    + u64::from(NUM_RDO_BUCKETS * BLOCK_SPACE_SUBDIVISION) * per_subdivision * 8,
            )?,
            meta: Buffer::new(context, blocks_32x32 * 8, output, Memory::Device)?,
            // Worst case: every 8x8 block with its code words, every plane and
            // every sign; every 32x32 block a header and padding. The rate
            // control keeps the blocks within budget, but if it ever did not,
            // the shader would still write in bounds.
            bitstream: Buffer::new(
                context,
                blocks_32x32 * (HEADER_SIZE as u64 + 4) + blocks_8x8 * (3 + 8 * MAX_PLANES + 8),
                output,
                Memory::Device,
            )?,
            meta_readback: Buffer::new(
                context,
                blocks_32x32 * 8,
                vk::BufferUsageFlags::TRANSFER_DST,
                Memory::Readback,
            )?,
            bitstream_readback: readback_for(context, max_frame_bytes)?,
        })
    }

    /// The bytes of `bitstream` to copy back for frames of at most
    /// `max_frame_bytes`.
    fn copy_size(&self) -> u64 {
        self.bitstream_readback.size.min(self.bitstream.size)
    }
}

/// A buffer to copy a frame of at most `max_frame_bytes` into.
fn readback_for(context: &VideoContext, max_frame_bytes: usize) -> Result<Buffer> {
    Buffer::new(
        context,
        (max_frame_bytes as u64).next_multiple_of(4),
        vk::BufferUsageFlags::TRANSFER_DST,
        Memory::Readback,
    )
}

/// Encodes YCbCr frames to PyroWave, on the context's compute queue.
///
/// Every frame is encoded on its own (PyroWave has no inter prediction), so
/// a frame lost in transit costs that frame only. [`Self::encode`] waits for
/// the GPU: the encode takes well under a millisecond at 1080p, and pipelining
/// frames would only add latency.
///
/// The frames carry a 3-bit counter that starts at 1 with each encoder. A
/// receiver that sees a new encoder's stream must
/// [`clear`](super::PyroWaveDecoder::clear) its decoder first.
pub struct PyroWaveEncoder {
    context: VideoContext,
    config: PyroWaveConfig,
    layout: Layout,
    commands: Commands,
    buffers: Buffers,
    wavelets: WaveletImages,
    samplers: Samplers,
    /// Forward transform without and with the DC shift of the input.
    dwt: [Kernel; 2],
    quant: Kernel,
    analyze: Kernel,
    finalize: Kernel,
    resolve: Kernel,
    packing: Kernel,
    sequence: u8,
    /// The colour description in the header of each frame the colour
    /// converter made: the configured one, with the chroma siting the
    /// converter writes. Other frames carry the configured one as it is.
    converted_color: PyroWaveColor,
    /// Where frames from [`Self::submit`] land, made with the first.
    inputs: Option<FrameInputs>,
    /// Unique among encoders, for the DMA-BUFs this one made.
    #[cfg_attr(not(feature = "dmabuf"), allow(dead_code))]
    id: u64,
    /// The semaphores behind sync_file fences, made with the first.
    #[cfg(feature = "dmabuf")]
    sync_files: Option<crate::encoder::external::SyncFiles>,
    /// The last frame's release as a sync_file, if it asked for one.
    #[cfg(feature = "dmabuf")]
    release_sync_file: Option<std::os::fd::OwnedFd>,
}

/// The image a frame reads, and how to note the read.
enum Read<'a> {
    Image(&'a crate::SourceImage),
    #[cfg(feature = "dmabuf")]
    External(&'a crate::DmaBufImage),
}

impl Read<'_> {
    /// The image, its acquire and release, and what the read must wait for.
    fn parts(&self) -> (vk::Image, SourceOwnership, Vec<TimelinePoint>) {
        match self {
            Self::Image(source) => (source.image(), source.ownership(), source.pending_release()),
            // The previous frame's release comes before this frame's acquire.
            #[cfg(feature = "dmabuf")]
            Self::External(external) => (
                external.image(),
                external.ownership(),
                external.uses().points(),
            ),
        }
    }

    fn mark_used(&self, released: TimelinePoint) {
        match self {
            Self::Image(source) => source.mark_used(released),
            #[cfg(feature = "dmabuf")]
            Self::External(external) => external.uses().record(released),
        }
    }
}

pub(crate) fn require_support(context: &VideoContext) -> Result<PyroWaveSupport> {
    context.pyrowave_support().ok_or_else(|| {
        PixelForgeError::NoSuitableDevice(
            "the context was built without PyroWave support; ask for it with \
             VideoContextBuilder::require_pyrowave"
                .to_string(),
        )
    })
}

impl PyroWaveEncoder {
    /// An encoder for `config`.
    pub fn new(context: VideoContext, config: PyroWaveConfig) -> Result<Self> {
        let support = require_support(&context)?;
        let layout = Layout::new(config.width, config.height, config.chroma)?;
        if config.max_frame_bytes < HEADER_SIZE {
            return Err(PixelForgeError::InvalidInput(format!(
                "a PyroWave frame needs at least {HEADER_SIZE} bytes, not {}",
                config.max_frame_bytes
            )));
        }
        // An RGB source that cannot be converted fails here, not at the
        // first frame.
        converter_config(&config)?;

        let sampled = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let storage_image = vk::DescriptorType::STORAGE_IMAGE;
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        let config_for = |min, max| support.subgroup_config(min, max);
        let dwt = |dc_shift: bool| {
            Kernel::new(
                &context,
                &KernelInfo {
                    name: "dwt",
                    spirv: shaders::DWT,
                    bindings: &[sampled, storage_image],
                    push_size: 24,
                    // DCShift, and a RangeScale of 1.
                    specialization: &[(0, dc_shift.into()), (1, 1.0f32.to_bits())],
                    subgroup: config_for(2, 7),
                },
            )
        };
        let (resolve_size, resolve_subgroup) = support
            .resolve_subgroup()
            .expect("checked when the context was built");

        Ok(Self {
            dwt: [dwt(false)?, dwt(true)?],
            quant: Kernel::new(
                &context,
                &KernelInfo {
                    name: "wavelet_quant",
                    spirv: shaders::WAVELET_QUANT,
                    bindings: &[sampled, buffer, buffer, buffer],
                    push_size: 44,
                    specialization: &[],
                    subgroup: config_for(3, 7),
                },
            )?,
            analyze: Kernel::new(
                &context,
                &KernelInfo {
                    name: "analyze_rate_control",
                    spirv: shaders::ANALYZE_RATE_CONTROL,
                    bindings: &[buffer, buffer],
                    push_size: 44,
                    specialization: &[],
                    subgroup: config_for(4, 6),
                },
            )?,
            finalize: Kernel::new(
                &context,
                &KernelInfo {
                    name: "analyze_rate_control_finalize",
                    spirv: shaders::ANALYZE_RATE_CONTROL_FINALIZE,
                    bindings: &[buffer],
                    push_size: 0,
                    specialization: &[],
                    subgroup: None,
                },
            )?,
            resolve: Kernel::new(
                &context,
                &KernelInfo {
                    name: "resolve_rate_control",
                    spirv: shaders::RESOLVE_RATE_CONTROL,
                    bindings: &[buffer, buffer],
                    push_size: 8,
                    // The workgroup is one subgroup.
                    specialization: &[(0, resolve_size)],
                    subgroup: Some(resolve_subgroup),
                },
            )?,
            packing: Kernel::new(
                &context,
                &KernelInfo {
                    name: "block_packing",
                    spirv: shaders::BLOCK_PACKING,
                    bindings: &[buffer, buffer, buffer, buffer, buffer, buffer],
                    push_size: 48,
                    specialization: &[],
                    subgroup: config_for(4, 6),
                },
            )?,
            commands: Commands::new(&context)?,
            buffers: Buffers::new(&context, &layout, config.max_frame_bytes)?,
            wavelets: WaveletImages::new(&context, &layout)?,
            samplers: Samplers::new(&context)?,
            context,
            config,
            layout,
            sequence: 0,
            converted_color: header_color(&config),
            inputs: None,
            id: crate::encoder::api::next_encoder_id(),
            #[cfg(feature = "dmabuf")]
            sync_files: None,
            #[cfg(feature = "dmabuf")]
            release_sync_file: None,
        })
    }

    /// The configuration.
    pub fn config(&self) -> &PyroWaveConfig {
        &self.config
    }

    /// Change the largest frame from the next frame on.
    pub fn set_max_frame_bytes(&mut self, bytes: usize) -> Result<()> {
        if bytes < HEADER_SIZE {
            return Err(PixelForgeError::InvalidInput(format!(
                "a PyroWave frame needs at least {HEADER_SIZE} bytes, not {bytes}"
            )));
        }
        if bytes as u64 > self.buffers.bitstream_readback.size {
            // No frame is in flight: `encode` waits for each.
            self.buffers.bitstream_readback = readback_for(&self.context, bytes)?;
        }
        self.config.max_frame_bytes = bytes;
        Ok(())
    }

    /// Encode a frame. Returns once the GPU is done, when the input may be
    /// written again.
    pub fn encode(&mut self, input: &PyroWaveInput) -> Result<PyroWaveFrame> {
        if !matches!(
            input.layout,
            vk::ImageLayout::GENERAL | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        ) {
            return Err(PixelForgeError::InvalidInput(format!(
                "PyroWave input in {:?}; it must be GENERAL or SHADER_READ_ONLY_OPTIMAL",
                input.layout
            )));
        }
        let waits = wait_infos(input.wait);
        let color = self.config.color;
        Ok(self
            .run(input.views, input.layout, color, &waits, &[], None)?
            .0)
    }

    /// Encode a frame from pixelforge's shared input path, as
    /// [`PyroWaveConfig::source`] describes it: a [`Frame::image`] of a
    /// [`SourceImage`](crate::SourceImage), or with the `dmabuf` feature a
    /// [`Frame::external`] of a DMA-BUF from [`Self::import`] or
    /// [`Self::allocate_input`]. Returns once the GPU is done; the source's
    /// `released` points are then reached too.
    ///
    /// A YUV source image is a two-plane image of the configured size, with
    /// `TRANSFER_SRC` usage: NV12 (`G8_B8R8_2PLANE_420_UNORM`) or the 4:4:4
    /// form for 8-bit input, and P010 or `G16_B16R16_2PLANE_420_UNORM` (or
    /// their 4:4:4 forms) for 16-bit. It is copied into the encoder's own
    /// planes. An RGB source image needs `SAMPLED` usage; the colour
    /// converter reads it.
    ///
    /// [`Frame::input`] has no meaning here, and is an error.
    pub fn submit(&mut self, frame: Frame) -> Result<PyroWaveFrame> {
        let source = match frame.source {
            FrameSource::Image(image) => Read::Image(image),
            FrameSource::Input(_) => {
                return Err(PixelForgeError::InvalidInput(
                    "a PyroWave encoder has no input slots; submit a Frame::image".to_string(),
                ));
            }
            #[cfg(feature = "dmabuf")]
            FrameSource::External(external) => {
                if external.owner() != (self.id, 0) {
                    return Err(PixelForgeError::InvalidInput(
                        "this DmaBufImage was made by another encoder; import or allocate it \
                         with this one"
                            .to_string(),
                    ));
                }
                Read::External(external)
            }
        };
        let (image, ownership, pending) = source.parts();
        #[allow(unused_mut)]
        let mut waits = wait_infos(frame.waits.iter().copied().chain(pending));
        #[allow(unused_mut)]
        let mut signals = Vec::new();
        #[cfg(feature = "dmabuf")]
        {
            self.release_sync_file = None;
            if let Some(fence) = frame.wait_sync_file {
                waits.push(self.sync_files()?.import_wait(0, fence)?);
            }
            if frame.signal_sync_file {
                signals.push(self.sync_files()?.release_signal(0));
            }
        }

        if self.inputs.is_none() {
            self.inputs = Some(FrameInputs::new(&self.context, &self.config)?);
        }
        let inputs = self.inputs.as_mut().unwrap();
        let views = inputs.views();
        let general = vk::ImageLayout::GENERAL;
        let (encoded, released) = if inputs.converts() {
            let converted = inputs.convert(image, ownership, &waits, &signals)?;
            let color = self.converted_color;
            let waits = wait_infos([converted]);
            let (encoded, _) = self.run(views, general, color, &waits, &[], None)?;
            (encoded, converted)
        } else {
            let color = self.config.color;
            let copy = Some((image, ownership));
            self.run(views, general, color, &waits, &signals, copy)?
        };
        source.mark_used(released);
        #[cfg(feature = "dmabuf")]
        if frame.signal_sync_file {
            self.release_sync_file = self.sync_files()?.export_release(0)?;
        }
        Ok(encoded)
    }

    /// Encode from `views` in `layout`, with `color` in the header, after
    /// `waits`, first copying a two-plane `copy` source into the encoder's
    /// own planes. Returns the frame and the point the encode signalled.
    fn run(
        &mut self,
        views: [vk::ImageView; 3],
        layout: vk::ImageLayout,
        color: PyroWaveColor,
        waits: &[vk::SemaphoreSubmitInfo<'static>],
        signals: &[vk::SemaphoreSubmitInfo<'static>],
        copy: Option<(vk::Image, SourceOwnership)>,
    ) -> Result<(PyroWaveFrame, TimelinePoint)> {
        self.sequence = (self.sequence + 1) & SEQUENCE_MASK;
        self.commands.begin()?;
        if let (Some((image, ownership)), Some(inputs)) = (copy, &self.inputs) {
            inputs.record_copy(&self.context, &self.commands, image, ownership);
        }
        self.record(views, layout);
        let released = self.commands.submit_with(waits, signals)?;
        self.commands.wait()?;

        let header = SequenceHeader {
            width: self.config.width,
            height: self.config.height,
            sequence: self.sequence,
            total_blocks: 0,
            code: 0,
            chroma: self.config.chroma,
            color,
        };
        let data = assemble_frame(
            self.buffers.meta_readback.read()?,
            self.buffers.bitstream_readback.read()?,
            header,
            self.layout.count_32x32,
        )?;
        let frame = PyroWaveFrame {
            data,
            sequence: self.sequence,
            active_blocks: std::array::from_fn(|bands| self.layout.num_active_blocks(bands)),
        };
        Ok((frame, released))
    }

    /// Encode the frame in `planes`.
    pub fn encode_planes(&mut self, planes: &PyroWavePlanes) -> Result<PyroWaveFrame> {
        let (width, height) = planes.dimensions();
        if (width, height, planes.chroma())
            != (self.config.width, self.config.height, self.config.chroma)
        {
            return Err(PixelForgeError::InvalidInput(format!(
                "planes of {width}x{height} {:?} for an encoder of {}x{} {:?}",
                planes.chroma(),
                self.config.width,
                self.config.height,
                self.config.chroma
            )));
        }
        self.encode(&PyroWaveInput::planes(planes))
    }

    fn record(&self, views: [vk::ImageView; 3], layout: vk::ImageLayout) {
        let cmd = &self.commands;
        let buffers = &self.buffers;

        cmd.image_barriers(&self.wavelets.discard_barriers());
        // Earlier work on this queue that wrote the input (an upload, say).
        cmd.barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        cmd.zero(buffers.payload.buffer, 8);
        cmd.zero(buffers.buckets.buffer, vk::WHOLE_SIZE);
        cmd.zero(buffers.quant.buffer, vk::WHOLE_SIZE);
        // The shader does not write the padding at the end of each block;
        // zero, it is the same every frame and carries no stale data.
        cmd.zero(buffers.bitstream.buffer, vk::WHOLE_SIZE);
        self.record_dwt(views, layout);
        cmd.barrier(
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        self.record_quant();
        cmd.compute_barrier();
        self.record_rate_control();
        self.record_packing();
        cmd.barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let device = self.context.device();
        unsafe {
            device.cmd_copy_buffer(
                cmd.cmd,
                buffers.meta.buffer,
                buffers.meta_readback.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: buffers.meta.size,
                }],
            );
            device.cmd_copy_buffer(
                cmd.cmd,
                buffers.bitstream.buffer,
                buffers.bitstream_readback.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: buffers.copy_size(),
                }],
            );
        }
        cmd.barrier(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
    }

    fn record_dwt(&self, views: [vk::ImageView; 3], input_layout: vk::ImageLayout) {
        let cmd = &self.commands;
        let layout = &self.layout;
        let mirror = self.samplers.mirror;
        let general = vk::ImageLayout::GENERAL;
        let push = |resolution: (u32, u32), aligned: (u32, u32)| {
            push_bytes(&[
                resolution.0,
                resolution.1,
                (1.0 / resolution.0 as f32).to_bits(),
                (1.0 / resolution.1 as f32).to_bits(),
                aligned.0,
                aligned.1,
            ])
        };
        let groups = |aligned: (u32, u32)| (aligned.0.div_ceil(32), aligned.1.div_ceil(32));
        let chroma_size = self
            .config
            .chroma
            .chroma_size(self.config.width, self.config.height);

        for level in 0..DECOMPOSITION_LEVELS {
            for component in 0..3 {
                if !layout.has_component(level, component) {
                    continue;
                }
                let output = Binding::Storage(self.wavelets.bands[component][level]);
                // A plane of the input, or the LL band of the level before.
                let from_input = level == 0 || (level == 1 && !layout.has_component(0, component));
                let (source, resolution, aligned) = if from_input {
                    let size = if component == 0 {
                        (self.config.width, self.config.height)
                    } else {
                        chroma_size
                    };
                    let aligned = (
                        layout.aligned_width >> level,
                        layout.aligned_height >> level,
                    );
                    (
                        Binding::Sampled(views[component], mirror, input_layout),
                        size,
                        aligned,
                    )
                } else {
                    let size = layout.band_size(level - 1);
                    (
                        Binding::Sampled(self.wavelets.ll[component][level - 1], mirror, general),
                        size,
                        size,
                    )
                };
                self.dwt[usize::from(from_input)].dispatch(
                    cmd,
                    &[source, output],
                    &push(resolution, aligned),
                    groups(aligned),
                );
            }
            cmd.barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
    }

    fn record_quant(&self) {
        let buffers = &self.buffers;
        for (component, level, band) in self.layout.coded_bands() {
            let (w, h) = self.layout.band_size(level);
            let blocks = self.layout.bands[component][level][band];
            let push = push_bytes(&[
                w,
                h,
                w.div_ceil(8),
                h.div_ceil(8),
                (1.0 / w as f32).to_bits(),
                (1.0 / h as f32).to_bits(),
                (band as f32).to_bits(),
                quant_resolution(level, component, band).to_bits(),
                blocks.offset_8x8,
                blocks.stride_8x8,
                (rdo_distortion_scale(level, component, band, self.config.chroma) / 256.0)
                    .to_bits(),
            ]);
            self.quant.dispatch(
                &self.commands,
                &[
                    Binding::Sampled(
                        self.wavelets.bands[component][level],
                        self.samplers.border,
                        vk::ImageLayout::GENERAL,
                    ),
                    Binding::Buffer(buffers.block_meta.buffer),
                    Binding::Buffer(buffers.block_stats.buffer),
                    Binding::Buffer(buffers.payload.buffer),
                ],
                &push,
                (w.div_ceil(32), h.div_ceil(32)),
            );
        }
    }

    fn record_rate_control(&self) {
        let cmd = &self.commands;
        let buffers = &self.buffers;
        let count = self.layout.count_32x32;
        let per_subdivision = blocks_per_subdivision(count);
        for (component, level, band) in self.layout.coded_bands() {
            let (w, h) = self.layout.band_size(level);
            let blocks = self.layout.bands[component][level][band];
            let push = push_bytes(&[
                w,
                h,
                w.div_ceil(8),
                h.div_ceil(8),
                blocks.offset_8x8,
                blocks.stride_8x8,
                blocks.offset_32x32,
                blocks.stride_32x32,
                count,
                per_subdivision * BLOCK_SPACE_SUBDIVISION,
                per_subdivision.trailing_zeros(),
            ]);
            self.analyze.dispatch(
                cmd,
                &[
                    Binding::Buffer(buffers.buckets.buffer),
                    Binding::Buffer(buffers.block_stats.buffer),
                ],
                &push,
                (w.div_ceil(32), h.div_ceil(32)),
            );
        }
        cmd.compute_barrier();
        self.finalize
            .dispatch(cmd, &[Binding::Buffer(buffers.buckets.buffer)], &[], (1, 1));
        cmd.compute_barrier();

        // The start-of-frame header is the encoder's; the rest is for blocks.
        let target_words = (self.config.max_frame_bytes - HEADER_SIZE) / 4;
        self.resolve.dispatch(
            cmd,
            &[
                Binding::Buffer(buffers.buckets.buffer),
                Binding::Buffer(buffers.quant.buffer),
            ],
            &push_bytes(&[target_words.min(u32::MAX as usize) as u32, per_subdivision]),
            (NUM_RDO_BUCKETS * BLOCK_SPACE_SUBDIVISION, 1),
        );
        cmd.compute_barrier();
    }

    fn record_packing(&self) {
        let buffers = &self.buffers;
        for (component, level, band) in self.layout.coded_bands() {
            let (w, h) = self.layout.band_size(level);
            let blocks = self.layout.bands[component][level][band];
            let push = push_bytes(&[
                w,
                h,
                w.div_ceil(32),
                h.div_ceil(32),
                w.div_ceil(8),
                h.div_ceil(8),
                u32::from(quant_resolution_code(level, component, band)),
                u32::from(self.sequence),
                blocks.offset_32x32,
                blocks.stride_32x32,
                blocks.offset_8x8,
                blocks.stride_8x8,
            ]);
            self.packing.dispatch(
                &self.commands,
                &[
                    Binding::Buffer(buffers.bitstream.buffer),
                    Binding::Buffer(buffers.meta.buffer),
                    Binding::Buffer(buffers.block_meta.buffer),
                    Binding::Buffer(buffers.payload.buffer),
                    Binding::Buffer(buffers.block_stats.buffer),
                    Binding::Buffer(buffers.quant.buffer),
                ],
                &push,
                (w.div_ceil(32).div_ceil(2), h.div_ceil(32).div_ceil(2)),
            );
        }
    }

    /// The context the encoder runs on.
    pub fn context(&self) -> &VideoContext {
        &self.context
    }

    /// The release of the last frame submitted with
    /// [`Frame::signal_sync_file`], as a sync_file. `None` if it did not ask
    /// for one, or if the release had already happened when it was exported:
    /// [`Self::submit`] waits for the GPU, so that is the usual case, and the
    /// source can be written again at once.
    #[cfg(feature = "dmabuf")]
    pub fn take_release_sync_file(&mut self) -> Option<std::os::fd::OwnedFd> {
        self.release_sync_file.take()
    }

    #[cfg(feature = "dmabuf")]
    fn sync_files(&mut self) -> Result<&mut crate::encoder::external::SyncFiles> {
        if self.sync_files.is_none() {
            self.sync_files = Some(crate::encoder::external::SyncFiles::new(&self.context, 1)?);
        }
        Ok(self.sync_files.as_mut().unwrap())
    }

    #[cfg(feature = "dmabuf")]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The wavelet images and layout, for the device tests.
    #[cfg(test)]
    pub(crate) fn internals(&self) -> (&WaveletImages, &Layout) {
        (&self.wavelets, &self.layout)
    }
}
