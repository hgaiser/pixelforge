//! PyroWave behind pixelforge's [`Decoder`](crate::decoder::Decoder): packets
//! in through a [`DecodeSink`](crate::decoder::DecodeSink),
//! [`DecodedFrame`](crate::decoder::DecodedFrame)s out of a
//! [`DecodeSource`](crate::decoder::DecodeSource), as for the video codecs.
//!
//! [`PyroWaveDecoder`] does the decoding. Its planes are then packed into a
//! two-plane image, NV12 or P010 (or their 4:4:4 forms), the layout every
//! consumer of decoded frames reads, by a small pass of pixelforge's own in
//! the same submission.

use std::sync::Arc;

use ash::vk;
use futures_channel::mpsc::{UnboundedSender, unbounded};

use super::bitstream::{PyroWaveChroma, SEQUENCE_MASK, SequenceHeader};
use super::decoder::{PartialFrame, PyroWaveDecoder, PyroWaveOutput};
use super::gpu::{Binding, Buffer, Commands, Kernel, KernelInfo, Memory, Samplers, push_bytes};
use super::packet::scan;
use super::planes::{PyroWavePlaneFormat, PyroWavePlanes};
use crate::decoder::common::DpbImage;
use crate::decoder::frames::{FramePin, create_pool_image};
use crate::decoder::{DecodeStatus, DecodedFrame, DecoderApi, FrameReceiver};
use crate::encoder::{BitDepth, ChromaFormat};
use crate::error::{PixelForgeError, Result};
use crate::vulkan::VideoContext;

const PACK_SPIRV: &[u8] = include_bytes!("../../shader/pyrowave_pack.spv");

/// The barrier that discards a free frame image's contents for `stage` to
/// write it, in `GENERAL`. Whatever read it is done: its frame was dropped.
fn discard_barrier(
    image: vk::Image,
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(stage)
        .dst_access_mask(access)
        .old_layout(vk::ImageLayout::UNDEFINED)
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
}

/// How complete a frame must be to be shown with blocks missing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyroWavePartial {
    /// How many of the lowest resolutions must be complete, see
    /// [`PartialFrame::pristine_bands`].
    pub pristine_bands: usize,
    /// The share of all blocks that must have arrived, 0.0 to 1.0.
    pub min_ratio: f32,
}

impl Default for PyroWavePartial {
    fn default() -> Self {
        Self {
            pristine_bands: 2,
            min_ratio: 0.9,
        }
    }
}

/// How to decode PyroWave with a [`Decoder`](crate::decoder::Decoder), see
/// [`Decoder::new_pyrowave`](crate::decoder::Decoder::new_pyrowave).
///
/// Nothing about the stream is configured: the decoder learns the size and
/// chroma from the stream's start-of-frame headers, and follows them when
/// they change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyroWaveDecodeConfig {
    /// The sample size of the frames: [`PyroWavePlaneFormat::Unorm8`] gives
    /// NV12 (`G8_B8R8_2PLANE_420_UNORM`, or the 4:4:4 form),
    /// [`PyroWavePlaneFormat::Unorm16`] P010
    /// (`G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`, or the 4:4:4 form):
    /// 10 bits, rounded once, as upstream's 10-bit output. The full 16-bit
    /// planes are [`PyroWaveDecoder`]'s.
    pub format: PyroWavePlaneFormat,
    /// Queue family that will read decoded frames, if it is not the
    /// context's compute or transfer family. See
    /// [`DecodeConfig::with_consumer_queue_family`](crate::decoder::DecodeConfig::with_consumer_queue_family).
    pub consumer_queue_family: Option<u32>,
    /// Show a frame with blocks missing when the next one starts to arrive,
    /// or at [`flush`](crate::decoder::DecodeSink::flush), if it is complete
    /// enough by this. `None` shows complete frames only.
    pub partial: Option<PyroWavePartial>,
}

impl Default for PyroWaveDecodeConfig {
    fn default() -> Self {
        Self {
            format: PyroWavePlaneFormat::Unorm8,
            consumer_queue_family: None,
            partial: Some(PyroWavePartial::default()),
        }
    }
}

impl PyroWaveDecodeConfig {
    /// Set the sample size of the frames.
    pub fn with_format(mut self, format: PyroWavePlaneFormat) -> Self {
        self.format = format;
        self
    }

    /// Name the queue family that will read decoded frames.
    pub fn with_consumer_queue_family(mut self, family: u32) -> Self {
        self.consumer_queue_family = Some(family);
        self
    }

    /// Set when a frame with blocks missing is shown; `None` for never.
    pub fn with_partial(mut self, partial: Option<PyroWavePartial>) -> Self {
        self.partial = partial;
        self
    }
}

/// The two-plane format of decoded frames.
fn picture_format(chroma: PyroWaveChroma, format: PyroWavePlaneFormat) -> vk::Format {
    match (chroma, format) {
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm8) => {
            vk::Format::G8_B8R8_2PLANE_420_UNORM
        }
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm8) => {
            vk::Format::G8_B8R8_2PLANE_444_UNORM
        }
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm16) => {
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        }
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm16) => {
            vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16
        }
    }
}

/// The decoder for one size and chroma, and the images its frames go to.
struct Session {
    engine: PyroWaveDecoder,
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    format: vk::Format,
    /// The engine's own planes, packed from.
    planes: PyroWavePlanes,
    /// The packed frame, copied into a pool image.
    packed: Buffer,
    /// Where the chroma plane starts in `packed`, in bytes.
    chroma_offset: u64,
    /// Images handed out as frames, reused once their frame is dropped.
    pool: Vec<Arc<DpbImage>>,
}

/// The [`DecoderApi`] for PyroWave.
pub(crate) struct Backend {
    context: VideoContext,
    config: PyroWaveDecodeConfig,
    pack: Kernel,
    samplers: Samplers,
    session: Option<Session>,
    generation: u64,
    /// The frame being collected: its sequence counter and the pts of its
    /// first packet.
    pending: Option<(u8, u64)>,
    /// The encoder's active-block mask for the frame being collected.
    active_blocks: Option<Vec<u32>>,
    frames: Option<UnboundedSender<Result<DecodedFrame>>>,
    receiver: Option<FrameReceiver>,
    finished: bool,
}

impl Backend {
    pub fn new(context: VideoContext, config: PyroWaveDecodeConfig) -> Result<Self> {
        super::encoder::require_support(&context)?;
        let sampled = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let pack = Kernel::new(
            &context,
            &KernelInfo {
                name: "pyrowave_pack",
                spirv: PACK_SPIRV,
                bindings: &[
                    sampled,
                    sampled,
                    sampled,
                    vk::DescriptorType::STORAGE_BUFFER,
                ],
                push_size: 24,
                specialization: &[],
                subgroup: None,
            },
        )?;
        let (frames, receiver) = unbounded();
        Ok(Self {
            samplers: Samplers::new(&context)?,
            context,
            config,
            pack,
            session: None,
            generation: 0,
            pending: None,
            active_blocks: None,
            frames: Some(frames),
            receiver: Some(receiver),
            finished: false,
        })
    }

    /// Start over for `header`'s size and chroma.
    fn rebuild(&mut self, header: &SequenceHeader) -> Result<()> {
        let format = picture_format(header.chroma, self.config.format);
        let features = unsafe {
            self.context
                .instance()
                .get_physical_device_format_properties(self.context.physical_device(), format)
        }
        .optimal_tiling_features;
        let needed = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST;
        if !features.contains(needed) {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "decoded PyroWave frames would be {format:?}, which this device cannot sample, \
                 copy from and copy to"
            )));
        }
        let range_scale = match self.config.format {
            PyroWavePlaneFormat::Unorm8 => 1.0,
            PyroWavePlaneFormat::Unorm16 => 1023.0 / 65535.0,
        };
        let (width, height, chroma) = (header.width, header.height, header.chroma);
        let engine = PyroWaveDecoder::with_range_scale(
            self.context.clone(),
            width,
            height,
            chroma,
            self.config.format,
            range_scale,
        )?;
        let planes = PyroWavePlanes::new(&self.context, width, height, chroma, self.config.format)?;
        let sample = self.config.format.sample_size() as u64;
        let (cw, ch) = chroma.chroma_size(width, height);
        // The chroma plane starts where a copy may: a multiple of 4 bytes.
        let chroma_offset = (u64::from(width * height) * sample).next_multiple_of(4);
        let packed = Buffer::new(
            &self.context,
            chroma_offset + u64::from(cw * ch) * 2 * sample,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            Memory::Device,
        )?;
        if self.session.is_some() {
            self.generation += 1;
        }
        tracing::debug!(
            "PyroWave decode session: {width}x{height} {chroma:?} as {format:?}, generation {}",
            self.generation
        );
        self.session = Some(Session {
            engine,
            width,
            height,
            chroma,
            format,
            planes,
            packed,
            chroma_offset,
            pool: Vec::new(),
        });
        self.pending = None;
        self.active_blocks = None;
        Ok(())
    }

    /// Show the frame being collected if it is complete enough to, and then
    /// forget it.
    fn finish_pending(&mut self) -> Result<()> {
        let Some(session) = &mut self.session else {
            return Ok(());
        };
        if let Some((_, pts)) = self.pending {
            let shown = self.config.partial.is_some_and(|partial| {
                session.engine.is_ready_with(
                    true,
                    &PartialFrame {
                        pristine_bands: partial.pristine_bands,
                        min_ratio: partial.min_ratio,
                        active_blocks: self.active_blocks.as_deref(),
                    },
                )
            });
            if shown {
                self.emit(pts)?;
            } else {
                let (received, total) = session.engine.progress();
                tracing::debug!("PyroWave frame dropped: {received} of {total} blocks arrived");
            }
        }
        if let Some(session) = &mut self.session {
            session.engine.clear();
        }
        self.pending = None;
        self.active_blocks = None;
        Ok(())
    }

    /// Decode the frame being collected and send it to the source.
    fn emit(&mut self, pts: u64) -> Result<()> {
        let session = self.session.as_mut().expect("a frame needs a session");
        let image = match session
            .pool
            .iter_mut()
            .position(|image| Arc::get_mut(image).is_some())
        {
            Some(free) => session.pool[free].clone(),
            None => {
                let mut families = vec![
                    self.context.compute_queue_family(),
                    self.context.transfer_queue_family(),
                ];
                families.extend(self.config.consumer_queue_family);
                let (image, memory) = create_pool_image(
                    &self.context,
                    session.width,
                    session.height,
                    session.format,
                    &families,
                )?;
                let image = Arc::new(DpbImage::without_views(self.context.clone(), image, memory));
                session.pool.push(image.clone());
                image
            }
        };

        let target = image.image;
        let views = session.planes.views();
        let (cw, ch) = session.chroma.chroma_size(session.width, session.height);
        let sample = self.config.format.sample_size() as u64;
        let packed = session.packed.buffer;
        let push = push_bytes(&[
            session.width,
            session.height,
            cw,
            ch,
            (session.chroma_offset / sample) as u32,
            u32::from(self.config.format == PyroWavePlaneFormat::Unorm16),
        ]);
        let (width, height, chroma_offset) = (session.width, session.height, session.chroma_offset);
        let context = &self.context;
        let pack = &self.pack;
        let sampler = self.samplers.mirror;
        let output = PyroWaveOutput { views, wait: None };
        session.engine.decode_with(&output, |commands: &Commands| {
            let general = vk::ImageLayout::GENERAL;
            pack.dispatch(
                commands,
                &[
                    Binding::Sampled(views[0], sampler, general),
                    Binding::Sampled(views[1], sampler, general),
                    Binding::Sampled(views[2], sampler, general),
                    Binding::Buffer(packed),
                ],
                &push,
                (width.div_ceil(8), height.div_ceil(8)),
            );
            commands.barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );
            commands.image_barriers(&[discard_barrier(
                target,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            )]);
            let region = |aspect, offset, (w, h): (u32, u32)| vk::BufferImageCopy {
                buffer_offset: offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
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
            unsafe {
                context.device().cmd_copy_buffer_to_image(
                    commands.cmd,
                    packed,
                    target,
                    general,
                    &[
                        region(vk::ImageAspectFlags::PLANE_0, 0, (width, height)),
                        region(vk::ImageAspectFlags::PLANE_1, chroma_offset, (cw, ch)),
                    ],
                )
            };
            commands.barrier(
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ,
            );
        })?;

        let frame = DecodedFrame {
            image: target,
            image_view: vk::ImageView::null(),
            layout: vk::ImageLayout::GENERAL,
            array_layer: 0,
            chroma_format: match session.chroma {
                PyroWaveChroma::Yuv420 => ChromaFormat::Yuv420,
                PyroWaveChroma::Yuv444 => ChromaFormat::Yuv444,
            },
            bit_depth: match self.config.format {
                PyroWavePlaneFormat::Unorm8 => BitDepth::Eight,
                PyroWavePlaneFormat::Unorm16 => BitDepth::Ten,
            },
            generation: self.generation,
            width: session.width,
            height: session.height,
            coded_width: session.width,
            coded_height: session.height,
            pts,
            // Every PyroWave frame stands alone.
            display_order: 0,
            is_keyframe: true,
            sampleable: true,
            plane_views: true,
            pin: Some(FramePin::Pool { image }),
        };
        if let Some(frames) = &self.frames {
            let _ = frames.unbounded_send(Ok(frame));
        }
        Ok(())
    }
}

/// Whether `sequence` comes after `current`, modulo 8.
fn is_newer(sequence: u8, current: u8) -> bool {
    let diff = sequence.wrapping_sub(current) & SEQUENCE_MASK;
    diff != 0 && diff <= SEQUENCE_MASK / 2
}

impl DecoderApi for Backend {
    fn decode(&mut self, data: &[u8], pts: u64) -> Result<DecodeStatus> {
        if self.finished {
            return Err(PixelForgeError::InvalidInput(
                "decode after finish".to_string(),
            ));
        }
        let (headers, sequence) = scan(data);
        for header in headers.iter().filter(|h| h.is_start_of_frame()) {
            let same = self.session.as_ref().is_some_and(|s| {
                (s.width, s.height, s.chroma) == (header.width, header.height, header.chroma)
            });
            if !same {
                self.finish_pending()?;
                self.rebuild(header)?;
            }
        }
        // Until a start-of-frame header says what the frames are, nothing
        // can be decoded.
        let Some(session) = &mut self.session else {
            return Ok(DecodeStatus::NeedsKeyframe);
        };
        let Some(sequence) = sequence else {
            return Ok(DecodeStatus::Buffered);
        };
        match session.engine.sequence() {
            Some(current) if is_newer(sequence, current) => {
                self.finish_pending()?;
                self.pending = Some((sequence, pts));
            }
            None => self.pending = Some((sequence, pts)),
            // The current frame, or an older one the decoder drops.
            Some(_) => {}
        }
        let session = self.session.as_mut().expect("checked above");
        session.engine.push_packet(data)?;
        if session.engine.is_ready(false) {
            let pts = self.pending.map_or(pts, |(_, pts)| pts);
            self.emit(pts)?;
            self.pending = None;
            self.active_blocks = None;
            return Ok(DecodeStatus::Decoded);
        }
        Ok(DecodeStatus::Buffered)
    }

    fn reset(&mut self) -> Result<()> {
        if self.finished {
            return Err(PixelForgeError::InvalidInput(
                "reset after finish".to_string(),
            ));
        }
        if let Some(session) = &mut self.session {
            session.engine.clear();
        }
        self.pending = None;
        self.active_blocks = None;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.finished {
            return Err(PixelForgeError::InvalidInput(
                "flush after finish".to_string(),
            ));
        }
        self.finish_pending()
    }

    fn finish(&mut self) -> Result<()> {
        self.flush()?;
        self.finished = true;
        self.frames = None;
        Ok(())
    }

    fn take_frame_receiver(&mut self) -> Option<FrameReceiver> {
        self.receiver.take()
    }

    fn picture_format(&self) -> Option<vk::Format> {
        self.session.as_ref().map(|s| s.format)
    }

    fn set_active_blocks(&mut self, mask: &[u32]) -> Result<()> {
        self.active_blocks = Some(mask.to_vec());
        Ok(())
    }
}
