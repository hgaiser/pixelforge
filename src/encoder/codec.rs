//! The codec-generic encoder.
//!
//! Everything that is identical across H.264, H.265 and AV1 lives here:
//! the shared per-encoder state ([`EncoderCommon`]), the generic driver
//! ([`CodecEncoder`]) that owns the public `submit`/`flush`/`reconfigure`
//! flow, the shared initialization scaffolding ([`build_encoder_common`]) and the
//! shared rate-control decision ([`RateControlPlan`]).
//!
//! A codec is anything that implements [`VideoCodec`]: a small state struct that
//! plugs its *differences* into the generic flow — building the codec-specific
//! StdVideo* graph for a frame, tracking its reference pictures, and emitting its
//! parameter sets. Reading a codec's folder shows only those differences; the
//! scaffolding is here.

use ash::vk;
use ash::vk::TaggedStructure;

use crate::converter::RgbFormat;
use crate::encoder::FrameRate;
use crate::encoder::bframes::check_support as check_b_frame_support;
use crate::encoder::gop::{GopFrameType, GopPlanner, GopPosition};
use crate::encoder::input::{FrameInput, FrameSync, SourceOwnership};
use crate::encoder::pipeline::{
    Delivery, EncodeFuture, EncodePipeline, PipelineConfig, SlotPacketMetadata,
};
use crate::encoder::profile::EncodeProfile;
use crate::encoder::references::{ACKNOWLEDGED_SLOTS, Acknowledgements};
use crate::encoder::resources::{
    EncoderTeardown, UploadParams, align_up, allocate_session_memory, create_command_resources,
    create_dpb_images, destroy_encoder_resources, end_timestamp, get_video_format, lcm,
    query_supported_video_formats, record_post_encode_dpb_barrier, reset_start_timestamp,
    upload_image_to_input,
};
use crate::encoder::rgb::RgbConversionCaps;
use crate::encoder::{
    BFrameSupport, ColorDescription, EncodeConfig, EncodedPacket, EncodedPacketStats, FrameType,
    RateControl, StreamColor,
};
use crate::error::{PixelForgeError, Result};
use crate::sync::TimelinePoint;
use crate::video::{TimelineChain, allocate_command_buffers};
use crate::vulkan::VideoContext;

/// The most DPB slots an encoder uses, for any codec.
pub(crate) const MAX_DPB_SLOTS: usize = 16;

/// Per-encoder state shared by every codec.
///
/// Holds the Vulkan video session, the DPB images, the async [`EncodePipeline`],
/// the GOP structure and the upload path — none of which differ between codecs.
/// Codec-specific state (reference lists, syntax counters, parameter caches)
/// lives in the [`VideoCodec`] implementor instead.
pub(crate) struct EncoderCommon {
    pub context: VideoContext,
    pub config: EncodeConfig,
    /// The frame rate the session was made with, which the stream headers
    /// and the level go by. `config.frame_rate` is what the bitrate
    /// controller budgets for, which `Encoder::set_frame_rate` changes.
    pub header_frame_rate: FrameRate,

    pub video_queue_fn: ash::khr::video_queue::Device,
    pub video_encode_fn: ash::khr::video_encode_queue::Device,
    pub session: vk::VideoSessionKHR,
    pub session_params: vk::VideoSessionParametersKHR,
    pub session_memory: Vec<vk::DeviceMemory>,

    /// Coded extent (display dimensions aligned to the codec block size and the
    /// device's picture-access granularity).
    pub aligned_width: u32,
    pub aligned_height: u32,

    /// Async slot rotation + bitstream readback.
    pub pipeline: EncodePipeline,
    /// Frame types, and the order frames are encoded in. Holds the frames
    /// that wait for the reference frame after them.
    pub gop: GopPlanner<QueuedFrame>,
    /// Monotonic display-order counter (presentation order).
    pub input_frame_num: u64,
    /// Monotonic encode-order counter (decode order / DTS; `0` => first frame).
    pub encode_frame_num: u64,
    /// Set when an invalidation left a reference to predict from: the next
    /// frame shown is the recovery frame, see [`crate::EncodedPacket::is_recovery_frame`].
    pub recovery_pending: bool,

    pub dpb_images: Vec<vk::Image>,
    pub dpb_image_memories: Vec<vk::DeviceMemory>,
    pub dpb_image_views: Vec<vk::ImageView>,
    pub dpb_slot_count: usize,
    /// Whether each DPB slot has been written at least once (governs the
    /// UNDEFINED-vs-DPB old layout in the pre-encode barrier).
    pub dpb_slot_active: Vec<bool>,
    /// Single layered DPB image (true) vs one image per slot (false).
    pub use_layered_dpb: bool,
    /// DPB slot the current frame reconstructs into.
    pub current_dpb_slot: u8,

    pub command_pool: vk::CommandPool,
    pub upload_command_pool: vk::CommandPool,
    pub upload_fence: vk::Fence,
    /// One upload command buffer per pipeline slot. A slot is handed out again
    /// only once its encode is complete, and that encode waited for the
    /// slot's upload, so the buffer is free by then.
    pub upload_command_buffers: Vec<vk::CommandBuffer>,
    /// Signalled by each upload; the encode of the same frame waits on it.
    pub upload_timeline: TimelineChain,
    /// What the encode submission of the frame being encoded waits for.
    pub pending_waits: Vec<vk::SemaphoreSubmitInfo<'static>>,
    /// What the encode submission of the frame being encoded signals besides
    /// its timeline: a release the caller asked for, when the encode is what
    /// reads the source last.
    pub pending_signals: Vec<vk::SemaphoreSubmitInfo<'static>>,
    /// What the encode of the frame being encoded reads.
    pub source: SourceBinding,
    /// Where the bitstream of the frame being encoded goes.
    pub delivery: Delivery,
    /// The point the last encode submission signals. `None` until the frame
    /// being encoded was submitted.
    pub encode_point: Option<TimelinePoint>,
    /// The frames that were encoded and are not shown yet, see
    /// [`VideoCodec::HIDDEN_FRAMES`].
    pub hidden_frames: Vec<HiddenFrame>,
    /// The session's video profile, for images made after creation.
    #[cfg_attr(not(feature = "dmabuf"), allow(dead_code))]
    pub profile: EncodeProfile,
    /// The RGB format the encoder converts from, when it takes RGB input.
    pub rgb_input: Option<RgbFormat>,
    /// What the session's rate control was set to by the last encode
    /// submitted. `None` before the first.
    pub rate_control_state: Option<RateControlState>,
}

impl EncoderCommon {
    /// Set up what a frame's encode reads, copying the source into the input
    /// image of `slot` first when it has to. Returns the frame, ready to wait
    /// for its encode, and the point where its source is free again if
    /// something before the encode is the last to read it.
    ///
    /// `sync.waits` go to the frame's first submission and
    /// `sync.release_signals` to the one that is last to read the source:
    /// the copy when there is one, the encode otherwise.
    pub fn prepare_source(
        &mut self,
        slot: usize,
        input: FrameInput,
        sync: FrameSync,
    ) -> Result<(HeldFrame, Option<TimelinePoint>)> {
        let (slot_image, slot_view, slot_layout) = {
            let slot = self.pipeline.slot(slot);
            (
                slot.input_image,
                slot.input_image_view,
                slot.input_image_layout,
            )
        };
        let slot_binding = SourceBinding {
            image: slot_image,
            view: slot_view,
            extent: None,
            ownership: None,
        };
        let mut released = None;
        let (source, waits, signals) = match input {
            FrameInput::InPlace => (slot_binding, sync.waits, sync.release_signals),
            FrameInput::Copy { image, ownership } => {
                let (semaphore, value) = self.upload_timeline.pending_signal();
                let done = vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .value(value)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                let mut signals = vec![done];
                signals.extend(sync.release_signals);
                let params = UploadParams {
                    upload_command_buffer: self.upload_command_buffers[slot],
                    src_image: image,
                    src_ownership: ownership,
                    dst_image: slot_image,
                    width: self.config.dimensions.width,
                    height: self.config.dimensions.height,
                    chroma_format: self.config.chroma_format,
                    input_image_layout: slot_layout,
                    rgb: self.rgb_input.is_some(),
                    upload_queue: self.context.transfer_queue(),
                    waits: &sync.waits,
                    signals: &signals,
                };
                upload_image_to_input(&self.context, &params)?;
                self.upload_timeline.commit();
                self.pipeline.slot_mut(slot).input_image_layout =
                    vk::ImageLayout::VIDEO_ENCODE_SRC_KHR;
                let point = TimelinePoint::new(semaphore, value);
                released = Some(point);
                (slot_binding, vec![point.wait_info()], Vec::new())
            }
            FrameInput::Direct {
                image,
                view,
                extent,
                ownership,
            } => (
                SourceBinding {
                    image,
                    view,
                    extent: Some(extent),
                    ownership: Some(ownership),
                },
                sync.waits,
                sync.release_signals,
            ),
        };
        Ok((
            HeldFrame {
                slot,
                source,
                waits,
                signals,
                submitted: std::time::Instant::now(),
            },
            released,
        ))
    }

    /// Make `frame` the frame being encoded: the codec hooks record into its
    /// slot and read its source from here on.
    pub fn begin_encode(&mut self, frame: HeldFrame, delivery: Delivery) {
        self.pipeline.begin_encode(frame.slot);
        self.source = frame.source;
        self.pending_waits = frame.waits;
        self.pending_signals = frame.signals;
        self.delivery = delivery;
        self.encode_point = None;
    }

    /// The view the current frame's encode reads.
    pub fn source_view(&self) -> vk::ImageView {
        self.source.view
    }

    /// The coded extent of the current frame's source picture.
    ///
    /// The aligned extent for the encoder's own input images, which are made
    /// that large and have their padding zeroed. A source read directly may
    /// be only the display size, as a DMA-BUF from a capture protocol has to
    /// be. Its coded extent is then the display size, which the spec allows:
    /// the stream headers already crop to it, and what the encoder reads
    /// beyond the image is the implementation's padding.
    pub fn source_coded_extent(&self) -> vk::Extent2D {
        let aligned = vk::Extent2D {
            width: self.aligned_width,
            height: self.aligned_height,
        };
        match self.source.extent {
            Some(extent) if extent.width < aligned.width || extent.height < aligned.height => {
                vk::Extent2D {
                    width: self.config.dimensions.width,
                    height: self.config.dimensions.height,
                }
            }
            _ => aligned,
        }
    }

    /// Record the barrier that brings a directly read source into
    /// `VIDEO_ENCODE_SRC_KHR` on the encode queue. Nothing to do for the
    /// encoder's own input images, which are already there.
    ///
    /// # Safety
    ///
    /// `command_buffer` must be recording, before the encode.
    pub unsafe fn record_source_acquire(&self, command_buffer: vk::CommandBuffer) {
        let (Some(ownership), Some(family)) = (
            self.source.ownership,
            self.context.video_encode_queue_family(),
        ) else {
            return;
        };
        let barrier = [ownership.acquire_barrier(
            self.source.image,
            family,
            vk::ImageLayout::VIDEO_ENCODE_SRC_KHR,
            vk::PipelineStageFlags2::VIDEO_ENCODE_KHR,
            vk::AccessFlags2::VIDEO_ENCODE_READ_KHR,
        )];
        unsafe {
            self.context.sync2().cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            );
        }
    }

    /// Record the barrier that hands a directly read source back after the
    /// encode, in `GENERAL`.
    ///
    /// # Safety
    ///
    /// `command_buffer` must be recording, after the encode.
    pub unsafe fn record_source_release(&self, command_buffer: vk::CommandBuffer) {
        let (Some(ownership), Some(family)) = (
            self.source.ownership,
            self.context.video_encode_queue_family(),
        ) else {
            return;
        };
        let barrier = [ownership.release_barrier(
            self.source.image,
            family,
            vk::ImageLayout::VIDEO_ENCODE_SRC_KHR,
            vk::PipelineStageFlags2::VIDEO_ENCODE_KHR,
        )];
        unsafe {
            self.context.sync2().cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            );
        }
    }

    /// Record the metadata for the packet the current slot will produce.
    pub fn set_pending_metadata(&mut self, metadata: SlotPacketMetadata) {
        self.pipeline.set_pending_metadata(metadata);
    }

    /// Submit the recorded command buffer for the current slot and mark its
    /// DPB slot active. [`Self::encode_point`] is what the submission signals.
    pub fn submit_frame(&mut self) -> Result<()> {
        let encode_queue = self.context.video_encode_queue().ok_or_else(|| {
            PixelForgeError::NoSuitableDevice("No video encode queue available".to_string())
        })?;
        let waits = std::mem::take(&mut self.pending_waits);
        let signals = std::mem::take(&mut self.pending_signals);
        let delivery = std::mem::replace(&mut self.delivery, Delivery::Packet);
        let point = self.pipeline.submit_current(
            &self.context,
            encode_queue,
            &waits,
            &signals,
            delivery,
        )?;
        self.encode_point = Some(point);
        self.dpb_slot_active[self.current_dpb_slot as usize] = true;
        Ok(())
    }

    /// Record one frame's encode into the current slot's command buffer,
    /// from begin coding to the end of the command buffer, and submit it.
    ///
    /// The codec builds what differs: the reference slots, the encode info
    /// with its picture info, and its rate control structs.
    pub fn record_encode<R, L>(&mut self, cmd: EncodeCommands<'_, R, L>) -> Result<()>
    where
        R: for<'x> vk::Extends<vk::VideoBeginCodingInfoKHR<'x>>
            + for<'x> vk::Extends<vk::VideoCodingControlInfoKHR<'x>>
            + TaggedStructure<'static>
            + Copy,
        L: for<'x> vk::Extends<vk::VideoEncodeRateControlLayerInfoKHR<'x>>
            + TaggedStructure<'static>
            + Copy,
    {
        let slot = self.pipeline.current();
        let command_buffer = slot.encode_command_buffer;
        let query_pool = slot.query_pool;
        let timestamp_query_pool = slot.timestamp_query_pool;
        let state = cmd.rate_control.state();
        // What the session's rate control is set to before this frame. Begin
        // coding has to state it, and a control command then changes it to
        // this frame's, without a reset, when the bitrate changed.
        let current = self.rate_control_state.unwrap_or(state);
        let change = !cmd.reset && current != state;

        let mut codec_layer = cmd.codec_layer;
        let rc_layers = [self.rate_control_layer(state).push(&mut codec_layer)];
        let mut rc_info = self.rate_control_info(state, &rc_layers);

        reset_start_timestamp(self.device(), command_buffer, timestamp_query_pool);

        // Ash links pNext chains in place, so each command needs its own
        // extension structs. The first frame sets rate control with the
        // control command below, after RESET, rather than here.
        let mut begin_codec_rc = cmd.codec_rate_control;
        let mut begin_codec_layer = cmd.codec_layer;
        let begin_layers = [self
            .rate_control_layer(current)
            .push(&mut begin_codec_layer)];
        let mut begin_rc = self.rate_control_info(current, &begin_layers);
        let mut begin_info = vk::VideoBeginCodingInfoKHR::default()
            .video_session(self.session)
            .video_session_parameters(self.session_params)
            .reference_slots(cmd.begin_slots)
            .push(&mut begin_codec_rc);
        if !cmd.first_frame {
            begin_info = begin_info.push(&mut begin_rc);
        }
        unsafe {
            self.video_queue_fn
                .cmd_begin_video_coding(command_buffer, &begin_info);
        }

        // RESET + RATE_CONTROL + QUALITY_LEVEL in one control command (matches
        // FFmpeg; required for AMD RADV). A new bitrate alone is RATE_CONTROL
        // only: the coding state stays, so the stream needs no key frame.
        if cmd.reset || change {
            let mut codec_rc = cmd.codec_rate_control;
            let mut quality_level_info = vk::VideoEncodeQualityLevelInfoKHR::default()
                .quality_level(self.config.quality_level);
            let mut control_info = vk::VideoCodingControlInfoKHR::default()
                .push(&mut rc_info)
                .push(&mut codec_rc);
            control_info = if cmd.reset {
                control_info
                    .flags(
                        vk::VideoCodingControlFlagsKHR::RESET
                            | vk::VideoCodingControlFlagsKHR::ENCODE_RATE_CONTROL
                            | vk::VideoCodingControlFlagsKHR::ENCODE_QUALITY_LEVEL,
                    )
                    .push(&mut quality_level_info)
            } else {
                tracing::debug!(
                    "Rate control: {} to {} bits per second on average, peak {} to {}",
                    current.average_bitrate,
                    state.average_bitrate,
                    current.max_bitrate,
                    state.max_bitrate,
                );
                control_info.flags(vk::VideoCodingControlFlagsKHR::ENCODE_RATE_CONTROL)
            };
            unsafe {
                self.video_queue_fn
                    .cmd_control_video_coding(command_buffer, &control_info);
            }
        }

        unsafe {
            let device = self.device();
            device.cmd_begin_query(
                command_buffer,
                query_pool,
                0,
                vk::QueryControlFlags::empty(),
            );
            self.video_encode_fn
                .cmd_encode_video(command_buffer, cmd.encode_info);
            device.cmd_end_query(command_buffer, query_pool, 0);
            end_timestamp(device, command_buffer, timestamp_query_pool);

            if cmd.post_encode_barrier {
                record_post_encode_dpb_barrier(
                    device,
                    command_buffer,
                    &self.dpb_images,
                    self.use_layered_dpb,
                    self.current_dpb_slot,
                );
            }

            self.video_queue_fn
                .cmd_end_video_coding(command_buffer, &vk::VideoEndCodingInfoKHR::default());
            self.record_source_release(command_buffer);
            self.device()
                .end_command_buffer(command_buffer)
                .map_err(PixelForgeError::vk("vkEndCommandBuffer"))?;
        }

        self.submit_frame()?;
        self.rate_control_state = Some(state);
        Ok(())
    }

    /// The rate control layer for `state`, without the codec's layer info.
    fn rate_control_layer(
        &self,
        state: RateControlState,
    ) -> vk::VideoEncodeRateControlLayerInfoKHR<'static> {
        vk::VideoEncodeRateControlLayerInfoKHR::default()
            .average_bitrate(u64::from(state.average_bitrate))
            .max_bitrate(u64::from(state.max_bitrate))
            .frame_rate_numerator(state.frame_rate.numerator)
            .frame_rate_denominator(state.frame_rate.denominator)
    }

    /// The rate control info for `state`, with its `layers`.
    fn rate_control_info<'a>(
        &self,
        state: RateControlState,
        layers: &'a [vk::VideoEncodeRateControlLayerInfoKHR<'a>],
    ) -> vk::VideoEncodeRateControlInfoKHR<'a> {
        let info = vk::VideoEncodeRateControlInfoKHR::default().rate_control_mode(state.mode);
        if state.mode == vk::VideoEncodeRateControlModeFlagsKHR::DISABLED {
            return info;
        }
        info.layers(layers)
            .virtual_buffer_size_in_ms(state.virtual_buffer_size_ms)
            // Vulkan wants it at most the buffer, which `Encoder::set_frame_rate`
            // can make smaller.
            .initial_virtual_buffer_size_in_ms(
                self.config
                    .initial_virtual_buffer_size_ms
                    .min(state.virtual_buffer_size_ms),
            )
    }

    /// The `ash` device handle.
    pub fn device(&self) -> &ash::Device {
        self.context.device()
    }
}

/// What one frame's encode reads: the slot's own input image, or a source
/// read directly.
#[derive(Default)]
pub(crate) struct SourceBinding {
    pub image: vk::Image,
    pub view: vk::ImageView,
    /// The image's size, for a source read directly; `None` for the slot's
    /// input image, which has the aligned extent.
    pub extent: Option<vk::Extent2D>,
    /// The ownership transfers the encode does, for a source read directly.
    pub ownership: Option<SourceOwnership>,
}

/// A submitted frame that waits for its encode: its pipeline slot, which holds
/// the pixels unless the encode reads the source directly, and what the encode
/// submission needs.
pub(crate) struct HeldFrame {
    pub slot: usize,
    pub source: SourceBinding,
    /// What the encode submission waits for.
    pub waits: Vec<vk::SemaphoreSubmitInfo<'static>>,
    /// What the encode submission signals besides its timeline.
    pub signals: Vec<vk::SemaphoreSubmitInfo<'static>>,
    /// When the frame was submitted, for the packet's latency.
    pub submitted: std::time::Instant,
}

/// A frame the planner holds, or hands back to be encoded.
pub(crate) struct QueuedFrame {
    pub frame: HeldFrame,
    /// Display order (PTS) since the encoder was made.
    pub display_order: u64,
}

/// A frame that was encoded before frames shown earlier, in a codec that
/// hides such a frame until its turn (see [`VideoCodec::HIDDEN_FRAMES`]).
pub(crate) struct HiddenFrame {
    pub display_order: u64,
    /// The type of the frame, which is the type of the packet that shows it.
    pub frame_type: FrameType,
    /// The packet that shows the frame.
    pub show_packet: Vec<u8>,
    /// Whether the client is asked to acknowledge the frame, which it does
    /// once the packet that shows it is decoded.
    pub asks_acknowledgement: bool,
    /// When the frame was submitted, for the packet's latency.
    pub submitted: std::time::Instant,
}

/// Everything a single frame needs to know about its schedule, so the codec
/// hooks all see a consistent view.
pub(crate) struct FramePlan {
    pub gop: GopPosition,
    /// Presentation order (PTS).
    pub display_order: u64,
    /// Encode order; `0` marks the very first encoded frame.
    pub encode_index: u64,
    /// How far decode order runs ahead of display order, which the DTS is
    /// shifted back by so it is never after the PTS.
    pub reorder_delay: u32,
    /// Whether the frame is encoded now and shown later, by a packet of its
    /// own. Only with [`VideoCodec::HIDDEN_FRAMES`].
    pub hidden: bool,
}

impl FramePlan {
    pub fn is_idr(&self) -> bool {
        self.gop.frame_type.is_idr()
    }
    pub fn is_reference(&self) -> bool {
        self.gop.is_reference
    }
    pub fn is_b(&self) -> bool {
        self.gop.frame_type == GopFrameType::B
    }
    /// 0 for IDR and P-frames, and the depth in the pyramid for a B-frame.
    pub fn pyramid_level(&self) -> u8 {
        self.gop.pyramid_level
    }
    pub fn is_first_frame(&self) -> bool {
        self.encode_index == 0
    }
    pub fn pic_order_cnt(&self) -> i32 {
        self.gop.pic_order_cnt
    }
    /// The stream-level frame type for packet metadata.
    pub fn frame_type(&self) -> FrameType {
        match self.gop.frame_type {
            GopFrameType::Idr => FrameType::Idr,
            GopFrameType::P => FrameType::P,
            GopFrameType::B => FrameType::B,
        }
    }
    /// The packet's decode timestamp: the encode order, shifted back by the
    /// reorder delay. Below zero for the first packets of a stream with
    /// B-frames.
    pub fn dts(&self) -> i64 {
        self.encode_index as i64 - i64::from(self.reorder_delay)
    }
}

/// The codec header (if any) produced by [`VideoCodec::begin_picture`].
pub(crate) struct PictureSetup {
    /// Codec header to prepend (SPS/PPS, VPS/SPS/PPS, AV1 sequence header).
    /// `Some` only for frames that carry one (typically the IDR/key frame).
    pub header: Option<Vec<u8>>,
}

/// What differs between the codecs in one frame's encode commands, for
/// [`EncoderCommon::record_encode`].
pub(crate) struct EncodeCommands<'a, R, L> {
    /// The slots for begin coding: the setup slot as inactive (index -1),
    /// if the frame is a reference, then the references it uses.
    pub begin_slots: &'a [vk::VideoReferenceSlotInfoKHR<'a>],
    /// The encode, with the codec's picture info chained in.
    pub encode_info: &'a vk::VideoEncodeInfoKHR<'a>,
    pub rate_control: &'a RateControlPlan,
    /// The codec's rate control info, such as
    /// `VideoEncodeH264RateControlInfoKHR`.
    pub codec_rate_control: R,
    /// The codec's rate control layer info, such as
    /// `VideoEncodeH264RateControlLayerInfoKHR`.
    pub codec_layer: L,
    /// Whether this is the session's first frame.
    pub first_frame: bool,
    /// Whether to reset the coding state and set rate control and the
    /// quality level with a control command. At least on the first frame.
    pub reset: bool,
    /// Whether to make the DPB write visible with a barrier after the encode.
    pub post_encode_barrier: bool,
}

/// The resolved rate-control decision for a frame.
///
/// The CQP/CBR/VBR selection logic is identical across codecs; only the default
/// QP the controller starts from differs (H.264/H.265 use 26, AV1 uses 128), so
/// the codec passes that in. Each codec then wires these values into its own
/// `VideoEncode*RateControl*InfoKHR` structs.
pub(crate) struct RateControlPlan {
    pub mode: vk::VideoEncodeRateControlModeFlagsKHR,
    pub average_bitrate: u32,
    pub max_bitrate: u32,
    /// QP/q-index: the configured quantizer for CQP, otherwise the
    /// codec's default starting point for the bitrate controller.
    pub qp: u32,
    /// The frame rate the controller budgets each frame for.
    pub frame_rate: FrameRate,
    /// The size of the controller's leaky bucket.
    pub virtual_buffer_size_ms: u32,
}

impl RateControlPlan {
    pub fn new(config: &EncodeConfig, controller_default_qp: u32) -> Self {
        let (mode, average_bitrate, max_bitrate, qp) = match config.rate_control {
            RateControl::Cqp { qp } => (vk::VideoEncodeRateControlModeFlagsKHR::DISABLED, 0, 0, qp),
            RateControl::Cbr { bitrate } => (
                vk::VideoEncodeRateControlModeFlagsKHR::CBR,
                bitrate,
                bitrate,
                controller_default_qp,
            ),
            RateControl::Vbr { target, max } => (
                vk::VideoEncodeRateControlModeFlagsKHR::VBR,
                target,
                max,
                controller_default_qp,
            ),
        };
        Self {
            mode,
            average_bitrate,
            max_bitrate,
            qp,
            frame_rate: config.frame_rate,
            virtual_buffer_size_ms: config.virtual_buffer_size_ms,
        }
    }

    /// The decision for the frame `plan`. With a constant quantizer, a
    /// B-frame gets a coarser one: no frame, or fewer frames, predict from
    /// it, so its bits buy less. `b_offset` is what is added for a B-frame
    /// that is not a reference; `max` is the largest quantizer the codec has.
    pub fn for_frame(
        config: &EncodeConfig,
        controller_default_qp: u32,
        plan: &FramePlan,
        b_offset: u32,
        max: u32,
    ) -> Self {
        let mut rc = Self::new(config, controller_default_qp);
        if rc.is_disabled() && plan.is_b() {
            rc.qp = (rc.qp + b_frame_qp_offset(plan, b_offset)).min(max);
        }
        rc
    }

    pub fn is_disabled(&self) -> bool {
        self.mode == vk::VideoEncodeRateControlModeFlagsKHR::DISABLED
    }

    /// What the session's rate control state holds of this decision.
    pub fn state(&self) -> RateControlState {
        RateControlState {
            mode: self.mode,
            average_bitrate: self.average_bitrate,
            max_bitrate: self.max_bitrate,
            frame_rate: self.frame_rate,
            virtual_buffer_size_ms: self.virtual_buffer_size_ms,
        }
    }
}

/// What a video session's rate control is set to, of what changes between
/// frames. The quantizer of a constant quantizer is not in it: it goes with
/// each frame's picture info, not with the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RateControlState {
    pub mode: vk::VideoEncodeRateControlModeFlagsKHR,
    pub average_bitrate: u32,
    pub max_bitrate: u32,
    pub frame_rate: FrameRate,
    pub virtual_buffer_size_ms: u32,
}

/// What a constant quantizer is raised by for the B-frame `plan`.
///
/// Each level of a pyramid is a step of half `b_offset` more than the level
/// above it: fewer frames predict from a deeper frame. A B-frame that is not
/// a reference gets `b_offset` at least, also in a flat group, where it is at
/// level 1.
fn b_frame_qp_offset(plan: &FramePlan, b_offset: u32) -> u32 {
    let by_level = u32::from(plan.pyramid_level()) * (b_offset / 2);
    if plan.is_reference() {
        by_level
    } else {
        by_level.max(b_offset)
    }
}

/// A video codec plugged into the generic [`CodecEncoder`].
///
/// Implementors are small state structs (reference lists, syntax counters,
/// parameter caches). The generic driver calls these hooks in order around each
/// frame; everything else (slot rotation, upload, readback, teardown) is shared.
pub(crate) trait VideoCodec: Sized + Send {
    /// Whether the codec has no reordering of its own, and hides a frame
    /// that is encoded before frames shown earlier (AV1).
    ///
    /// Such a frame has no packet: its bitstream goes in front of the next
    /// packet. When its turn to be shown comes, a packet from
    /// [`Self::show_packet`] shows it. So the packets are in display order,
    /// and their decode timestamps are their presentation timestamps.
    const HIDDEN_FRAMES: bool = false;

    /// The packet that shows the hidden frame `plan`, which was just encoded
    /// into `dpb_slot`. Only called with [`Self::HIDDEN_FRAMES`].
    fn show_packet(&self, _plan: &FramePlan, _dpb_slot: u8) -> Vec<u8> {
        Vec::new()
    }

    /// Per-frame prologue: codec IDR/key-frame resets and header retrieval.
    /// Runs before recording; returns the packet's frame type and header.
    fn begin_picture(
        &mut self,
        common: &mut EncoderCommon,
        plan: &FramePlan,
    ) -> Result<PictureSetup>;

    /// Record the codec-specific encode commands and submit the frame. Builds
    /// the StdVideo* graph on its own stack (so the FFI pointers stay valid until
    /// `cmd_encode_video`) and finishes via [`EncoderCommon::submit_frame`].
    /// An error means that nothing was submitted.
    fn record_picture(&mut self, common: &mut EncoderCommon, plan: &FramePlan) -> Result<()>;

    /// Per-frame epilogue: advance reference lists, syntax counters and the next
    /// DPB slot. Runs after submission.
    fn end_picture(&mut self, common: &mut EncoderCommon, plan: &FramePlan);

    /// Reference frame invalidation: drop every held reference the client can no
    /// longer decode and arrange for the next frame to predict from a surviving
    /// one.
    ///
    /// `first_lost_display_order` is the display order (the `pts` reported on
    /// encoded packets) of the earliest frame the client lost. The client
    /// lost every frame encoded after it too, so every reference from the
    /// first one encoded that is shown at or after it is dropped (see
    /// [`ReferenceSet::invalidate`](crate::encoder::references::ReferenceSet::invalidate)).
    /// Returns `true` if a usable reference survives; `false` if none remain
    /// and the caller must fall back to an IDR.
    fn invalidate_references(
        &mut self,
        common: &mut EncoderCommon,
        first_lost_display_order: u64,
    ) -> bool;

    /// Whether the reference frame of `level` encoded next becomes the
    /// candidate for an acknowledgement (see
    /// [`ReferenceSet::takes_candidate`](crate::encoder::references::ReferenceSet::takes_candidate)).
    fn takes_candidate(&self, level: u8, is_idr: bool) -> bool;

    /// The client decoded the frame shown at `display_order` (see
    /// [`ReferenceSet::acknowledge`](crate::encoder::references::ReferenceSet::acknowledge)).
    fn acknowledge_reference(&mut self, display_order: u64);

    /// Build the codec parameter sets and create Vulkan session parameters.
    /// Used at init and by `set_color`.
    fn create_session_params(
        &self,
        common: &EncoderCommon,
        desc: &ColorDescription,
    ) -> Result<vk::VideoSessionParametersKHR>;

    /// Drop any cached header after the session parameters change.
    fn invalidate_header_cache(&mut self);
}

/// The codec-generic encoder: shared state plus a codec.
///
/// This owns the entire public encode flow; the codec only supplies its
/// differences through [`VideoCodec`].
pub struct CodecEncoder<C: VideoCodec> {
    pub(crate) common: EncoderCommon,
    pub(crate) codec: C,
}

// SAFETY: the only non-Send state is the persistently-mapped bitstream pointer
// inside the pipeline slots, which is synchronized via Vulkan fences and only
// read on the dedicated readback thread (see `pipeline`). The codec state is
// `Send` by the trait bound.
unsafe impl<C: VideoCodec> Send for CodecEncoder<C> {}

impl<C: VideoCodec> CodecEncoder<C> {
    /// The input image of the slot the next frame takes (a
    /// `ColorConverter::convert` target that avoids an intermediate copy).
    pub fn input_image(&self) -> vk::Image {
        self.common.pipeline.input_image()
    }

    /// Take one frame from `input`, returning a future for the next packet
    /// of the stream. See [`crate::Encoder::submit`].
    ///
    /// The frame is encoded now, or, as a B-frame, once the reference frame
    /// after it is submitted. Either way the frames the planner hands back
    /// are encoded here, in encode order.
    pub fn encode_frame(&mut self, input: FrameInput, sync: FrameSync) -> Result<EncodeFuture> {
        self.take_frame(input, sync, false)
    }

    /// Take one frame and encode it now, with the frames that wait before
    /// it: a frame that must not wait, because its source is another slot's
    /// image ([`crate::Encoder::repeat`]).
    pub fn encode_frame_now(&mut self, input: FrameInput, sync: FrameSync) -> Result<EncodeFuture> {
        self.take_frame(input, sync, true)
    }

    fn take_frame(
        &mut self,
        input: FrameInput,
        sync: FrameSync,
        now: bool,
    ) -> Result<EncodeFuture> {
        // Waits until the slot we are about to record over was read back.
        let slot = self.common.pipeline.next_index();
        let (frame, released) = self.common.prepare_source(slot, input, sync)?;
        self.common.pipeline.take_slot();
        let mut future = self.common.pipeline.new_future();

        let display_order = self.common.input_frame_num;
        self.common.input_frame_num += 1;
        let queued = QueuedFrame {
            frame,
            display_order,
        };
        let mut ready = Vec::new();
        if now {
            ready.extend(self.common.gop.close());
        }
        ready.extend(self.common.gop.push(queued));
        if now {
            ready.extend(self.common.gop.close());
        }
        let encoded = self.encode_ready(ready)?;
        // A frame written in place and still waiting has nothing to release:
        // the future keeps the point it was made with, which is signalled.
        let point = encoded
            .into_iter()
            .find_map(|(order, point)| (order == display_order).then_some(point));
        if let Some(point) = released.or(point) {
            future.set_released(point);
        }
        Ok(future)
    }

    /// Encode `ready` in its order, and return the display order of each
    /// frame with the point its encode submission signals.
    ///
    /// If an encode fails, nothing more is encoded: the frames left, and the
    /// frames that wait, are dropped, the futures not yet resolved resolve
    /// with an error, and the next frame is an IDR, because the reference
    /// state after a failed encode is not known.
    fn encode_ready(
        &mut self,
        ready: Vec<(QueuedFrame, GopPosition)>,
    ) -> Result<Vec<(u64, TimelinePoint)>> {
        let reorder_delay = self.common.gop.reorder_delay();
        // A frame is hidden if a frame after it in this order is shown
        // before it. A group is always handed over whole, so the frames
        // after it are all here.
        let display_orders: Vec<u64> = ready.iter().map(|(q, _)| q.display_order).collect();
        let mut encoded = Vec::with_capacity(ready.len());
        let mut ready = ready.into_iter().enumerate();
        while let Some((index, (queued, gop))) = ready.next() {
            let plan = FramePlan {
                gop,
                display_order: queued.display_order,
                encode_index: self.common.encode_frame_num,
                reorder_delay,
                hidden: C::HIDDEN_FRAMES
                    && display_orders[index + 1..]
                        .iter()
                        .any(|&later| later < queued.display_order),
            };
            let slot = queued.frame.slot;
            let result = self
                .encode_planned(queued.frame, &plan)
                .and_then(|point| self.show_hidden_frames(&plan).map(|()| point));
            match result {
                Ok(point) => encoded.push((plan.display_order, point)),
                Err(e) => {
                    self.common.hidden_frames.clear();
                    let left = ready.map(|(_, (queued, _))| queued);
                    let waiting = self.common.gop.abandon();
                    self.common.pipeline.release(slot);
                    for queued in left.chain(waiting) {
                        self.common.pipeline.release(queued.frame.slot);
                    }
                    self.common.pipeline.drop_waiting_futures();
                    return Err(e);
                }
            }
        }
        Ok(encoded)
    }

    /// Encode the frames that wait now, as a shorter group.
    pub fn close_group(&mut self) -> Result<()> {
        let ready = self.common.gop.close();
        self.encode_ready(ready).map(|_| ())
    }

    /// After the shown frame `plan`, show the hidden frames whose turn it
    /// is: those that come next in display order. Each gets a packet made
    /// here, with no encode.
    fn show_hidden_frames(&mut self, plan: &FramePlan) -> Result<()> {
        if plan.hidden {
            return Ok(());
        }
        let mut next = plan.display_order + 1;
        while let Some(index) = self
            .common
            .hidden_frames
            .iter()
            .position(|hidden| hidden.display_order == next)
        {
            let hidden = self.common.hidden_frames.swap_remove(index);
            let latency = hidden.submitted.elapsed().as_nanos() as u64;
            self.common.pipeline.submit_synthetic(EncodedPacket {
                data: hidden.show_packet,
                frame_type: hidden.frame_type,
                is_recovery_frame: false,
                asks_acknowledgement: hidden.asks_acknowledgement,
                pts: hidden.display_order,
                dts: hidden.display_order as i64,
                stats: EncodedPacketStats {
                    gpu_time_ns: None,
                    frame_latency_ns: latency,
                    wall_latency_ns: 0,
                },
            })?;
            next += 1;
        }
        Ok(())
    }

    /// Encode `frame` now, as `plan` says. Returns the point its encode
    /// submission signals. An error means that nothing was submitted.
    fn encode_planned(&mut self, frame: HeldFrame, plan: &FramePlan) -> Result<TimelinePoint> {
        let submitted = frame.submitted;
        let delivery = if plan.hidden {
            Delivery::Carry
        } else {
            Delivery::Packet
        };
        self.common.begin_encode(frame, delivery);

        let setup = self.codec.begin_picture(&mut self.common, plan)?;
        // The first frame shown after an invalidation that kept a reference. An
        // IDR requested in between recovers by itself and isn't marked.
        let is_recovery_frame = !plan.hidden
            && std::mem::take(&mut self.common.recovery_pending)
            && plan.frame_type() != FrameType::Idr;
        // Decided after `begin_picture`, which can let a candidate go.
        let asks_acknowledgement = plan.is_reference()
            && self
                .codec
                .takes_candidate(plan.pyramid_level(), plan.is_idr());
        self.common.set_pending_metadata(SlotPacketMetadata {
            frame_type: plan.frame_type(),
            is_recovery_frame,
            asks_acknowledgement: asks_acknowledgement && !plan.hidden,
            pts: plan.display_order,
            // With hidden frames the packets are in display order.
            dts: if C::HIDDEN_FRAMES {
                plan.display_order as i64
            } else {
                plan.dts()
            },
            header: setup.header,
            timestamps: [0; 2],
            now: submitted,
        });

        let dpb_slot = self.common.current_dpb_slot;
        self.codec.record_picture(&mut self.common, plan)?;
        self.common.encode_frame_num += 1;
        if plan.hidden {
            self.common.hidden_frames.push(HiddenFrame {
                display_order: plan.display_order,
                frame_type: plan.frame_type(),
                show_packet: self.codec.show_packet(plan, dpb_slot),
                asks_acknowledgement,
                submitted,
            });
        }
        self.codec.end_picture(&mut self.common, plan);
        Ok(self
            .common
            .encode_point
            .take()
            .expect("record_picture submits the frame"))
    }

    /// End-of-stream barrier: encode the frames that wait, then wait for all
    /// in-flight frames to be read back.
    pub fn flush(&mut self) -> Result<()> {
        self.close_group()?;
        self.common.pipeline.flush();
        Ok(())
    }

    /// Force the next frame to be an IDR/key frame. The frames that wait
    /// are encoded now, before it.
    pub fn request_idr(&mut self) {
        self.common.gop.request_idr();
        if let Err(e) = self.close_group() {
            // Their futures resolve with the error.
            tracing::warn!("Encoding the frames before a requested IDR failed: {e}");
        }
    }

    /// Reference frame invalidation: drop references the client lost and predict
    /// the next frame from a surviving reference, falling back to an IDR when no
    /// reference survives. See [`crate::Encoder::invalidate_reference_frames`].
    ///
    /// For the IDR, the oldest frame that waits for its group is encoded as
    /// one at once, so no frame is encoded from the lost references.
    pub fn invalidate_reference_frames(&mut self, first_lost_display_order: u64) -> bool {
        if self
            .codec
            .invalidate_references(&mut self.common, first_lost_display_order)
        {
            self.common.recovery_pending = true;
            return true;
        }
        self.common.recovery_pending = false;
        let ready = self.common.gop.restart();
        if let Err(e) = self.encode_ready(ready) {
            // Its future resolves with the error, and the next frame is an IDR.
            tracing::warn!("Encoding the IDR after lost references failed: {e}");
        }
        false
    }

    /// The client decoded the frame shown at `display_order`, which asked
    /// for an acknowledgement. See [`crate::Encoder::acknowledge_reference`].
    pub fn acknowledge_reference(&mut self, display_order: u64) {
        self.codec.acknowledge_reference(display_order);
    }

    /// Rebuild session parameters with a new stream colour; the next frame is
    /// an IDR/key frame carrying the updated header.
    pub fn set_color(&mut self, color: StreamColor) -> Result<()> {
        // Encode the frames that wait with the old parameters, and drain
        // in-flight encodes before mutating shared session parameters.
        self.close_group()?;
        self.common.pipeline.wait_all_free();
        let desc = color.description();

        let old_session_params = self.common.session_params;
        let new_session_params = self.codec.create_session_params(&self.common, &desc)?;
        unsafe {
            self.common
                .video_queue_fn
                .destroy_video_session_parameters(old_session_params, None);
        }

        self.common.session_params = new_session_params;
        self.common.config.color = color;
        self.codec.invalidate_header_cache();
        self.common.gop.request_idr();
        Ok(())
    }

    /// Encode the frames from now on with `rate_control`, which the caller
    /// checked. The frames that wait for their group are among them.
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        self.common.config.rate_control = rate_control;
    }

    /// Budget the frames from now on for `frame_rate`, with a leaky bucket of
    /// `virtual_buffer_size_ms`, which the caller checked.
    pub fn set_frame_rate(&mut self, frame_rate: FrameRate, virtual_buffer_size_ms: u32) {
        self.common.config.frame_rate = frame_rate;
        self.common.config.virtual_buffer_size_ms = virtual_buffer_size_ms;
    }
}

impl<C: VideoCodec> Drop for CodecEncoder<C> {
    fn drop(&mut self) {
        unsafe {
            let common = &mut self.common;
            let device = common.context.device();
            // Wait on just the queues this encoder used, not the whole device.
            let _ = common
                .context
                .wait_queue_idle(common.context.transfer_queue());
            if let Some(q) = common.context.video_encode_queue() {
                let _ = common.context.wait_queue_idle(q);
            }

            common.pipeline.destroy(device);
            // A caller may still wait on points these handed out.
            common
                .context
                .retire_semaphore(common.pipeline.timeline_semaphore());
            common
                .context
                .retire_semaphore(common.upload_timeline.semaphore());

            destroy_encoder_resources(
                device,
                &common.video_queue_fn,
                &EncoderTeardown {
                    command_pool: common.command_pool,
                    upload_command_pool: common.upload_command_pool,
                    upload_fence: common.upload_fence,
                    dpb_images: &common.dpb_images,
                    dpb_image_views: &common.dpb_image_views,
                    dpb_image_memories: &common.dpb_image_memories,
                    session: common.session,
                    session_params: common.session_params,
                    session_memory: &common.session_memory,
                },
            );
        }
    }
}

/// What a codec passes to [`build_encoder_common`]; the codec owns the parts that
/// genuinely differ (its profile, block size, reference cap), the builder owns
/// the rest.
pub(crate) struct CommonInitRequest<'a> {
    pub context: &'a VideoContext,
    pub config: &'a EncodeConfig,
    /// The codec profile. Moved into [`EncoderCommon`], since images made
    /// later have to name it too.
    pub profile: EncodeProfile,
    /// The RGB format the encoder converts from, when it takes RGB input.
    pub rgb_input: Option<RgbFormat>,
    /// Device capabilities for this profile, resolved by [`query_video_caps`].
    pub caps: &'a DeviceVideoCaps,
    /// Codec block size for coded-extent alignment (macroblock / CTB / superblock).
    pub align_unit: u32,
    /// Upper bound on the reference window the codec's syntax allows.
    pub max_reference_window: usize,
    /// How many frames back the codec's counters can refer, for the anchor
    /// of [`EncodeConfig::with_acknowledged_references`].
    pub max_reference_age: u64,
    /// The most pictures, the current one included, that the DPB of a stream
    /// of the given aligned coded extent may hold, from the codec's level
    /// limits. `None` when the codec's syntax is the only limit.
    pub max_dpb_pictures: Option<&'a dyn Fn(u32, u32) -> usize>,
    /// How many references one frame may predict from, from the codec's own
    /// capabilities (`maxPPictureL0ReferenceCount`, `maxSingleReferenceCount`).
    pub max_frame_references: usize,
    pub bitstream_buffer_size: usize,
    /// Whether the codec can use a layered DPB image when the driver lacks
    /// `SEPARATE_REFERENCE_IMAGES` (H.264/H.265 yes; AV1 no).
    pub allow_layered_dpb: bool,
    /// What the hardware RGB conversion supports for this profile, queried
    /// alongside the codec capabilities when `rgb_input` is set.
    pub rgb_caps: Option<RgbConversionCaps>,
    /// What the encoder can do with B-frames for this profile, from the
    /// codec's capabilities.
    pub b_frame_support: BFrameSupport,
}

/// Result of [`build_encoder_common`]: the assembled common state plus the
/// negotiated reference counts the codec needs for its parameter sets.
pub(crate) struct CommonInit {
    pub common: EncoderCommon,
    /// How many reconstructed frames stay in the DPB as references.
    pub reference_window: u32,
    /// How many of the newest of those one frame predicts from.
    pub active_reference_count: u32,
    /// How many references one frame may use at most, which is what the
    /// session was made with. More than `active_reference_count` only with
    /// B-frames, which use a reference on each side.
    pub session_active_references: u32,
    /// The limits for the references held for acknowledgements, or `None`
    /// when none are held.
    pub acknowledgements: Option<Acknowledgements>,
}

/// The device-capability fields the generic init needs, resolved once by the
/// codec. Copied out of the Vulkan query so they outlive its pointer chain.
pub(crate) struct DeviceVideoCaps {
    pub picture_access_granularity: vk::Extent2D,
    pub min_coded_extent: vk::Extent2D,
    pub max_coded_extent: vk::Extent2D,
    pub max_dpb_slots: u32,
    pub max_active_reference_pictures: u32,
    /// `minBitstreamBufferSizeAlignment`: the encode's destination range is a
    /// multiple of it.
    pub min_bitstream_buffer_size_alignment: vk::DeviceSize,
    pub flags: vk::VideoCapabilityFlagsKHR,
    pub std_header_version: vk::ExtensionProperties,
}

/// Check `config.quality_level` against the device's
/// `VkVideoEncodeCapabilitiesKHR::maxQualityLevels`.
///
/// Call it before anything else uses the level: a quality level query for a
/// level the device does not have is invalid usage.
pub(crate) fn check_quality_level(config: &EncodeConfig, max_quality_levels: u32) -> Result<()> {
    if config.quality_level >= max_quality_levels {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "{:?} encode: quality level {} is not available, the device has levels 0 to {}",
            config.codec,
            config.quality_level,
            max_quality_levels.saturating_sub(1)
        )));
    }
    Ok(())
}

/// Call `vkGetPhysicalDeviceVideoCapabilitiesKHR` and return its raw result.
pub(crate) fn query_video_capabilities(
    context: &VideoContext,
    profile_info: &vk::VideoProfileInfoKHR,
    capabilities: &mut vk::VideoCapabilitiesKHR,
) -> vk::Result {
    let video_queue_instance =
        ash::khr::video_queue::Instance::load(context.entry(), context.instance());
    unsafe {
        (video_queue_instance
            .fp()
            .get_physical_device_video_capabilities_khr)(
            context.physical_device(),
            profile_info,
            capabilities,
        )
    }
}

/// Run `vkGetPhysicalDeviceVideoCapabilitiesKHR` and resolve the fields the
/// generic init needs.
///
/// The driver *requires* the codec's `VideoEncode*CapabilitiesKHR` chained into
/// `pNext`, so the codec builds the `capabilities` chain (the only codec-specific
/// part) and passes it in already populated with its encode/codec caps structs.
pub(crate) fn query_video_caps(
    context: &VideoContext,
    profile_info: &vk::VideoProfileInfoKHR,
    capabilities: &mut vk::VideoCapabilitiesKHR,
) -> Result<DeviceVideoCaps> {
    let result = query_video_capabilities(context, profile_info, capabilities);
    if result != vk::Result::SUCCESS {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "Failed to query Vulkan Video encode capabilities: {:?}",
            result
        )));
    }
    Ok(DeviceVideoCaps {
        picture_access_granularity: capabilities.picture_access_granularity,
        min_coded_extent: capabilities.min_coded_extent,
        max_coded_extent: capabilities.max_coded_extent,
        max_dpb_slots: capabilities.max_dpb_slots,
        max_active_reference_pictures: capabilities.max_active_reference_pictures,
        min_bitstream_buffer_size_alignment: capabilities.min_bitstream_buffer_size_alignment,
        flags: capabilities.flags,
        std_header_version: capabilities.std_header_version,
    })
}

/// The coded extent for a picture of `size`: aligned to lcm(codec block size,
/// device granularity), then clamped up to the device minimum and re-aligned.
pub(crate) fn aligned_extent(
    size: (u32, u32),
    align_unit: u32,
    granularity: vk::Extent2D,
    min: vk::Extent2D,
) -> (u32, u32) {
    let side = |size: u32, granularity: u32, min: u32| {
        let align = lcm(align_unit, granularity.max(1));
        align_up(align_up(size, align).max(min), align)
    };
    (
        side(size.0, granularity.width, min.width),
        side(size.1, granularity.height, min.height),
    )
}

/// Query capabilities, create the video session, DPB images, command resources,
/// the encode pipeline and the GOP structure — the ~85% of encoder
/// initialization that is identical across codecs.
pub(crate) fn build_encoder_common(req: CommonInitRequest) -> Result<CommonInit> {
    let context = req.context;
    let config = req.config;
    let profile_info = req.profile.info();
    let width = config.dimensions.width;
    let height = config.dimensions.height;

    let video_queue_fn = ash::khr::video_queue::Device::load(context.instance(), context.device());
    let video_encode_fn =
        ash::khr::video_encode_queue::Device::load(context.instance(), context.device());

    // Capabilities were queried by the codec (which chains its codec-specific
    // capability struct, required by the driver) via [`query_video_caps`].
    let capabilities = req.caps;
    check_b_frame_support(config, req.b_frame_support)?;

    let gran_w = capabilities.picture_access_granularity.width.max(1);
    let gran_h = capabilities.picture_access_granularity.height.max(1);
    let (aligned_width, aligned_height) = aligned_extent(
        (width, height),
        req.align_unit,
        capabilities.picture_access_granularity,
        capabilities.min_coded_extent,
    );
    if aligned_width > capabilities.max_coded_extent.width
        || aligned_height > capabilities.max_coded_extent.height
    {
        return Err(PixelForgeError::InvalidInput(format!(
            "Requested coded extent {}x{} (aligned to {}x{} with granularity {}x{}) exceeds device max {}x{} for this profile",
            width,
            height,
            aligned_width,
            aligned_height,
            gran_w,
            gran_h,
            capabilities.max_coded_extent.width,
            capabilities.max_coded_extent.height
        )));
    }
    tracing::info!(
        "Using coded extent {}x{} (granularity {}x{}, min {}x{}, max {}x{})",
        aligned_width,
        aligned_height,
        gran_w,
        gran_h,
        capabilities.min_coded_extent.width,
        capabilities.min_coded_extent.height,
        capabilities.max_coded_extent.width,
        capabilities.max_coded_extent.height
    );

    // With RGB input the encoder converts, so the session needs its settings
    // and the input image is RGB; the DPB stays YUV either way.
    // `Encoder::new` has already checked the configuration itself.
    let rgb_session = match req.rgb_input {
        Some(_) => {
            let caps = req.rgb_caps.ok_or_else(|| {
                PixelForgeError::NoSuitableDevice(
                    "RGB input: the driver reported no conversion capabilities".to_string(),
                )
            })?;
            Some(caps.session_info(&config.color.description())?)
        }
        None => None,
    };

    // Pick input (SRC) and reference (DPB) formats.
    let preferred_src_format = get_video_format(config.chroma_format, config.bit_depth);
    let supported_src_formats = query_supported_video_formats(
        context,
        profile_info,
        vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR,
    )?;
    let supported_dpb_formats = query_supported_video_formats(
        context,
        profile_info,
        vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR,
    )?;
    if supported_src_formats.is_empty() {
        return Err(PixelForgeError::NoSuitableDevice(
            "No supported Vulkan Video SRC formats for this profile".to_string(),
        ));
    }
    if supported_dpb_formats.is_empty() {
        return Err(PixelForgeError::NoSuitableDevice(
            "No supported Vulkan Video DPB formats for this profile".to_string(),
        ));
    }
    let picture_format = req
        .rgb_input
        .map_or(preferred_src_format, |format| format.vk_format());
    if !supported_src_formats
        .iter()
        .any(|f| f.format == picture_format)
    {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "Input format {:?} is not supported for VIDEO_ENCODE_SRC_KHR. Supported: {:?}",
            picture_format, supported_src_formats
        )));
    }
    let reference_picture_format = supported_dpb_formats
        .iter()
        .map(|f| f.format)
        .find(|f| *f == preferred_src_format)
        .unwrap_or(supported_dpb_formats[0].format);

    // Negotiate the reference window and the references each frame uses.
    //
    // The window is how many reconstructed frames stay in the DPB, which is
    // what reference frame invalidation can recover from. Each frame predicts
    // from only the newest `active` of them, so a device that predicts from
    // one or two references still keeps older frames to fall back on. This is
    // the model NVENC documents for `NvEncInvalidateRefFrames`.
    let max_dpb_slots_supported = capabilities.max_dpb_slots as usize;
    let max_active_supported = capabilities.max_active_reference_pictures as usize;
    if max_dpb_slots_supported < 2 {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "Device reports max_dpb_slots={} for this profile; need at least 2",
            max_dpb_slots_supported
        )));
    }
    // At least 1: `max_dpb_slots_supported` is at least 2, and every codec's
    // window cap and `MAX_DPB_SLOTS` are larger.
    let gop = GopPlanner::new(config.gop_size, config.b_frames, config.b_frame_references);
    // The B-frames of a pyramid that are references are held on top of the
    // window, which is the P-frames.
    let b_reference_count = gop.b_reference_count();
    let level_dpb_limit = req
        .max_dpb_pictures
        .map_or(usize::MAX, |limit| limit(aligned_width, aligned_height));
    if config.acknowledged_references && config.b_frames > 0 {
        return Err(PixelForgeError::InvalidInput(
            "acknowledged references do not work with B-frames".to_string(),
        ));
    }
    // The candidate and the anchor are held on top of the window.
    let acknowledged_slots = if config.acknowledged_references {
        ACKNOWLEDGED_SLOTS
    } else {
        0
    };
    let window_limit = req
        .max_reference_window
        .min(max_dpb_slots_supported - 1)
        .min(level_dpb_limit.saturating_sub(1))
        .min(MAX_DPB_SLOTS - 1)
        .saturating_sub(b_reference_count + acknowledged_slots)
        .max(1);
    let mut reference_window = (config.max_reference_frames as usize).clamp(1, window_limit);
    // A B-frame predicts from a reference on each side, so both have to stay.
    if config.b_frames > 0 && reference_window < 2 {
        if window_limit < 2 {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "B-frames need a reference window of 2, and the device allows {window_limit} \
                 with {b_reference_count} B-frame references"
            )));
        }
        tracing::info!("B-frames: reference window raised from {reference_window} to 2");
        reference_window = 2;
    }
    let mut max_active_reference_pictures = reference_window
        .min(max_active_supported)
        .min(req.max_frame_references)
        .min(
            config
                .active_reference_frames
                .map_or(usize::MAX, |n| n as usize),
        );
    // `PIXELFORGE_MAX_ACTIVE_REFERENCES=1` predicts from fewer references than
    // the device allows, to reproduce a device with tighter limits.
    if let Some(cap) = std::env::var("PIXELFORGE_MAX_ACTIVE_REFERENCES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        max_active_reference_pictures = max_active_reference_pictures.min(cap);
    }
    if max_active_reference_pictures < 1 && max_active_supported >= 1 {
        max_active_reference_pictures = 1;
    }
    // A B-frame uses a reference on each side, whatever a P-frame uses. The
    // B-frame support check has made sure that the device allows two.
    let session_active_references = if config.b_frames > 0 {
        max_active_reference_pictures.max(2)
    } else {
        max_active_reference_pictures
    };
    // The window, the B-frame references, and a slot for the reconstructed
    // frame. A B-frame that is not a reference takes that slot too and
    // leaves it free again.
    let dpb_slot_count = reference_window + b_reference_count + acknowledged_slots + 1;
    if acknowledged_slots > 0
        && dpb_slot_count
            > max_dpb_slots_supported
                .min(MAX_DPB_SLOTS)
                .min(level_dpb_limit)
    {
        return Err(PixelForgeError::NoSuitableDevice(format!(
            "acknowledged references need {dpb_slot_count} DPB slots, and the device allows \
             {max_dpb_slots_supported}"
        )));
    }
    tracing::debug!(
        "Reference window {reference_window}, {max_active_reference_pictures} used per frame \
         (device: {max_dpb_slots_supported} DPB slots, {max_active_supported} active, \
         {} per frame)",
        req.max_frame_references
    );

    let encode_queue_family = context.video_encode_queue_family().ok_or_else(|| {
        PixelForgeError::NoSuitableDevice("No video encode queue family available".to_string())
    })?;

    // Use the driver-reported std header version for this profile.
    let std_header_version = capabilities.std_header_version;
    let mut rgb_session_info = rgb_session.unwrap_or_default();
    let mut session_create_info = vk::VideoSessionCreateInfoKHR::default()
        .queue_family_index(encode_queue_family)
        .flags(vk::VideoSessionCreateFlagsKHR::empty())
        .video_profile(profile_info)
        .picture_format(picture_format)
        .max_coded_extent(vk::Extent2D {
            width: aligned_width,
            height: aligned_height,
        })
        .reference_picture_format(reference_picture_format)
        .max_dpb_slots(dpb_slot_count as u32)
        .max_active_reference_pictures(session_active_references as u32)
        .std_header_version(&std_header_version);
    if rgb_session.is_some() {
        session_create_info = session_create_info.push(&mut rgb_session_info);
    }

    let mut session = vk::VideoSessionKHR::null();
    let result = unsafe {
        (video_queue_fn.fp().create_video_session_khr)(
            context.device().handle(),
            &session_create_info,
            std::ptr::null(),
            &mut session,
        )
    };
    if result != vk::Result::SUCCESS {
        return Err(PixelForgeError::vulkan("vkCreateVideoSessionKHR", result));
    }
    let session_memory = allocate_session_memory(context, session, &video_queue_fn)?;

    // Use a layered DPB only when allowed and the driver lacks separate
    // reference images (AMD RADV).
    let supports_separate_dpb = capabilities
        .flags
        .contains(vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES);
    let use_layered_dpb = req.allow_layered_dpb && !supports_separate_dpb;
    if use_layered_dpb {
        tracing::info!("Using layered DPB (driver does not support separate reference images)");
    }

    let (dpb_images, dpb_image_memories, dpb_image_views) = create_dpb_images(
        context,
        aligned_width,
        aligned_height,
        reference_picture_format,
        dpb_slot_count,
        profile_info,
        use_layered_dpb,
    )?;

    let upload_queue_family = context.transfer_queue_family();
    let cmd = create_command_resources(context, encode_queue_family, upload_queue_family)?;

    // Each encode writes the whole buffer as its destination range, which has
    // to be a multiple of the device's alignment. A size from the frame's
    // pixel count often is not (2736x1260).
    let size_alignment = (capabilities.min_bitstream_buffer_size_alignment as usize).max(1);
    let bitstream_buffer_size = req.bitstream_buffer_size.next_multiple_of(size_alignment);

    let pipeline = EncodePipeline::new(&PipelineConfig {
        context,
        aligned_width,
        aligned_height,
        picture_format,
        rgb_input: req.rgb_input.is_some(),
        chroma_format: config.chroma_format,
        bit_depth: config.bit_depth,
        bitstream_buffer_size,
        profile_info,
        command_pool: cmd.command_pool,
        held_frames: config.b_frames as usize,
        upload_command_buffer: cmd.upload_command_buffer,
        upload_fence: cmd.upload_fence,
    })?;

    let upload_command_buffers = allocate_command_buffers(
        context,
        cmd.upload_command_pool,
        pipeline.slot_count() as u32,
    )?;

    let common = EncoderCommon {
        context: context.clone(),
        config: config.clone(),
        header_frame_rate: config.frame_rate,
        video_queue_fn,
        video_encode_fn,
        session,
        session_params: vk::VideoSessionParametersKHR::null(),
        session_memory,
        aligned_width,
        aligned_height,
        pipeline,
        gop,
        input_frame_num: 0,
        encode_frame_num: 0,
        recovery_pending: false,
        dpb_images,
        dpb_image_memories,
        dpb_image_views,
        dpb_slot_count,
        dpb_slot_active: vec![false; dpb_slot_count],
        use_layered_dpb,
        current_dpb_slot: 0,
        command_pool: cmd.command_pool,
        upload_command_pool: cmd.upload_command_pool,
        upload_fence: cmd.upload_fence,
        upload_command_buffers,
        upload_timeline: TimelineChain::new(context)?,
        pending_waits: Vec::new(),
        pending_signals: Vec::new(),
        source: SourceBinding::default(),
        delivery: Delivery::Packet,
        encode_point: None,
        hidden_frames: Vec::new(),
        profile: req.profile,
        rgb_input: req.rgb_input,
        rate_control_state: None,
    };

    Ok(CommonInit {
        common,
        reference_window: reference_window as u32,
        active_reference_count: max_active_reference_pictures as u32,
        session_active_references: session_active_references as u32,
        acknowledgements: config.acknowledged_references.then(|| {
            Acknowledgements::new(
                config.frame_rate.numerator as f64 / config.frame_rate.denominator.max(1) as f64,
                req.max_reference_age,
            )
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b_frame(is_reference: bool, pyramid_level: u8) -> FramePlan {
        FramePlan {
            gop: GopPosition {
                frame_type: GopFrameType::B,
                pic_order_cnt: 2,
                is_reference,
                pyramid_level,
            },
            display_order: 1,
            encode_index: 2,
            reorder_delay: 1,
            hidden: false,
        }
    }

    #[test]
    fn b_frame_qp_offset_grows_with_the_level() {
        // A flat group, and a pyramid of 3, as before levels counted.
        assert_eq!(b_frame_qp_offset(&b_frame(false, 1), 2), 2);
        assert_eq!(b_frame_qp_offset(&b_frame(true, 1), 2), 1);
        assert_eq!(b_frame_qp_offset(&b_frame(false, 2), 2), 2);
        // A pyramid of 7: one more for each level.
        assert_eq!(b_frame_qp_offset(&b_frame(true, 2), 2), 2);
        assert_eq!(b_frame_qp_offset(&b_frame(false, 3), 2), 3);
        // AV1 steps by 4.
        assert_eq!(b_frame_qp_offset(&b_frame(false, 3), 8), 12);
    }
}
