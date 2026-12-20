use super::{H264, MB_SIZE, ReferenceInfo, level};

use crate::converter::RgbFormat;
use crate::encoder::EncodeConfig;
use crate::encoder::codec::{
    CodecEncoder, CommonInitRequest, build_encoder_common, check_quality_level, query_video_caps,
};
use crate::encoder::profile::EncodeProfile;
use crate::encoder::profile::h264_profile_idc;
use crate::encoder::references::ReferenceSet;
use crate::encoder::resources::MIN_BITSTREAM_BUFFER_SIZE;
use crate::encoder::rgb::RgbConversionCaps;
use crate::error::Result;
use crate::vulkan::VideoContext;
use ash::vk;
use ash::vk::TaggedStructure;
use tracing::{debug, info};

impl H264 {
    /// Create a new H.264 encoder.
    pub(crate) fn create(
        context: VideoContext,
        config: EncodeConfig,
        rgb_input: Option<RgbFormat>,
    ) -> Result<CodecEncoder<Self>> {
        info!(
            "Creating H.264 encoder: {}x{}, chroma_format={:?}",
            config.dimensions.width, config.dimensions.height, config.chroma_format
        );

        // Select the profile based on chroma subsampling.
        let profile_idc = h264_profile_idc(config.chroma_format);

        let profile = EncodeProfile::new(&config, rgb_input.is_some())?;
        let profile_info = profile.info();

        // Query device capabilities with the H.264-specific capability struct
        // chained in (required by the driver).
        let mut h264_caps = vk::VideoEncodeH264CapabilitiesKHR::default();
        let mut encode_caps = vk::VideoEncodeCapabilitiesKHR::default();
        let mut capabilities = vk::VideoCapabilitiesKHR::default()
            .push(&mut encode_caps)
            .push(&mut h264_caps);
        let mut rgb_caps = vk::VideoEncodeRgbConversionCapabilitiesVALVE::default();
        if rgb_input.is_some() {
            capabilities = capabilities.push(&mut rgb_caps);
        }
        let caps = query_video_caps(&context, profile_info, &mut capabilities)?;
        check_quality_level(&config, encode_caps.max_quality_levels)?;
        let rgb_caps = rgb_input.map(|_| RgbConversionCaps::from(&rgb_caps));

        // The driver's preferred entropy mode is H.264-specific (some require
        // CAVLC for High 4:4:4 Predictive). Only after the capability query,
        // which fails for an unsupported profile: a quality level query for one
        // is invalid (VUID-VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR-pVideoProfile-08259).
        let preferred_entropy_cabac =
            query_preferred_entropy_cabac(&context, profile_info, config.quality_level);

        // Scale the bitstream buffer by resolution so a single frame can't overflow (matches AV1).
        let bitstream_buffer_size = MIN_BITSTREAM_BUFFER_SIZE
            .max(config.dimensions.width as usize * config.dimensions.height as usize);

        // A larger DPB raises the level (see `level_idc`), up to
        // `dpb_level_cap`. The DPB holds what that level allows, so a window
        // of references cannot make the stream break its level, or raise it
        // to a level that decoders do not take.
        let max_level_idc = h264_caps.max_level_idc;
        let max_dpb_pictures = |width: u32, height: u32| {
            let cap = level::dpb_level_cap(&config, profile_idc, width, height, max_level_idc);
            // `max_dec_frame_buffering` leaves out the frame being decoded,
            // which takes a DPB slot of its own here.
            level::max_dpb_frames(width / MB_SIZE, height / MB_SIZE, cap) as usize + 1
        };

        let init = build_encoder_common(CommonInitRequest {
            context: &context,
            config: &config,
            profile,
            rgb_input,
            caps: &caps,
            align_unit: MB_SIZE,
            max_reference_window: 32,
            // `frame_num` counts reference frames modulo 256 (65536 with
            // acknowledged references), and a marking operation names a
            // reference by its distance in it.
            max_reference_age: 240,
            max_dpb_pictures: Some(&max_dpb_pictures),
            max_frame_references: h264_caps.max_p_picture_l0_reference_count as usize,
            bitstream_buffer_size,
            allow_layered_dpb: true,
            rgb_caps,
            b_frame_support: crate::encoder::bframes::h264_support(
                context.device_properties().vendor_id,
                &h264_caps,
                caps.max_active_reference_pictures,
            ),
        })?;
        let reference_window = init.reference_window;
        let active_reference_count = init.active_reference_count;
        let b_l0_reference_count = (init.session_active_references.saturating_sub(1))
            .min(h264_caps.max_b_picture_l0_reference_count);
        let common = init.common;

        let codec = H264 {
            frame_num_syntax: 0,
            idr_pic_id: 0,
            references: ReferenceSet::new(reference_window)
                .with_acknowledgements(init.acknowledgements),
            reference_window,
            active_reference_count,
            b_l0_reference_count,
            pending_marking: Vec::new(),
            long_term: [None; 2],
            profile_idc,
            preferred_entropy_cabac,
            max_level_idc,
        };

        let mut encoder = CodecEncoder { common, codec };
        let color_desc = config.color.description();
        encoder.common.session_params = encoder
            .codec
            .build_session_params(&encoder.common, &color_desc)?;

        info!("H.264 encoder created successfully");
        Ok(encoder)
    }

    /// Profile IDC (used when rebuilding parameter sets).
    pub(super) fn profile_idc(&self) -> u32 {
        self.profile_idc
    }

    /// Preferred entropy coding mode (CABAC if true, CAVLC otherwise).
    pub(super) fn preferred_entropy_cabac(&self) -> bool {
        self.preferred_entropy_cabac
    }

    /// How many of the newest references one frame predicts from.
    pub(super) fn active_reference_count(&self) -> u32 {
        self.active_reference_count
    }

    /// How many references stay in the DPB.
    pub(super) fn reference_window(&self) -> u32 {
        self.reference_window
    }

    /// The references this frame predicts from: the newest held ones.
    pub(super) fn used_references(&self) -> &[ReferenceInfo] {
        self.references.newest(self.active_reference_count as usize)
    }
}

/// Query the driver's preferred H.264 entropy coding mode for `quality_level`.
/// Defaults to CABAC if the query is unsupported.
fn query_preferred_entropy_cabac(
    context: &VideoContext,
    profile_info: &vk::VideoProfileInfoKHR,
    quality_level: u32,
) -> bool {
    let video_encode_instance =
        ash::khr::video_encode_queue::Instance::load(context.entry(), context.instance());
    let mut h264_quality_level_properties = vk::VideoEncodeH264QualityLevelPropertiesKHR::default();
    let mut quality_level_properties = vk::VideoEncodeQualityLevelPropertiesKHR::default()
        .push(&mut h264_quality_level_properties);
    let quality_level_info = vk::PhysicalDeviceVideoEncodeQualityLevelInfoKHR::default()
        .video_profile(profile_info)
        .quality_level(quality_level);
    let result = unsafe {
        (video_encode_instance
            .fp()
            .get_physical_device_video_encode_quality_level_properties_khr)(
            context.physical_device(),
            &quality_level_info,
            &mut quality_level_properties,
        )
    };
    if result == vk::Result::SUCCESS {
        debug!(
            "H.264 quality level {quality_level}: preferredStdEntropyCodingModeFlag={}",
            h264_quality_level_properties.preferred_std_entropy_coding_mode_flag
        );
        h264_quality_level_properties.preferred_std_entropy_coding_mode_flag != 0
    } else {
        debug!("Quality level query failed ({result:?}); defaulting to CABAC");
        true
    }
}
