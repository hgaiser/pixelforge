//! H.264 parameter-set generation: SPS/PPS construction and header retrieval.

use super::{H264, level};

use crate::encoder::codec::EncoderCommon;
use crate::encoder::references::ACKNOWLEDGED_SLOTS;
use crate::encoder::resources::get_encoded_session_params;
use crate::encoder::{BitDepth, ChromaFormat, ColorDescription, EncodeConfig};
use crate::error::{PixelForgeError, Result};
use ash::vk;
use ash::vk::TaggedStructure;
use ash::vk::native::StdVideoH264LevelIdc;
use std::ptr;

impl H264 {
    /// Build SPS/PPS and create Vulkan video session parameters.
    ///
    /// Used both at init and by `set_color`; a single implementation
    /// keeps the parameter sets bit-for-bit consistent.
    pub(super) fn build_session_params(
        &self,
        common: &EncoderCommon,
        desc: &ColorDescription,
    ) -> Result<vk::VideoSessionParametersKHR> {
        // The headers keep the frame rate the session was made with, also
        // after `Encoder::set_frame_rate`.
        let config = &EncodeConfig {
            frame_rate: common.header_frame_rate,
            ..common.config.clone()
        };
        let width = config.dimensions.width;
        let height = config.dimensions.height;

        let pic_width_in_mbs = common.aligned_width / 16;
        let pic_height_in_map_units = common.aligned_height / 16;

        // Crop units depend on chroma subsampling (frame_mbs_only_flag=1).
        let (crop_unit_x, crop_unit_y) = match config.chroma_format {
            ChromaFormat::Yuv420 => (2u32, 2u32),
            ChromaFormat::Yuv444 => (1u32, 1u32),
            _ => {
                return Err(PixelForgeError::InvalidInput(format!(
                    "Unsupported pixel format for H.264: {:?}",
                    config.chroma_format
                )));
            }
        };

        let coded_width = pic_width_in_mbs * 16;
        let coded_height = pic_height_in_map_units * 16;
        let frame_crop_right = coded_width.saturating_sub(width) / crop_unit_x;
        let frame_crop_bottom = coded_height.saturating_sub(height) / crop_unit_y;

        let mut sps_flags: ash::vk::native::StdVideoH264SpsFlags = unsafe { std::mem::zeroed() };
        sps_flags.set_constraint_set3_flag(0);
        sps_flags.set_direct_8x8_inference_flag(1);
        sps_flags.set_frame_mbs_only_flag(1);
        if frame_crop_right > 0 || frame_crop_bottom > 0 {
            sps_flags.set_frame_cropping_flag(1);
        }
        sps_flags.set_vui_parameters_present_flag(1);

        let chroma_format_idc = match config.chroma_format {
            ChromaFormat::Yuv420 => {
                ash::vk::native::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420
            }
            ChromaFormat::Yuv444 => {
                ash::vk::native::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_444
            }
            _ => unreachable!("Pixel format validated above"),
        };

        let (bit_depth_luma_minus8, bit_depth_chroma_minus8) = match config.bit_depth {
            BitDepth::Eight => (0u8, 0u8),
            BitDepth::Ten => (2u8, 2u8),
        };

        let max_active = self.active_reference_count() as u8;
        // The decoder's sliding window holds as many frames as the encoder
        // keeps, so older ones survive for reference frame invalidation.
        // The candidate and the anchor of acknowledged references are held
        // on top of the window.
        let acknowledged = if self.references.holds_acknowledged() {
            ACKNOWLEDGED_SLOTS as u8
        } else {
            0
        };
        let window =
            self.reference_window() as u8 + common.gop.b_reference_count() as u8 + acknowledged;
        // With B-frames a decoder has to hold frames back to show them in
        // order, and the POC no longer follows from the decode order.
        let reorder_delay = common.gop.reorder_delay() as u8;
        // The DPB holds the references, and one frame more than the reorder
        // delay: a frame that is not a reference waits there to be shown
        // only while that many frames shown after it are held.
        let dpb_frames = window.max(reorder_delay + 1);
        let level_idc = self.level_idc(common, dpb_frames);
        let pic_order_cnt_type = if config.b_frames > 0 {
            ash::vk::native::StdVideoH264PocType_STD_VIDEO_H264_POC_TYPE_0
        } else {
            ash::vk::native::StdVideoH264PocType_STD_VIDEO_H264_POC_TYPE_2
        };

        let mut vui_flags: ash::vk::native::StdVideoH264SpsVuiFlags = unsafe { std::mem::zeroed() };
        vui_flags.set_aspect_ratio_info_present_flag(1);
        vui_flags.set_video_signal_type_present_flag(1);
        vui_flags.set_video_full_range_flag(if desc.full_range { 1 } else { 0 });
        vui_flags.set_color_description_present_flag(1);
        // 4:2:0 chroma sits on the left luma sample, midway between the two
        // rows (chroma_sample_loc_type 0), and the stream says so.
        vui_flags
            .set_chroma_loc_info_present_flag(
                matches!(config.chroma_format, ChromaFormat::Yuv420) as u32
            );
        // Avoid HRD with zeroed bitrates (device loss on some drivers).
        vui_flags.set_nal_hrd_parameters_present_flag(0);
        vui_flags.set_timing_info_present_flag(1);
        vui_flags.set_bitstream_restriction_flag(1);

        let vui = ash::vk::native::StdVideoH264SequenceParameterSetVui {
            flags: vui_flags,
            aspect_ratio_idc:
                ash::vk::native::StdVideoH264AspectRatioIdc_STD_VIDEO_H264_ASPECT_RATIO_IDC_SQUARE,
            sar_width: 0,
            sar_height: 0,
            video_format: 5,
            colour_primaries: desc.color_primaries,
            transfer_characteristics: desc.transfer_characteristics,
            matrix_coefficients: desc.matrix_coefficients,
            // H.264 §E.2.1: frame rate = time_scale / (2 * num_units_in_tick).
            num_units_in_tick: config.frame_rate.denominator.max(1),
            time_scale: config.frame_rate.numerator.max(1).saturating_mul(2),
            max_num_reorder_frames: reorder_delay,
            max_dec_frame_buffering: dpb_frames,
            chroma_sample_loc_type_top_field: 0,
            chroma_sample_loc_type_bottom_field: 0,
            reserved1: 0,
            pHrdParameters: ptr::null(),
        };

        let sps = ash::vk::native::StdVideoH264SequenceParameterSet {
            flags: sps_flags,
            profile_idc: self.profile_idc(),
            level_idc,
            chroma_format_idc,
            seq_parameter_set_id: 0,
            bit_depth_luma_minus8,
            bit_depth_chroma_minus8,
            log2_max_frame_num_minus4: (self.log2_max_frame_num() - 4) as u8,
            pic_order_cnt_type,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            log2_max_pic_order_cnt_lsb_minus4: 4,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            max_num_ref_frames: window,
            reserved1: 0,
            pic_width_in_mbs_minus1: pic_width_in_mbs - 1,
            pic_height_in_map_units_minus1: pic_height_in_map_units - 1,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: frame_crop_right,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: frame_crop_bottom,
            reserved2: 0,
            pOffsetForRefFrame: ptr::null(),
            pScalingLists: ptr::null(),
            pSequenceParameterSetVui: &vui,
        };

        let mut pps_flags: ash::vk::native::StdVideoH264PpsFlags = unsafe { std::mem::zeroed() };
        // Enable 8x8 transform for High profile and above.
        let transform_8x8 = self.profile_idc()
            >= ash::vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH;
        pps_flags.set_transform_8x8_mode_flag(transform_8x8 as u32);
        pps_flags.set_entropy_coding_mode_flag(self.preferred_entropy_cabac() as u32);
        pps_flags.set_deblocking_filter_control_present_flag(1);

        // vk_video_samples sets chroma QP offsets to 6 for 4:4:4 (driver compat).
        let (chroma_qp_index_offset, second_chroma_qp_index_offset) = match config.chroma_format {
            ChromaFormat::Yuv444 => (6i8, 6i8),
            _ => (0i8, 0i8),
        };

        let pps = ash::vk::native::StdVideoH264PictureParameterSet {
            flags: pps_flags,
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            num_ref_idx_l0_default_active_minus1: (max_active as i8 - 1).max(0) as u8,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_bipred_idc:
                ash::vk::native::StdVideoH264WeightedBipredIdc_STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_DEFAULT,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset,
            second_chroma_qp_index_offset,
            pScalingLists: ptr::null(),
        };

        let sps_array = [sps];
        let pps_array = [pps];

        let h264_add_info = vk::VideoEncodeH264SessionParametersAddInfoKHR::default()
            .std_sp_ss(&sps_array)
            .std_pp_ss(&pps_array);

        let mut h264_params_create_info =
            vk::VideoEncodeH264SessionParametersCreateInfoKHR::default()
                .max_std_sps_count(1)
                .max_std_pps_count(1)
                .parameters_add_info(&h264_add_info);

        // Chain quality level info (required by AMD RADV; matches FFmpeg).
        let mut quality_level_info = vk::VideoEncodeQualityLevelInfoKHR::default()
            .quality_level(common.config.quality_level);

        let params_create_info = vk::VideoSessionParametersCreateInfoKHR::default()
            .video_session(common.session)
            .push(&mut h264_params_create_info)
            .push(&mut quality_level_info);

        let mut session_params = vk::VideoSessionParametersKHR::null();
        let result = unsafe {
            (common
                .video_queue_fn
                .fp()
                .create_video_session_parameters_khr)(
                common.device().handle(),
                &params_create_info,
                ptr::null(),
                &mut session_params,
            )
        };
        if result != vk::Result::SUCCESS {
            return Err(PixelForgeError::vulkan(
                "vkCreateVideoSessionParametersKHR",
                result,
            ));
        }
        Ok(session_params)
    }

    /// The level of the stream: the lowest from level 4.1 that allows its
    /// size, frame rate, DPB of `dpb_frames` and peak bitrate, and at most
    /// the highest level the device has.
    fn level_idc(&self, common: &EncoderCommon, dpb_frames: u8) -> StdVideoH264LevelIdc {
        let needed = level::level_for(&level::Needs::of_stream(
            &common.config,
            self.profile_idc(),
            common.aligned_width,
            common.aligned_height,
            u32::from(dpb_frames),
        ));
        if needed > self.max_level_idc {
            tracing::warn!(
                "H.264: the stream needs level {needed} (as StdVideoH264LevelIdc), and the \
                 device encodes up to {}, so the stream says that",
                self.max_level_idc
            );
            return self.max_level_idc;
        }
        needed
    }

    /// Retrieve the encoded SPS/PPS NAL units to prepend to an IDR frame.
    pub(super) fn build_header(&self, common: &EncoderCommon) -> Result<Vec<u8>> {
        let mut h264_get_info = vk::VideoEncodeH264SessionParametersGetInfoKHR::default()
            .write_std_sps(true)
            .write_std_pps(true)
            .std_sps_id(0)
            .std_pps_id(0);
        let get_info = vk::VideoEncodeSessionParametersGetInfoKHR::default()
            .video_session_parameters(common.session_params)
            .push(&mut h264_get_info);
        let mut h264_feedback = vk::VideoEncodeH264SessionParametersFeedbackInfoKHR::default();
        let mut feedback =
            vk::VideoEncodeSessionParametersFeedbackInfoKHR::default().push(&mut h264_feedback);
        get_encoded_session_params(
            &common.context,
            &common.video_encode_fn,
            &get_info,
            &mut feedback,
        )
    }
}
