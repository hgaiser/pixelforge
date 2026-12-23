//! The AV1 level a stream needs (Annex A, Table A.3).

use ash::vk::native::{
    StdVideoAV1Level, StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_2_0 as L2_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_2_1 as L2_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_3_0 as L3_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_3_1 as L3_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_4_0 as L4_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_4_1 as L4_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_0 as L5_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1 as L5_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_2 as L5_2,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_3 as L5_3,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_0 as L6_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_1 as L6_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_2 as L6_2,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_3 as L6_3,
};

/// What a level allows (AV1 Annex A.3).
struct Limits {
    level: StdVideoAV1Level,
    /// `MaxPicSize`: luma samples per picture.
    max_pic_size: u64,
    /// `MaxHSize`: horizontal picture size in luma samples.
    max_h_size: u32,
    /// `MaxVSize`: vertical picture size in luma samples.
    max_v_size: u32,
    /// `MaxDisplayRate`: luma samples displayed per second.
    max_display_rate: u64,
}

const fn limits(
    level: StdVideoAV1Level,
    max_pic_size: u64,
    max_h_size: u32,
    max_v_size: u32,
    max_display_rate: u64,
) -> Limits {
    Limits {
        level,
        max_pic_size,
        max_h_size,
        max_v_size,
        max_display_rate,
    }
}

const LEVELS: [Limits; 14] = [
    limits(L2_0, 147_456, 2_048, 1_152, 4_423_680),
    limits(L2_1, 278_784, 2_816, 1_584, 8_363_520),
    limits(L3_0, 665_856, 4_352, 2_448, 19_975_680),
    limits(L3_1, 1_065_024, 5_504, 3_096, 31_950_720),
    limits(L4_0, 2_359_296, 6_144, 3_456, 70_778_880),
    limits(L4_1, 2_359_296, 6_144, 3_456, 141_557_760),
    limits(L5_0, 8_912_896, 8_192, 4_352, 267_386_880),
    limits(L5_1, 8_912_896, 8_192, 4_352, 534_773_760),
    limits(L5_2, 8_912_896, 8_192, 4_352, 1_069_547_520),
    limits(L5_3, 8_912_896, 8_192, 4_352, 1_069_547_520),
    limits(L6_0, 35_651_584, 16_384, 8_704, 1_069_547_520),
    limits(L6_1, 35_651_584, 16_384, 8_704, 2_139_095_040),
    limits(L6_2, 35_651_584, 16_384, 8_704, 4_278_190_080),
    limits(L6_3, 35_651_584, 16_384, 8_704, 4_278_190_080),
];

/// Level 3.1, the lowest level the encoder writes. It was the only level the
/// encoder wrote before, and every stream that fits it keeps it.
pub(super) const LOWEST: StdVideoAV1Level = L3_1;

/// What a stream needs from its level.
pub(super) struct Needs {
    /// The coded width in luma samples.
    pub width: u32,
    /// The coded height in luma samples.
    pub height: u32,
    /// Frames per second, rounded up.
    pub frame_rate: u32,
}

/// The lowest level from [`LOWEST`] that allows the picture size and the
/// display rate of `needs`, and at most `max_level`.
///
/// The bitrate does not raise the level. Streams for low latency often go over
/// the Main tier bitrate of their level, decoders check the picture size and
/// frame rate limits rather than the bitrate, and raising the level past what
/// the picture needs risks rejection by decoders.
pub(super) fn level_for(needs: &Needs, max_level: StdVideoAV1Level) -> StdVideoAV1Level {
    let pic_size = u64::from(needs.width) * u64::from(needs.height);
    let display_rate = pic_size.saturating_mul(u64::from(needs.frame_rate));
    let fits = |limits: &Limits| {
        pic_size <= limits.max_pic_size
            && needs.width <= limits.max_h_size
            && needs.height <= limits.max_v_size
            && display_rate <= limits.max_display_rate
    };
    let needed = LEVELS
        .iter()
        .filter(|limits| limits.level >= LOWEST)
        .find(|limits| fits(limits))
        .map_or(LEVELS[LEVELS.len() - 1].level, |limits| limits.level);
    if needed > max_level {
        tracing::warn!(
            "AV1: the stream needs level {needed} (as StdVideoAV1Level), and the device \
             encodes up to {max_level}, so the stream says that"
        );
        return max_level;
    }
    needed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(width: u32, height: u32, frame_rate: u32) -> StdVideoAV1Level {
        level_for(
            &Needs {
                width,
                height,
                frame_rate,
            },
            L6_3,
        )
    }

    #[test]
    fn small_streams_keep_level_3_1() {
        assert_eq!(level(320, 240, 30), L3_1);
        assert_eq!(level(1280, 720, 30), L3_1);
    }

    #[test]
    fn size_and_rate_need_their_levels() {
        assert_eq!(level(1280, 720, 60), L4_0);
        assert_eq!(level(1920, 1080, 30), L4_0);
        assert_eq!(level(1920, 1080, 60), L4_1);
        assert_eq!(level(1920, 1200, 60), L4_1);
        assert_eq!(level(1920, 1080, 120), L5_0);
        assert_eq!(level(3840, 2160, 60), L5_1);
        assert_eq!(level(3840, 2160, 120), L5_2);
        assert_eq!(level(7680, 4320, 30), L6_0);
        assert_eq!(level(7680, 4320, 60), L6_1);
    }

    #[test]
    fn wide_picture_respects_max_h_size() {
        assert_eq!(level(6400, 100, 30), L5_0);
    }

    #[test]
    fn the_device_caps_the_level() {
        let needs = Needs {
            width: 3840,
            height: 2160,
            frame_rate: 60,
        };
        assert_eq!(level_for(&needs, L5_0), L5_0);
    }

    #[test]
    fn too_much_for_any_level_is_the_highest() {
        assert_eq!(level(16384, 16384, 30), L6_3);
    }
}
