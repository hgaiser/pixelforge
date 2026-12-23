//! `supports_encode_format` must agree with what an encoder can actually be
//! created for. Needs a video-encode capable GPU, so the tests are ignored by default.

#[allow(dead_code)]
mod common;

use pixelforge::{BitDepth, ChromaFormat, Codec, EncodeConfig, Encoder, VideoContextBuilder};

fn config(codec: Codec, chroma_format: ChromaFormat, bit_depth: BitDepth) -> EncodeConfig {
    match codec {
        Codec::H264 => EncodeConfig::h264(1280, 720),
        Codec::H265 => EncodeConfig::h265(1280, 720),
        Codec::AV1 => EncodeConfig::av1(1280, 720),
    }
    .with_chroma_format(chroma_format)
    .with_bit_depth(bit_depth)
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn query_matches_encoder_creation() {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-test")
        .build()
        .expect("no Vulkan video device");

    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        for chroma_format in [ChromaFormat::Yuv420, ChromaFormat::Yuv444] {
            for bit_depth in [BitDepth::Eight, BitDepth::Ten] {
                let supported = context.supports_encode_format(codec, chroma_format, bit_depth);
                let created =
                    Encoder::new(context.clone(), config(codec, chroma_format, bit_depth)).is_ok();
                eprintln!(
                    "{codec:?} {chroma_format:?} {bit_depth:?}: query={supported} encoder={created}"
                );
                assert_eq!(
                    supported, created,
                    "{codec:?} {chroma_format:?} {bit_depth:?}: query and encoder creation disagree"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn size_query_matches_encoder_creation() {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-test")
        .build()
        .expect("no Vulkan video device");
    let (chroma, depth) = (ChromaFormat::Yuv420, BitDepth::Eight);
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        if !context.supports_encode(codec) {
            assert!(!context.supports_encode_size(codec, chroma, depth, 1280, 720));
            continue;
        }
        assert!(context.supports_encode_size(codec, chroma, depth, 1280, 720));
        // The largest height: the encoder takes it, and not one block more.
        let fits = |height| context.supports_encode_size(codec, chroma, depth, 1280, height);
        let largest = (1..=1024).map(|n| n * 64).rfind(|&height| fits(height));
        let largest = largest.expect("some height fits");
        eprintln!("{codec:?}: up to {largest} lines");
        for (height, works) in [(largest, true), (largest + 64, false)] {
            let mut config = config(codec, chroma, depth);
            config.dimensions.height = height;
            let created = Encoder::new(context.clone(), config);
            assert_eq!(
                created.is_ok(),
                works,
                "{codec:?} {height}: {:?}",
                created.err()
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn eight_bit_420_matches_supports_encode() {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-test")
        .build()
        .expect("no Vulkan video device");
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        assert_eq!(
            context.supports_encode_format(codec, ChromaFormat::Yuv420, BitDepth::Eight),
            context.supports_encode(codec),
            "{codec:?}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn unsupported_codec_or_format_is_false() {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-test")
        .build()
        .expect("no Vulkan video device");
    // The encoder has no 4:2:2 H.265 profile.
    assert!(!context.supports_encode_format(Codec::H265, ChromaFormat::Yuv422, BitDepth::Eight));
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        if !context.supports_encode(codec) {
            assert!(!context.supports_encode_format(codec, ChromaFormat::Yuv420, BitDepth::Eight));
        }
    }
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn quality_levels_match_encoder_creation() {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-test")
        .build()
        .expect("no Vulkan video device");

    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        let levels = context.encode_quality_levels(codec, ChromaFormat::Yuv420, BitDepth::Eight);
        eprintln!("{codec:?}: {levels} quality levels");
        if !context.supports_encode(codec) {
            assert_eq!(levels, 0, "{codec:?}: no encode, but quality levels");
            continue;
        }
        assert!(levels > 0, "{codec:?}: encode, but no quality levels");
        let at = |level| {
            Encoder::new(
                context.clone(),
                config(codec, ChromaFormat::Yuv420, BitDepth::Eight).with_quality_level(level),
            )
        };
        assert!(
            at(levels - 1).is_ok(),
            "{codec:?}: the top level {} fails",
            levels - 1
        );
        assert!(at(levels).is_err(), "{codec:?}: level {levels} is accepted");
    }
}
