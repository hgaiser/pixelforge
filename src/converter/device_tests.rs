//! What the colour converter writes, checked against the same maths on the CPU.
//!
//! Colour bugs here do not look like failures. They look like a normal picture
//! that is slightly too dark, or the wrong shade. So rather than eyeball it,
//! these tests compute what each conversion should produce and compare.
//!
//! **Quantization.** The shader turns floating-point YUV into integer values.
//! If it truncates instead of rounding, every pixel comes out up to one step
//! too dark. Each sample is scored against both possibilities.
//!
//! **Conversion paths.** Which [`ColorSpec`] pair you pick decides which steps
//! the shader runs: an sRGB decode, a gamut conversion, a PQ encode, or none of
//! them. The same steps are redone on the CPU, picked from the source and
//! target rather than from the shader's branches, so a wrong branch shows up as
//! a large disagreement.
//!
//! Luma only, since chroma is filtered over neighbouring pixels and that filter would
//! muddy the comparison. The test frame is deliberately not grey: grey converts
//! to exact values and would hide the very errors being looked for.
//!
//! The last test checks the converter inside the encoder: an RGB source
//! converted by the shader must encode to the same stream as converting by
//! hand and encoding the result.
//!
//! These live in the crate, not in `tests/`, because the converter is not
//! public. Ignored by default: requires a Vulkan Video device. Run with
//! `cargo test --lib -- --ignored`.

use crate::test_source::{SrcImage, create_src_image, host_buffer, one_shot};

use super::{ColorConverter, ColorConverterConfig, ColorRange, ColorSpec, OutputFormat, RgbFormat};
use crate::encoder::input::SourceOwnership;
use crate::{
    BitDepth, Codec, ColorDescription, ConversionPreference, EncodeConfig, Encoder, Frame, Handoff,
    RateControl, RgbSource, Source, SourceImage, StreamColor, VideoContext, VideoContextBuilder,
};
use ash::vk;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;

/// Deterministic colours that are never grey, so every channel differs and the
/// luma lands between code values often enough to be worth measuring.
fn colour_at(x: u32, y: u32) -> [u8; 3] {
    [
        (x ^ y.wrapping_mul(37)) as u8,
        x.wrapping_mul(7).wrapping_add(y.wrapping_mul(11)) as u8,
        x.wrapping_mul(13).wrapping_add(y.wrapping_mul(3)) as u8,
    ]
}

fn make_frame_bgra() -> Vec<u8> {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let [r, g, b] = colour_at(x, y);
            data.extend_from_slice(&[b, g, r, 255]);
        }
    }
    data
}

// --- CPU model of each shader stage, same order, same constants. ---

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn bt709_to_bt2020(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    [
        0.6274 * r + 0.3293 * g + 0.0433 * b,
        0.0691 * r + 0.9195 * g + 0.0114 * b,
        0.0164 * r + 0.0880 * g + 0.8956 * b,
    ]
}

fn linear_to_pq(l: f32) -> f32 {
    // Computed in f64. This is the reference; the shader's own f32 rounding is
    // what the one-code-value tolerance covers.
    const M1: f64 = 0.1593017578125;
    const M2: f64 = 78.84375;
    const C1: f64 = 0.8359375;
    const C2: f64 = 18.8515625;
    const C3: f64 = 18.6875;
    let lm1 = (l.max(0.0) as f64).powf(M1);
    (((C1 + C2 * lm1) / (1.0 + C3 * lm1)).powf(M2)) as f32
}

fn pq_to_linear(n: f32) -> f32 {
    const M1: f64 = 0.1593017578125;
    const M2: f64 = 78.84375;
    const C1: f64 = 0.8359375;
    const C2: f64 = 18.8515625;
    const C3: f64 = 18.6875;
    let p = (n.max(0.0) as f64).powf(1.0 / M2);
    (((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)) as f32
}

/// BT.2100 HLG for a 1000 nit display: display light in nits to the signal,
/// through the inverse OOTF (system gamma 1.2) and the OETF.
fn nits_to_hlg(nits: [f32; 3]) -> [f32; 3] {
    let fd = nits.map(|n| (n as f64 / 1000.0).clamp(0.0, 1.0));
    let yd = 0.2627 * fd[0] + 0.6780 * fd[1] + 0.0593 * fd[2];
    let scale = if yd > 0.0 {
        yd.powf((1.0 - 1.2) / 1.2)
    } else {
        0.0
    };
    fd.map(|f| {
        let e = (f * scale).clamp(0.0, 1.0);
        let signal = if e <= 1.0 / 12.0 {
            (3.0 * e).sqrt()
        } else {
            0.17883277 * (12.0 * e - 0.28466892).ln() + 0.55991073
        };
        signal as f32
    })
}

/// Light in nits to an SDR signal whose white is 203 nits.
fn hdr_to_sdr(nits: [f32; 3], bt2020: bool) -> [f32; 3] {
    let [r, g, b] = nits;
    let nits = if bt2020 {
        [
            1.6605 * r - 0.5876 * g - 0.0728 * b,
            -0.1246 * r + 1.1329 * g - 0.0083 * b,
            -0.0182 * r - 0.1006 * g + 1.1187 * b,
        ]
    } else {
        nits
    };
    let nits = nits.map(|n| n.max(0.0));
    let peak = nits.iter().fold(0f32, |a, b| a.max(*b));
    let scale = if peak > 0.0 {
        tone_map(peak, 1000.0) / peak
    } else {
        0.0
    };
    nits.map(|n| {
        let l = n * scale / 203.0;
        if l <= 0.0031308 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    })
}

/// The BT.2390 EETF from a source that peaks at `source` nits to SDR white.
fn tone_map(nits: f32, source: f32) -> f32 {
    let pq = |nits: f32| linear_to_pq(nits / 10000.0);
    let e = (pq(nits) / pq(source)).min(1.0);
    let white = pq(203.0) / pq(source);
    let knee = 1.5 * white - 0.5;
    if e <= knee {
        return nits;
    }
    let t = (e - knee) / (1.0 - knee);
    let mapped = (2.0 * t.powi(3) - 3.0 * t.powi(2) + 1.0) * knee
        + (t.powi(3) - 2.0 * t.powi(2) + t) * (1.0 - knee)
        + (-2.0 * t.powi(3) + 3.0 * t.powi(2)) * white;
    pq_to_linear(mapped * pq(source)) * 10000.0
}

#[test]
fn tone_mapping_keeps_the_dark_and_brings_the_peak_to_white() {
    assert_eq!(tone_map(50.0, 1000.0), 50.0);
    assert!((tone_map(1000.0, 1000.0) - 203.0).abs() < 0.5);
    let mut last = 0.0;
    for nits in 1..=1000 {
        let mapped = tone_map(nits as f32, 1000.0);
        // The curve is flat at the peak, so leave room for rounding.
        assert!(mapped > last - 0.01, "{nits} nits: {mapped} after {last}");
        last = mapped;
    }
}

#[test]
fn the_hlg_model_meets_bt2408() {
    // HDR reference white sits at 75% of the signal, the display peak at 100%.
    let white = nits_to_hlg([203.0; 3]);
    assert!((white[0] - 0.75).abs() < 0.005, "{white:?}");
    assert!((nits_to_hlg([1000.0; 3])[0] - 1.0).abs() < 1e-4);
    assert_eq!(nits_to_hlg([0.0; 3]), [0.0; 3]);
}

/// The signal the shader should arrive at for this source and target, then its
/// luma, then its code value. Mirrors `read_rgb` and `rgb_to_yuv`.
fn expected_code(
    rgb: [u8; 3],
    source: ColorSpec,
    target: ColorSpec,
    ten_bit: bool,
    full: bool,
) -> f32 {
    let mut v = [
        rgb[0] as f32 / 255.0,
        rgb[1] as f32 / 255.0,
        rgb[2] as f32 / 255.0,
    ];
    if target == ColorSpec::Bt2020Pq && source != ColorSpec::Bt2020Pq {
        if matches!(source, ColorSpec::Srgb) {
            v = [
                srgb_to_linear(v[0]),
                srgb_to_linear(v[1]),
                srgb_to_linear(v[2]),
            ];
        }
        if !matches!(source, ColorSpec::Bt2020Linear) {
            v = bt709_to_bt2020(v);
        }
        let nits = source.reference_white_nits().unwrap();
        v = [
            linear_to_pq(v[0] * (nits / 10000.0)),
            linear_to_pq(v[1] * (nits / 10000.0)),
            linear_to_pq(v[2] * (nits / 10000.0)),
        ];
    }
    if target == ColorSpec::Bt2020Hlg {
        let nits = if source == ColorSpec::Bt2020Pq {
            v.map(|n| pq_to_linear(n) * 10000.0)
        } else {
            if matches!(source, ColorSpec::Srgb) {
                v = v.map(srgb_to_linear);
            }
            if !matches!(source, ColorSpec::Bt2020Linear) {
                v = bt709_to_bt2020(v);
            }
            let white = source.reference_white_nits().unwrap();
            v.map(|l| l * white)
        };
        v = nits_to_hlg(nits);
    }
    if matches!(target, ColorSpec::Srgb | ColorSpec::Bt601) && source != ColorSpec::Srgb {
        let nits = match source.reference_white_nits() {
            Some(white) => v.map(|l| l * white),
            None => v.map(|n| pq_to_linear(n) * 10000.0),
        };
        v = hdr_to_sdr(nits, source != ColorSpec::Bt709Linear);
    }
    let y = if matches!(target, ColorSpec::Bt2020Pq | ColorSpec::Bt2020Hlg) {
        0.2627f32 * v[0] + 0.6780f32 * v[1] + 0.0593f32 * v[2]
    } else if target == ColorSpec::Bt601 {
        0.299f32 * v[0] + 0.587f32 * v[1] + 0.114f32 * v[2]
    } else {
        0.2126f32 * v[0] + 0.7152f32 * v[1] + 0.0722f32 * v[2]
    }
    .clamp(0.0, 1.0);
    match (ten_bit, full) {
        (false, true) => (y * 255.0).clamp(0.0, 255.0),
        (false, false) => (y * 219.0 + 16.0).clamp(0.0, 255.0),
        (true, true) => (y * 1023.0).clamp(0.0, 1023.0),
        (true, false) => (y * 876.0 + 64.0).clamp(0.0, 1023.0),
    }
}

/// Read the converter's luma plane back as code values.
fn read_luma(
    context: &VideoContext,
    converter: &ColorConverter,
    output_format: OutputFormat,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    read_samples(context, converter, output_format, WIDTH * HEIGHT)
}

/// Read the converter's first `samples` samples back as code values.
fn read_samples(
    context: &VideoContext,
    converter: &ColorConverter,
    output_format: OutputFormat,
    samples: u32,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let sample_bytes = output_format.bytes_per_sample() as u64;
    let plane_bytes = u64::from(samples) * sample_bytes;
    let device = context.device();
    let (readback, readback_mem) =
        unsafe { host_buffer(context, plane_bytes, vk::BufferUsageFlags::TRANSFER_DST)? };
    unsafe {
        one_shot(context, |cb| {
            let copy = vk::BufferCopy::default().size(plane_bytes);
            device.cmd_copy_buffer(cb, converter.output_buffer(), readback, &[copy]);
        })?;
    }
    let mut bytes = vec![0u8; plane_bytes as usize];
    unsafe {
        let ptr = device.map_memory(readback_mem, 0, plane_bytes, vk::MemoryMapFlags::empty())?;
        std::ptr::copy_nonoverlapping(ptr as *const u8, bytes.as_mut_ptr(), bytes.len());
        device.unmap_memory(readback_mem);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_mem, None);
    }
    Ok(if sample_bytes == 2 {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| (u16::from_le_bytes(*w) >> 6) as u32)
            .collect()
    } else {
        bytes.iter().map(|&b| b as u32).collect()
    })
}

/// One 8-bit and one 10-bit encoder, for the conversion's target image.
///
/// 10-bit needs a Main10 encoder, which not every device exposes, so a missing
/// one skips the 10-bit half rather than failing the test.
fn encoders(
    context: &VideoContext,
) -> Result<(Encoder, Option<Encoder>), Box<dyn std::error::Error>> {
    let eight = Encoder::new(
        context.clone(),
        EncodeConfig::h264(WIDTH, HEIGHT).with_frame_rate(30, 1),
    )?;
    let ten = Encoder::new(
        context.clone(),
        EncodeConfig::h265(WIDTH, HEIGHT)
            .with_bit_depth(BitDepth::Ten)
            .with_frame_rate(30, 1),
    )
    .ok();
    if ten.is_none() {
        println!("no 10-bit H.265 encoder on this device: P010 cases skipped");
    }
    Ok((eight, ten))
}

fn context() -> Result<VideoContext, Box<dyn std::error::Error>> {
    crate::test_logging::init();
    Ok(VideoContextBuilder::new()
        .app_name("pixelforge-color-conversion")
        .require_encode(Codec::H264)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?)
}

/// Convert `src`, in `GENERAL`, into `target`, and wait for it.
fn convert_into(
    converter: &mut ColorConverter,
    src: vk::Image,
    target: vk::Image,
) -> crate::error::Result<()> {
    let general = SourceOwnership {
        old_layout: vk::ImageLayout::GENERAL,
        acquire_from: None,
        release_to: None,
        final_layout: vk::ImageLayout::GENERAL,
    };
    converter.convert_with(src, general, target, &[], &[])?;
    converter.wait_idle()
}

/// Convert one frame and read its luma plane back as code values.
fn convert(
    context: &VideoContext,
    src: &SrcImage,
    encoder: &Encoder,
    source: ColorSpec,
    target: ColorSpec,
    output_format: OutputFormat,
    range: ColorRange,
) -> Result<(Vec<u32>, ColorDescription), Box<dyn std::error::Error>> {
    let config = ColorConverterConfig::new(
        WIDTH,
        HEIGHT,
        RgbFormat::BGRA,
        output_format,
        source,
        target,
        range,
    );
    let mut converter = ColorConverter::new(context.clone(), config)?;
    let description = converter.color_description();
    convert_into(&mut converter, src.image, encoder.input_slot()?.image())?;
    Ok((read_luma(context, &converter, output_format)?, description))
}

/// Convert a grey picture of `width` x `height`, `grey(x, y)` at each pixel,
/// into the `WIDTH` x `HEIGHT` output in full range, and read its luma back:
/// for grey sRGB in and out, a luma code is the grey value itself.
fn scale_grey(
    context: &VideoContext,
    encoder: &Encoder,
    width: u32,
    height: u32,
    grey: impl Fn(u32, u32) -> u8,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let v = grey(x, y);
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let src = unsafe { create_src_image(context, width, height, &pixels)? };
    let mut config = ColorConverterConfig::new(
        WIDTH,
        HEIGHT,
        RgbFormat::BGRA,
        OutputFormat::NV12,
        ColorSpec::Srgb,
        ColorSpec::Srgb,
        ColorRange::Full,
    );
    config.input_size = Some((width, height));
    let mut converter = ColorConverter::new(context.clone(), config)?;
    convert_into(&mut converter, src.image, encoder.input_slot()?.image())?;
    read_luma(context, &converter, OutputFormat::NV12)
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn packed_yuv444_keeps_every_sample() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let (eight, ten) = encoders(&context)?;
    // Not a multiple of the padding, so the last column and row are repeated.
    let (width, height) = (WIDTH - 7, HEIGHT / 2 - 3);
    assert_eq!(crate::packed_yuv444_size(width, height), (WIDTH, HEIGHT));
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let [r, g, b] = colour_at(x, y);
            pixels.extend_from_slice(&[b, g, r, 255]);
        }
    }
    let src = unsafe { create_src_image(&context, width, height, &pixels)? };

    for (encoder, output, maximum) in [
        (Some(&eight), OutputFormat::NV12, 255.0f32),
        (ten.as_ref(), OutputFormat::P010, 1023.0),
    ] {
        let Some(encoder) = encoder else { continue };
        let mut config = ColorConverterConfig::new(
            WIDTH,
            HEIGHT,
            RgbFormat::BGRA,
            output,
            ColorSpec::Srgb,
            ColorSpec::Srgb,
            ColorRange::Full,
        );
        config.packed_picture = Some((width, height));
        let mut converter = ColorConverter::new(context.clone(), config)?;
        convert_into(&mut converter, src.image, encoder.input_slot()?.image())?;
        let samples = read_samples(&context, &converter, output, WIDTH * HEIGHT * 3 / 2)?;

        let half = HEIGHT / 2;
        for y in 0..half {
            for x in 0..WIDTH {
                let [r, g, b] =
                    colour_at(x.min(width - 1), y.min(height - 1)).map(|c| f32::from(c) / 255.0);
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let yuv = [luma, 0.5 + (b - luma) / 1.8556, 0.5 + (r - luma) / 1.5748];
                let chroma = if x % 2 == 0 {
                    let at = WIDTH * HEIGHT + y * WIDTH + x;
                    [at, at + 1]
                } else {
                    let at = (half + y) * WIDTH + x / 2;
                    [at, at + WIDTH / 2]
                };
                for (at, value) in [y * WIDTH + x, chroma[0], chroma[1]].into_iter().zip(yuv) {
                    let got = samples[at as usize] as f32;
                    let want = value.clamp(0.0, 1.0) * maximum;
                    assert!(
                        (got - want).abs() <= 1.0,
                        "{output:?} ({x}, {y}): {got}, not {want}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn a_smaller_picture_averages_what_it_covers() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let (eight, _) = encoders(&context)?;

    // Single-pixel black and white squares at twice the size: away from the
    // edges, every output pixel is the average, mid-grey, not a pattern.
    let codes = scale_grey(&context, &eight, WIDTH * 2, HEIGHT * 2, |x, y| {
        if (x + y) % 2 == 0 { 0 } else { 255 }
    })?;
    for y in 1..HEIGHT - 1 {
        for x in 1..WIDTH - 1 {
            let got = codes[(y * WIDTH + x) as usize];
            assert!(
                (126..=129).contains(&got),
                "({x}, {y}) is {got}, not mid-grey: the scale skips pixels"
            );
        }
    }

    // A ramp three times the size: each output pixel is the ramp at its own
    // centre, a third of a step in, and the ramp only rises.
    let codes = scale_grey(&context, &eight, WIDTH * 3, HEIGHT * 3, |x, _| {
        (x / 3) as u8
    })?;
    for y in 0..HEIGHT {
        for x in 1..WIDTH - 1 {
            let got = codes[(y * WIDTH + x) as usize] as f32;
            let want = x as f32 + 1.0 / 3.0;
            assert!(
                (got - want).abs() <= 1.0,
                "({x}, {y}) is {got}, the ramp is {want}"
            );
            assert!(codes[(y * WIDTH + x) as usize] >= codes[(y * WIDTH + x - 1) as usize]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn a_picture_of_another_shape_gets_black_bars() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let (eight, _) = encoders(&context)?;

    // A square picture in the 4:1 output: 64 x 64 in the middle, black around.
    let codes = scale_grey(&context, &eight, 256, 256, |_, _| 200)?;
    let (rect_x, _, rect_width, _) = super::fit((256, 256), (WIDTH, HEIGHT));
    assert_eq!((rect_x, rect_width), (96, 64));
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let got = codes[(y * WIDTH + x) as usize];
            let want = if (rect_x..rect_x + rect_width).contains(&x) {
                200
            } else {
                0
            };
            assert!(got.abs_diff(want) <= 1, "({x}, {y}) is {got}, not {want}");
        }
    }

    // Grown, the same picture is bilinear: a ramp four times smaller than the
    // output still only rises, and does not step.
    let codes = scale_grey(&context, &eight, WIDTH / 4, HEIGHT / 4, |x, _| {
        (x * 4) as u8
    })?;
    for x in 8..WIDTH - 8 {
        let (left, here) = (codes[x as usize - 1], codes[x as usize]);
        assert!(
            here >= left && here - left <= 2,
            "column {x}: {left} then {here}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn quantizers_round_rather_than_truncate() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let src = unsafe { create_src_image(&context, WIDTH, HEIGHT, &make_frame_bgra())? };
    let (eight, ten) = encoders(&context)?;

    for (output_format, encoder) in [
        (OutputFormat::NV12, Some(&eight)),
        (OutputFormat::P010, ten.as_ref()),
    ] {
        let Some(encoder) = encoder else { continue };
        let ten_bit = output_format.bytes_per_sample() == 2;
        for range in [ColorRange::Limited, ColorRange::Full] {
            let full = range.is_full();
            let (codes, _) = convert(
                &context,
                &src,
                encoder,
                ColorSpec::Srgb,
                ColorSpec::Srgb,
                output_format,
                range,
            )?;

            let mut if_truncating = 0usize;
            let mut if_rounding = 0usize;
            let mut signed_error = 0f64;
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let got = codes[(y * WIDTH + x) as usize];
                    let ideal = expected_code(
                        colour_at(x, y),
                        ColorSpec::Srgb,
                        ColorSpec::Srgb,
                        ten_bit,
                        full,
                    );
                    if got != ideal as u32 {
                        if_truncating += 1;
                    }
                    if got != ideal.round() as u32 {
                        if_rounding += 1;
                    }
                    signed_error += got as f64 - ideal as f64;
                }
            }
            let samples = (WIDTH * HEIGHT) as f64;
            let bias = signed_error / samples;
            println!(
                "{output_format:?} {range:?}: {if_truncating} mismatches if truncating, \
                 {if_rounding} if rounding, mean signed error {bias:+.4}"
            );

            // Truncation biases every sample low by about half a code value,
            // which is what this is really watching for. The tie tolerance is
            // for the GPU ordering its f32 arithmetic differently from us.
            assert!(
                if_rounding < if_truncating,
                "{output_format:?} {range:?}: looks like it truncates"
            );
            assert!(
                bias.abs() < 0.05,
                "{output_format:?} {range:?}: mean signed error {bias:+.4} is a bias, not noise"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn every_conversion_matches_the_model() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let src = unsafe { create_src_image(&context, WIDTH, HEIGHT, &make_frame_bgra())? };
    let (eight, ten) = encoders(&context)?;

    let supported = [
        (ColorSpec::Srgb, ColorSpec::Srgb),
        (ColorSpec::Srgb, ColorSpec::Bt601),
        (ColorSpec::Bt709Linear, ColorSpec::Srgb),
        (ColorSpec::Bt2020Linear, ColorSpec::Srgb),
        (ColorSpec::Bt2020Pq, ColorSpec::Srgb),
        (ColorSpec::Bt2020Pq, ColorSpec::Bt601),
        (ColorSpec::Srgb, ColorSpec::Bt2020Pq),
        (ColorSpec::Bt709Linear, ColorSpec::Bt2020Pq),
        (ColorSpec::Bt2020Linear, ColorSpec::Bt2020Pq),
        (ColorSpec::Bt2020Pq, ColorSpec::Bt2020Pq),
        (ColorSpec::Srgb, ColorSpec::Bt2020Hlg),
        (ColorSpec::Bt709Linear, ColorSpec::Bt2020Hlg),
        (ColorSpec::Bt2020Linear, ColorSpec::Bt2020Hlg),
        (ColorSpec::Bt2020Pq, ColorSpec::Bt2020Hlg),
    ];

    for (source, target) in supported {
        for (output_format, encoder) in [
            (OutputFormat::NV12, Some(&eight)),
            (OutputFormat::P010, ten.as_ref()),
        ] {
            let Some(encoder) = encoder else { continue };
            let ten_bit = output_format.bytes_per_sample() == 2;
            let (codes, description) = convert(
                &context,
                &src,
                encoder,
                source,
                target,
                output_format,
                ColorRange::Full,
            )?;

            let mut worst = 0f64;
            let mut sum = 0f64;
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let got = codes[(y * WIDTH + x) as usize] as f64;
                    let want = expected_code(colour_at(x, y), source, target, ten_bit, true).round()
                        as f64;
                    let d = (got - want).abs();
                    worst = worst.max(d);
                    sum += d;
                }
            }
            let mean = sum / (WIDTH * HEIGHT) as f64;
            println!(
                "{source:?} -> {target:?} {output_format:?}: worst {worst:.1}, mean {mean:.4}, \
                 VUI {}/{}/{} {}",
                description.color_primaries,
                description.transfer_characteristics,
                description.matrix_coefficients,
                if description.full_range { "pc" } else { "tv" },
            );

            // The declaration has to describe the target, not the source.
            assert_eq!(
                Some(description.with_full_range(false)),
                target.color_description(),
                "{source:?} -> {target:?}: declared the wrong space"
            );
            // One code value of slack: the GPU is free to order and fuse these
            // f32 operations differently, which moves samples landing on a tie.
            assert!(
                worst <= 1.0,
                "{source:?} -> {target:?} {output_format:?}: worst {worst:.1} code values off"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn unsupported_conversions_are_refused() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;

    let refused = [
        // Video cannot be encoded in a linear space.
        (ColorSpec::Srgb, ColorSpec::Bt709Linear),
        (ColorSpec::Srgb, ColorSpec::Bt2020Linear),
    ];

    for (source, target) in refused {
        let config = ColorConverterConfig::new(
            WIDTH,
            HEIGHT,
            RgbFormat::BGRA,
            OutputFormat::NV12,
            source,
            target,
            ColorRange::Full,
        );
        assert_eq!(
            config.color_description().is_some(),
            target.is_encodable(),
            "{target:?}: color_description() and is_encodable() disagree"
        );
        let error = ColorConverter::new(context.clone(), config)
            .err()
            .unwrap_or_else(|| panic!("{source:?} -> {target:?} was accepted"));
        println!("{source:?} -> {target:?}: {error}");
    }
    Ok(())
}

/// A source image destroyed and replaced by a new one must be read as the new
/// one, even when the driver hands the new image the old one's handle.
///
/// Drivers do reuse handles, so a converter that remembered anything by image
/// handle would read the second frame through a view of the first, destroyed
/// image. The validation layer gives every object a unique handle, which hides
/// exactly this, so the test means most with validation off.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn a_replaced_source_image_is_read_afresh() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let (encoder, _) = encoders(&context)?;
    let first = make_frame_bgra();
    let second: Vec<u8> = first
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[b, g, r, a]| [255 - b, 255 - g, 255 - r, a])
        .collect();

    let config = ColorConverterConfig::new(
        WIDTH,
        HEIGHT,
        RgbFormat::BGRA,
        OutputFormat::NV12,
        ColorSpec::Srgb,
        ColorSpec::Srgb,
        ColorRange::Limited,
    );
    let convert_with = |converter: &mut ColorConverter, pixels: &[u8]| {
        let src = unsafe { create_src_image(&context, WIDTH, HEIGHT, pixels)? };
        convert_into(converter, src.image, encoder.input_slot()?.image())?;
        let luma = read_luma(&context, converter, OutputFormat::NV12)?;
        drop(src);
        Ok::<_, Box<dyn std::error::Error>>(luma)
    };

    let expected = convert_with(
        &mut ColorConverter::new(context.clone(), config.clone())?,
        &second,
    )?;
    let mut converter = ColorConverter::new(context.clone(), config)?;
    convert_with(&mut converter, &first)?;
    let actual = convert_with(&mut converter, &second)?;
    assert!(
        actual == expected,
        "the second frame came out as something other than the second frame"
    );
    Ok(())
}

/// The size of the encode test: big enough for every codec's minimum.
const ENCODE_WIDTH: u32 = 320;
const ENCODE_HEIGHT: u32 = 240;

/// A BGRA frame that moves with `n`.
fn moving_frame(n: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((ENCODE_WIDTH * ENCODE_HEIGHT * 4) as usize);
    for y in 0..ENCODE_HEIGHT {
        for x in 0..ENCODE_WIDTH {
            let (sx, sy) = (x + n * 3, y + n);
            data.extend_from_slice(&[(sy * 3) as u8, (sx * 2 + sy) as u8, (sx ^ sy) as u8, 255]);
        }
    }
    data
}

fn encode_config(codec: Codec) -> EncodeConfig {
    match codec {
        Codec::H264 => EncodeConfig::h264(ENCODE_WIDTH, ENCODE_HEIGHT),
        Codec::H265 => EncodeConfig::h265(ENCODE_WIDTH, ENCODE_HEIGHT),
        Codec::AV1 => EncodeConfig::av1(ENCODE_WIDTH, ENCODE_HEIGHT),
    }
    .with_rate_control(RateControl::Cqp { qp: 22 })
    .with_frame_rate(30, 1)
    .with_color(StreamColor::default())
}

/// The streams of 8 moving frames, converted by hand and by an encoder with
/// an RGB source and the shader conversion. `pipelined` submits the encoder's
/// frames without waiting for each packet, so up to every slot is in flight.
fn by_hand_and_by_encoder(
    context: &VideoContext,
    codec: Codec,
    pipelined: bool,
) -> Result<(Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
    let mut by_hand = Encoder::new(context.clone(), encode_config(codec))?;
    let mut converter = ColorConverter::new(
        context.clone(),
        ColorConverterConfig::new(
            ENCODE_WIDTH,
            ENCODE_HEIGHT,
            RgbFormat::BGRA,
            OutputFormat::NV12,
            ColorSpec::Srgb,
            ColorSpec::Srgb,
            ColorRange::Limited,
        ),
    )?;
    let mut by_encoder = Encoder::new(
        context.clone(),
        encode_config(codec)
            .with_source(Source::Rgb(RgbSource::new(
                RgbFormat::BGRA,
                ColorSpec::Srgb,
            )))
            .with_conversion(ConversionPreference::Shader),
    )?;
    // All sources first, so that nothing else runs between the encoder's
    // submits. Each `SourceImage` drops (and waits) before the image it reads.
    let mut sources: Vec<(SourceImage, SrcImage)> = Vec::new();
    for n in 0..8 {
        let src =
            unsafe { create_src_image(context, ENCODE_WIDTH, ENCODE_HEIGHT, &moving_frame(n))? };
        let image = SourceImage::new(
            context,
            src.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        sources.push((image, src));
    }

    let mut a = Vec::new();
    for (_, src) in &sources {
        let slot = by_hand.input_slot()?;
        convert_into(&mut converter, src.image, slot.image())?;
        a.extend(pollster::block_on(by_hand.submit(Frame::input(slot))?)?.data);
    }

    let mut b = Vec::new();
    let mut pending = Vec::new();
    for (image, _) in &sources {
        let packet = by_encoder.submit(Frame::image(image))?;
        if pipelined {
            pending.push(packet);
        } else {
            b.extend(pollster::block_on(packet)?.data);
        }
    }
    for packet in pending {
        b.extend(pollster::block_on(packet)?.data);
    }
    drop(sources);
    Ok((a, b))
}

/// The shader path inside the encoder does exactly what converting by hand
/// does, so the streams match byte for byte.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn shader_source_matches_converting_by_hand() -> Result<(), Box<dyn std::error::Error>> {
    crate::test_logging::init();
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        let Ok(context) = VideoContextBuilder::new()
            .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
            .require_encode(codec)
            .build()
        else {
            eprintln!("{codec:?}: no encoder on this device");
            continue;
        };
        let (by_hand, by_encoder) = by_hand_and_by_encoder(&context, codec, false)?;
        assert!(!by_hand.is_empty(), "{codec:?}: empty stream");
        assert!(by_hand == by_encoder, "{codec:?}: the streams differ");
    }
    Ok(())
}

/// With every slot in flight, the shader still converts each frame into an
/// input image only once the encode that last read it is done. This is how a
/// streaming caller submits: without waiting for each packet.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn pipelined_shader_frames_do_not_overwrite_each_other() -> Result<(), Box<dyn std::error::Error>> {
    crate::test_logging::init();
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        let Ok(context) = VideoContextBuilder::new()
            .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
            .require_encode(codec)
            .build()
        else {
            eprintln!("{codec:?}: no encoder on this device");
            continue;
        };
        let (by_hand, by_encoder) = by_hand_and_by_encoder(&context, codec, true)?;
        assert!(!by_hand.is_empty(), "{codec:?}: empty stream");
        assert!(
            by_hand == by_encoder,
            "{codec:?}: a pipelined frame was overwritten"
        );
    }
    Ok(())
}

/// Whether the encoder gives the same stream twice from the same input.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn encode_is_deterministic() -> Result<(), Box<dyn std::error::Error>> {
    crate::test_logging::init();
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        let Ok(context) = VideoContextBuilder::new().require_encode(codec).build() else {
            eprintln!("{codec:?}: no encoder on this device");
            continue;
        };
        let encode = || -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
            let mut encoder = Encoder::new(context.clone(), encode_config(codec))?;
            let mut converter = ColorConverter::new(
                context.clone(),
                ColorConverterConfig::new(
                    ENCODE_WIDTH,
                    ENCODE_HEIGHT,
                    RgbFormat::BGRA,
                    OutputFormat::NV12,
                    ColorSpec::Srgb,
                    ColorSpec::Srgb,
                    ColorRange::Limited,
                ),
            )?;
            let mut packets = Vec::new();
            for n in 0..8 {
                let src = unsafe {
                    create_src_image(&context, ENCODE_WIDTH, ENCODE_HEIGHT, &moving_frame(n))?
                };
                let slot = encoder.input_slot()?;
                convert_into(&mut converter, src.image, slot.image())?;
                packets.push(pollster::block_on(encoder.submit(Frame::input(slot))?)?.data);
            }
            Ok(packets)
        };
        let first = encode()?;
        for run in 1..5 {
            let other = encode()?;
            let differ: Vec<usize> = (0..first.len()).filter(|&i| first[i] != other[i]).collect();
            println!("{codec:?} run {run}: frames that differ from run 0: {differ:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn an_encoder_scales_a_larger_source() -> Result<(), Box<dyn std::error::Error>> {
    let context = context()?;
    let (big_width, big_height) = (ENCODE_WIDTH * 2, ENCODE_HEIGHT * 2);
    let rgb = RgbSource::new(RgbFormat::BGRA, ColorSpec::Srgb).with_size(big_width, big_height);
    // The encoder's own conversion cannot scale, so even where it could
    // convert, the shader does.
    let mut by_encoder = Encoder::new(
        context.clone(),
        encode_config(Codec::H264).with_source(Source::Rgb(rgb)),
    )?;
    assert_eq!(by_encoder.conversion(), crate::Conversion::Shader);
    let mut converter_config = ColorConverterConfig::new(
        ENCODE_WIDTH,
        ENCODE_HEIGHT,
        RgbFormat::BGRA,
        OutputFormat::NV12,
        ColorSpec::Srgb,
        ColorSpec::Srgb,
        ColorRange::Limited,
    );
    converter_config.input_size = Some((big_width, big_height));
    let mut converter = ColorConverter::new(context.clone(), converter_config)?;
    let mut by_hand = Encoder::new(context.clone(), encode_config(Codec::H264))?;

    let (mut a, mut b) = (Vec::new(), Vec::new());
    for n in 0..4u32 {
        let mut pixels = Vec::with_capacity((big_width * big_height * 4) as usize);
        for y in 0..big_height {
            for x in 0..big_width {
                let (sx, sy) = (x + n * 5, y + n);
                pixels.extend_from_slice(&[
                    (sy * 3) as u8,
                    (sx * 2 + sy) as u8,
                    (sx ^ sy) as u8,
                    255,
                ]);
            }
        }
        let src = unsafe { create_src_image(&context, big_width, big_height, &pixels)? };
        let slot = by_hand.input_slot()?;
        convert_into(&mut converter, src.image, slot.image())?;
        a.extend(pollster::block_on(by_hand.submit(Frame::input(slot))?)?.data);
        let image = SourceImage::new(
            &context,
            src.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        b.extend(pollster::block_on(by_encoder.submit(Frame::image(&image))?)?.data);
        image.wait_released()?;
    }
    assert!(!a.is_empty());
    assert_eq!(a, b, "the encoder's scale differs from the converter's");

    // A source of yet another size switches the converter in place.
    by_encoder.reconfigure(
        Source::Rgb(rgb.with_size(ENCODE_WIDTH * 3, ENCODE_HEIGHT)),
        StreamColor::default(),
    )?;
    assert_eq!(by_encoder.conversion(), crate::Conversion::Shader);
    let wide = vec![128u8; (ENCODE_WIDTH * 3 * ENCODE_HEIGHT * 4) as usize];
    let src = unsafe { create_src_image(&context, ENCODE_WIDTH * 3, ENCODE_HEIGHT, &wide)? };
    let image = SourceImage::new(
        &context,
        src.image,
        Handoff::Device {
            layout: vk::ImageLayout::GENERAL,
        },
    )?;
    assert!(
        !pollster::block_on(by_encoder.submit(Frame::image(&image))?)?
            .data
            .is_empty()
    );
    image.wait_released()?;
    Ok(())
}
