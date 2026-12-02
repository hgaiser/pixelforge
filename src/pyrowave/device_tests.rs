//! PyroWave on a device, checked against [`super::reference`], a decoder of
//! coefficients written from the specification rather than from the shaders.
//!
//! An encoder and a decoder ported from the same shaders can share a mistake
//! and still round-trip perfectly. So the encoder's frames are checked
//! against the specification (every block well formed, every coefficient
//! within a quantizer step of what the forward transform produced), and the
//! decoder's dequantized coefficients against the reference's. Only then is
//! the picture that comes out compared with the one that went in.
//!
//! In the crate because the internals they read are not public. Ignored by
//! default: they need a device. Run with `cargo test --features pyrowave
//! --lib pyrowave -- --ignored --nocapture`.

use super::bitstream::PyroWaveChroma;
use super::layout::Layout;
use super::packet::validate_frame;
use super::{
    PartialFrame, PyroWaveConfig, PyroWaveDecoder, PyroWaveEncoder, PyroWavePlaneFormat,
    PyroWavePlanes, reference,
};
use crate::{Codec, VideoContext, VideoContextBuilder};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn context() -> VideoContext {
    crate::test_logging::init();
    VideoContextBuilder::new()
        .app_name("pixelforge-pyrowave")
        .require_pyrowave()
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()
        .expect("a device that runs PyroWave")
}

/// Sizes to cover: aligned and not, below the minimum size, and odd at 4:4:4.
const CASES: &[(u32, u32, PyroWaveChroma)] = &[
    (1920, 1080, PyroWaveChroma::Yuv420),
    (1920, 1080, PyroWaveChroma::Yuv444),
    (334, 218, PyroWaveChroma::Yuv420),
    (333, 217, PyroWaveChroma::Yuv444),
    (128, 128, PyroWaveChroma::Yuv420),
    (64, 40, PyroWaveChroma::Yuv444),
];

/// A test picture: smooth gradients, hard edges, fine lines and some noise,
/// different in each plane.
fn picture(width: u32, height: u32, plane: u32) -> Vec<f32> {
    let mut seed = 0x9e37_79b9u32.wrapping_mul(plane + 1);
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let (fx, fy) = (x as f32 / width as f32, y as f32 / height as f32);
            let mut v = 0.3 + 0.4 * fx * (1.0 - fy) + 0.1 * (fy * 9.0 + plane as f32).sin();
            if ((x / 24) + (y / 24)) % 2 == 0 && x > width / 2 {
                v += 0.2;
            }
            if y % 7 == 0 && x < width / 3 {
                v = 0.9;
            }
            v += 0.04 * (noise() - 0.5);
            out.push(v.clamp(0.0, 1.0));
        }
    }
    out
}

/// The test picture in the layout [`PyroWavePlanes::upload`] takes.
fn frame_bytes(
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    format: PyroWavePlaneFormat,
) -> Vec<u8> {
    let (cw, ch) = chroma.chroma_size(width, height);
    let mut bytes = Vec::new();
    for (plane, (w, h)) in [(width, height), (cw, ch), (cw, ch)]
        .into_iter()
        .enumerate()
    {
        for v in picture(w, h, plane as u32) {
            match format {
                PyroWavePlaneFormat::Unorm8 => bytes.push((v * 255.0).round() as u8),
                PyroWavePlaneFormat::Unorm16 => {
                    bytes.extend_from_slice(&((v * 65535.0).round() as u16).to_le_bytes())
                }
            }
        }
    }
    bytes
}

/// PSNR of each plane, in dB.
fn psnr(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    format: PyroWavePlaneFormat,
) -> [f64; 3] {
    let (cw, ch) = chroma.chroma_size(width, height);
    let sizes = [
        (width * height) as usize,
        (cw * ch) as usize,
        (cw * ch) as usize,
    ];
    let (bytes, peak) = match format {
        PyroWavePlaneFormat::Unorm8 => (1, 255.0),
        PyroWavePlaneFormat::Unorm16 => (2, 65535.0),
    };
    let sample = |data: &[u8], i: usize| match bytes {
        1 => f64::from(data[i]),
        _ => f64::from(u16::from_le_bytes([data[2 * i], data[2 * i + 1]])),
    };
    let mut out = [0.0; 3];
    let mut start = 0;
    for (plane, &size) in sizes.iter().enumerate() {
        let mse = (start..start + size)
            .map(|i| (sample(a, i) - sample(b, i)).powi(2))
            .sum::<f64>()
            / size as f64;
        out[plane] = 10.0 * (peak * peak / mse.max(1e-12)).log10();
        start += size;
    }
    out
}

fn upload(
    context: &VideoContext,
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    format: PyroWavePlaneFormat,
) -> Result<(PyroWavePlanes, Vec<u8>), Box<dyn std::error::Error>> {
    let mut planes = PyroWavePlanes::new(context, width, height, chroma, format)?;
    let bytes = frame_bytes(width, height, chroma, format);
    planes.upload(&bytes)?;
    Ok((planes, bytes))
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn encoded_frames_follow_the_specification() -> TestResult {
    let context = context();
    for &(width, height, chroma) in CASES {
        let (planes, _) = upload(&context, width, height, chroma, PyroWavePlaneFormat::Unorm8)?;
        // Room enough that the rate control has nothing to drop.
        let budget = (width * height * 6) as usize;
        let config = PyroWaveConfig::new(width, height, chroma).with_max_frame_bytes(budget);
        let mut encoder = PyroWaveEncoder::new(context.clone(), config)?;
        let frame = encoder.encode_planes(&planes)?;
        let layout = Layout::new(width, height, chroma)?;
        let blocks = validate_frame(frame.data(), &layout)
            .map_err(|e| format!("{width}x{height} {chroma:?}: {e}"))?;
        assert!(frame.data().len() <= budget);

        // Every coefficient sent is within a step of the transform's output,
        // and within half a step unless it quantized to zero.
        let coefficients = reference::decode(frame.data(), &layout);
        let (wavelets, _) = encoder.internals();
        let (mut sent, mut worst) = (0usize, 0f32);
        for (component, level, band) in layout.coded_bands() {
            let original = wavelets.read_band(&context, &layout, component, level, band)?;
            let decoded = &coefficients[component][level][band];
            for ((&o, &d), &step) in original.iter().zip(&decoded.values).zip(&decoded.steps) {
                if step == 0.0 {
                    continue;
                }
                sent += 1;
                let error = (o - d).abs() / step;
                let bound = if d == 0.0 { 1.0 } else { 0.5 };
                worst = worst.max(error / bound);
                assert!(
                    error <= bound * 1.001 + 1e-4,
                    "{width}x{height} {chroma:?} c{component} l{level} b{band}: \
                     coefficient {o} decodes as {d}, step {step}"
                );
            }
        }
        println!(
            "{width}x{height} {chroma:?}: {} bytes, {blocks} blocks, {sent} coefficients sent, \
             worst error {worst:.3} of the bound",
            frame.data().len()
        );
        assert!(sent > 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn the_decoder_dequantizes_as_specified() -> TestResult {
    let context = context();
    for &(width, height, chroma) in CASES {
        let (planes, _) = upload(&context, width, height, chroma, PyroWavePlaneFormat::Unorm8)?;
        let config = PyroWaveConfig::new(width, height, chroma);
        let mut encoder = PyroWaveEncoder::new(context.clone(), config)?;
        let frame = encoder.encode_planes(&planes)?;
        let layout = Layout::new(width, height, chroma)?;
        let coefficients = reference::decode(frame.data(), &layout);

        let mut decoder = PyroWaveDecoder::new(
            context.clone(),
            width,
            height,
            chroma,
            PyroWavePlaneFormat::Unorm8,
        )?;
        decoder.push_packet(frame.data())?;
        assert!(decoder.is_ready(false));
        decoder.decode()?;
        assert!(!decoder.is_ready(true), "a frame is ready once");

        for (component, level, band) in layout.coded_bands() {
            let gpu = decoder
                .wavelets()
                .read_band(&context, &layout, component, level, band)?;
            let cpu = &coefficients[component][level][band].values;
            for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
                // The largest bands are stored as FP16.
                assert!(
                    (g - c).abs() <= c.abs() * 1e-3 + 1e-6,
                    "{width}x{height} {chroma:?} c{component} l{level} b{band} at {i}: \
                     GPU {g}, specification {c}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn frames_round_trip() -> TestResult {
    let context = context();
    for format in [PyroWavePlaneFormat::Unorm8, PyroWavePlaneFormat::Unorm16] {
        for &(width, height, chroma) in CASES {
            let (planes, source) = upload(&context, width, height, chroma, format)?;
            let mut decoder = PyroWaveDecoder::new(context.clone(), width, height, chroma, format)?;
            // One encoder: a new one would start its frame counter again,
            // and the decoder would take the frame for the one it decoded.
            let mut encoder =
                PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
            // Per pixel of the padded frame, which is what the blocks cover:
            // 64x40 is coded as 128x128.
            let layout = Layout::new(width, height, chroma)?;
            for bits_per_pixel in [2u32, 16] {
                let budget =
                    (layout.aligned_width * layout.aligned_height * bits_per_pixel / 8) as usize;
                encoder.set_max_frame_bytes(budget)?;
                let frame = encoder.encode_planes(&planes)?;
                decoder.push_packet(frame.data())?;
                assert!(decoder.is_ready(false));
                let decoded = decoder.decode()?.download()?;
                let quality = psnr(&source, &decoded, width, height, chroma, format);
                println!(
                    "{width}x{height} {chroma:?} {format:?} at {bits_per_pixel} bpp: {} bytes, \
                     PSNR Y {:.2} Cb {:.2} Cr {:.2}",
                    frame.data().len(),
                    quality[0],
                    quality[1],
                    quality[2]
                );
                assert!(frame.data().len() <= budget);
                let floor = if bits_per_pixel == 2 { 30.0 } else { 44.0 };
                assert!(
                    quality.iter().all(|&q| q > floor),
                    "{width}x{height} {chroma:?} {format:?} at {bits_per_pixel} bpp: {quality:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn the_rate_control_meets_the_budget() -> TestResult {
    let context = context();
    let (width, height, chroma) = (1920, 1080, PyroWaveChroma::Yuv420);
    let format = PyroWavePlaneFormat::Unorm8;
    let (planes, source) = upload(&context, width, height, chroma, format)?;
    let mut decoder = PyroWaveDecoder::new(context.clone(), width, height, chroma, format)?;
    let mut encoder =
        PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
    let mut last = 0.0;
    for budget in [20_000usize, 60_000, 150_000, 400_000, 1_000_000] {
        encoder.set_max_frame_bytes(budget)?;
        let frame = encoder.encode_planes(&planes)?;
        decoder.push_packet(frame.data())?;
        let decoded = decoder.decode()?.download()?;
        let quality = psnr(&source, &decoded, width, height, chroma, format)[0];
        println!(
            "budget {budget}: {} bytes ({:.1}%), PSNR Y {quality:.2}",
            frame.data().len(),
            100.0 * frame.data().len() as f64 / budget as f64
        );
        assert!(frame.data().len() <= budget);
        // A tight budget is spent, not left over.
        if budget <= 150_000 {
            assert!(frame.data().len() as f64 > budget as f64 * 0.9);
        }
        assert!(quality > last, "more bytes, better picture");
        last = quality;
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn lost_and_reordered_packets() -> TestResult {
    let context = context();
    let (width, height, chroma) = (1280, 720, PyroWaveChroma::Yuv420);
    let format = PyroWavePlaneFormat::Unorm8;
    let (planes, source) = upload(&context, width, height, chroma, format)?;
    let mut encoder =
        PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
    let mut decoder = PyroWaveDecoder::new(context.clone(), width, height, chroma, format)?;

    let frame = encoder.encode_planes(&planes)?;
    let packets: Vec<&[u8]> = frame.packets(1200).collect();
    assert!(packets.iter().all(|p| p.len() <= 1200));
    assert_eq!(packets.concat(), frame.data());

    for packet in &packets {
        decoder.push_packet(packet)?;
    }
    let in_order = decoder.decode()?.download()?;
    let full = psnr(&source, &in_order, width, height, chroma, format)[0];

    // Any order decodes to the same picture.
    let frame = encoder.encode_planes(&planes)?;
    for packet in frame.packets(1200).collect::<Vec<_>>().iter().rev() {
        decoder.push_packet(packet)?;
    }
    assert!(decoder.is_ready(false));
    assert_eq!(decoder.decode()?.download()?, in_order);

    // Losing the last packet (the finest detail) leaves a usable frame.
    let frame = encoder.encode_planes(&planes)?;
    let packets: Vec<&[u8]> = frame.packets(1200).collect();
    for packet in &packets[..packets.len() - 1] {
        decoder.push_packet(packet)?;
    }
    assert!(!decoder.is_ready(false));
    assert!(decoder.is_ready(true));
    let partial = psnr(
        &source,
        &decoder.decode()?.download()?,
        width,
        height,
        chroma,
        format,
    )[0];
    println!("PSNR Y {full:.2} complete, {partial:.2} without the last packet");
    assert!(partial > full - 3.0 && partial < full);

    // Losing the first (the lowest resolution) does not.
    let frame = encoder.encode_planes(&planes)?;
    let critical = frame.critical_packet_count(2, 1200, 0);
    assert!(critical >= 1);
    for packet in frame.packets(1200).skip(1) {
        decoder.push_packet(packet)?;
    }
    assert!(!decoder.is_ready(true));
    let mask = frame.active_block_mask(2);
    assert!(!decoder.is_ready_with(
        true,
        &PartialFrame {
            active_blocks: Some(&mask),
            ..PartialFrame::default()
        }
    ));

    // A frame from before the current one is ignored.
    let old = encoder.encode_planes(&planes)?;
    let new = encoder.encode_planes(&planes)?;
    decoder.push_packet(new.data())?;
    decoder.push_packet(old.data())?;
    assert_eq!(decoder.sequence(), Some(new.sequence()));
    assert!(decoder.is_ready(false));
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn runs_without_and_with_video() -> TestResult {
    let context = context();
    assert!(context.supports_pyrowave());
    assert!(!context.supports_encode(Codec::H264) && !context.supports_decode(Codec::H264));

    // Alongside a video codec, when the device has one.
    crate::test_logging::init();
    let Ok(video) = VideoContextBuilder::new()
        .require_pyrowave()
        .require_encode(Codec::H264)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()
    else {
        println!("no H.264 encoder on this device: the video half is skipped");
        return Ok(());
    };
    let (width, height, chroma) = (640, 480, PyroWaveChroma::Yuv444);
    let format = PyroWavePlaneFormat::Unorm16;
    let (planes, source) = upload(&video, width, height, chroma, format)?;
    let mut encoder =
        PyroWaveEncoder::new(video.clone(), PyroWaveConfig::new(width, height, chroma))?;
    let mut decoder = PyroWaveDecoder::new(video.clone(), width, height, chroma, format)?;
    decoder.push_packet(encoder.encode_planes(&planes)?.data())?;
    let decoded = decoder.decode()?.download()?;
    assert!(psnr(&source, &decoded, width, height, chroma, format)[0] > 30.0);
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn encoding_is_deterministic() -> TestResult {
    let context = context();
    let (width, height, chroma) = (640, 360, PyroWaveChroma::Yuv420);
    let (planes, _) = upload(&context, width, height, chroma, PyroWavePlaneFormat::Unorm8)?;
    let mut encoder =
        PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
    let first = encoder.encode_planes(&planes)?;
    for _ in 0..7 {
        encoder.encode_planes(&planes)?;
    }
    // Eight frames on, the sequence counter is back where it was.
    let again = encoder.encode_planes(&planes)?;
    assert_eq!(first.sequence(), again.sequence());
    let (a, b) = (first.data(), again.data());
    if a != b {
        let at = a.iter().zip(b).position(|(x, y)| x != y);
        panic!(
            "{} and {} bytes, first difference at {at:?}",
            a.len(),
            b.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn a_new_stream_needs_a_clear() -> TestResult {
    let context = context();
    let (width, height, chroma) = (256, 256, PyroWaveChroma::Yuv420);
    let format = PyroWavePlaneFormat::Unorm8;
    let (planes, _) = upload(&context, width, height, chroma, format)?;
    let config = PyroWaveConfig::new(width, height, chroma);
    let mut decoder = PyroWaveDecoder::new(context.clone(), width, height, chroma, format)?;

    let mut first = PyroWaveEncoder::new(context.clone(), config)?;
    decoder.push_packet(first.encode_planes(&planes)?.data())?;
    decoder.decode()?;

    // A new encoder's first frame has the counter the decoder just decoded.
    let mut second = PyroWaveEncoder::new(context.clone(), config)?;
    let frame = second.encode_planes(&planes)?;
    decoder.push_packet(frame.data())?;
    assert!(!decoder.is_ready(true));
    decoder.clear();
    decoder.push_packet(frame.data())?;
    assert!(decoder.is_ready(false));
    Ok(())
}
