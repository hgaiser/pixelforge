//! PyroWave through pixelforge's [`Decoder`]: the frames it hands out, and
//! how it follows a stream.
//!
//! The packed frames are checked against [`PyroWaveDecoder`]'s planes,
//! interleaved by hand, byte for byte. Ignored by default: they need a
//! device. Run with `cargo test --features pyrowave --lib pyrowave --
//! --ignored --nocapture`.

use super::decoder::PyroWaveDecoder;
use super::{
    PyroWaveChroma, PyroWaveConfig, PyroWaveDecodeConfig, PyroWaveEncoder, PyroWaveFrame,
    PyroWavePartial, PyroWavePlaneFormat, PyroWavePlanes,
};
use crate::decoder::{DecodeStatus, DecodedFrame, Decoder, FramePoll};
use crate::{BitDepth, ChromaFormat, VideoContext, VideoContextBuilder, YuvDownloader};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn context() -> VideoContext {
    crate::test_logging::init();
    VideoContextBuilder::new()
        .app_name("pixelforge-pyrowave-stream")
        .require_pyrowave()
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()
        .expect("a device that runs PyroWave")
}

/// A picture that changes with `n`, as `PyroWavePlanes::upload` takes it.
fn picture(
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    format: PyroWavePlaneFormat,
    n: u32,
) -> Vec<u8> {
    let (cw, ch) = chroma.chroma_size(width, height);
    let mut out = Vec::new();
    for (plane, (w, h)) in [(width, height), (cw, ch), (cw, ch)]
        .into_iter()
        .enumerate()
    {
        for y in 0..h {
            for x in 0..w {
                let v = ((x * (2 + plane as u32) + y * 3 + n * 17) ^ (y / 5 * 13)) % 1024;
                match format {
                    PyroWavePlaneFormat::Unorm8 => out.push((v / 4) as u8),
                    PyroWavePlaneFormat::Unorm16 => {
                        out.extend_from_slice(&((v << 6) as u16).to_le_bytes())
                    }
                }
            }
        }
    }
    out
}

/// `count` frames encoded from changing pictures.
fn encode(
    context: &VideoContext,
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    count: u32,
) -> Result<Vec<PyroWaveFrame>, Box<dyn std::error::Error>> {
    let format = PyroWavePlaneFormat::Unorm8;
    let mut planes = PyroWavePlanes::new(context, width, height, chroma, format)?;
    let mut encoder =
        PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
    (0..count)
        .map(|n| {
            planes.upload(&picture(width, height, chroma, format, n))?;
            Ok(encoder.encode_planes(&planes)?)
        })
        .collect()
}

fn take(decoder: &mut Decoder) -> Result<Vec<DecodedFrame>, Box<dyn std::error::Error>> {
    let mut frames = Vec::new();
    while let FramePoll::Frame(frame) = decoder.try_next_frame()? {
        frames.push(frame);
    }
    Ok(frames)
}

/// The planes of the low-level decoder, as the two-plane layout: luma, then
/// Cb and Cr interleaved, P010 values in the high 10 bits.
fn interleaved(
    planar: &[u8],
    width: u32,
    height: u32,
    chroma: PyroWaveChroma,
    wide: bool,
) -> (Vec<u8>, Vec<u8>) {
    let sample = if wide { 2 } else { 1 };
    let (cw, ch) = chroma.chroma_size(width, height);
    let luma_bytes = (width * height) as usize * sample;
    let chroma_bytes = (cw * ch) as usize * sample;
    let shift = |bytes: &[u8]| -> Vec<u8> {
        if wide {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|s| (u16::from_le_bytes(*s) << 6).to_le_bytes())
                .collect()
        } else {
            bytes.to_vec()
        }
    };
    let y = shift(&planar[..luma_bytes]);
    let cb = shift(&planar[luma_bytes..luma_bytes + chroma_bytes]);
    let cr = shift(&planar[luma_bytes + chroma_bytes..]);
    let uv = cb
        .chunks_exact(sample)
        .zip(cr.chunks_exact(sample))
        .flat_map(|(b, r)| b.iter().chain(r).copied())
        .collect();
    (y, uv)
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn frames_are_the_planes_interleaved() -> TestResult {
    let context = context();
    let mut downloader = YuvDownloader::new(&context)?;
    let (width, height) = (334, 218);
    for chroma in [PyroWaveChroma::Yuv420, PyroWaveChroma::Yuv444] {
        let frames = encode(&context, width, height, chroma, 1)?;
        for format in [PyroWavePlaneFormat::Unorm8, PyroWavePlaneFormat::Unorm16] {
            let wide = format == PyroWavePlaneFormat::Unorm16;
            let mut decoder = Decoder::new_pyrowave(
                context.clone(),
                PyroWaveDecodeConfig::default().with_format(format),
            )?;
            assert_eq!(decoder.decode(frames[0].data(), 7)?, DecodeStatus::Decoded);
            let frame = take(&mut decoder)?.pop().expect("one frame");
            assert_eq!(
                (frame.width(), frame.height(), frame.pts()),
                (width, height, 7)
            );
            assert_eq!(
                frame.chroma_format(),
                match chroma {
                    PyroWaveChroma::Yuv420 => ChromaFormat::Yuv420,
                    PyroWaveChroma::Yuv444 => ChromaFormat::Yuv444,
                }
            );
            assert_eq!(
                frame.bit_depth(),
                if wide { BitDepth::Ten } else { BitDepth::Eight }
            );
            let downloaded = downloader.download(&frame)?;

            // The same frame through the low-level decoder, at the same scale.
            let range_scale = if wide { 1023.0 / 65535.0 } else { 1.0 };
            let mut low = PyroWaveDecoder::with_range_scale(
                context.clone(),
                width,
                height,
                chroma,
                format,
                range_scale,
            )?;
            low.push_packet(frames[0].data())?;
            let planar = low.decode()?.download()?;
            let (y, uv) = interleaved(&planar, width, height, chroma, wide);
            assert!(downloaded.y == y, "{chroma:?} {format:?}: luma differs");
            assert!(downloaded.uv == uv, "{chroma:?} {format:?}: chroma differs");
            println!(
                "{chroma:?} {format:?}: {:?}, the planes interleaved",
                decoder.picture_format().unwrap()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn the_decoder_follows_the_stream() -> TestResult {
    let context = context();
    let small = encode(&context, 256, 144, PyroWaveChroma::Yuv420, 3)?;
    let large = encode(&context, 320, 240, PyroWaveChroma::Yuv444, 2)?;
    let mut decoder = Decoder::new_pyrowave(context.clone(), PyroWaveDecodeConfig::default())?;

    // Blocks before the first start-of-frame header cannot be placed.
    let packets: Vec<&[u8]> = small[0].packets(1200).collect();
    assert!(packets.len() > 2);
    assert_eq!(decoder.decode(packets[1], 0)?, DecodeStatus::NeedsKeyframe);
    assert_eq!(decoder.picture_format(), None);

    // A frame in packets; its pts is its first packet's.
    let packets: Vec<&[u8]> = small[1].packets(1200).collect();
    for (i, packet) in packets.iter().enumerate() {
        let status = decoder.decode(packet, 100 + i as u64)?;
        let last = i == packets.len() - 1;
        assert_eq!(
            status,
            if last {
                DecodeStatus::Decoded
            } else {
                DecodeStatus::Buffered
            }
        );
    }
    let frames = take(&mut decoder)?;
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].pts(), 100);
    assert!(frames[0].is_keyframe());
    let first_generation = frames[0].generation();

    // A new size and chroma: a new generation.
    decoder.decode(large[0].data(), 200)?;
    let frames = take(&mut decoder)?;
    assert_eq!(
        (frames[0].width(), frames[0].chroma_format()),
        (320, ChromaFormat::Yuv444)
    );
    assert_eq!(frames[0].generation(), first_generation + 1);
    assert_eq!(
        decoder.picture_format(),
        Some(ash::vk::Format::G8_B8R8_2PLANE_444_UNORM)
    );

    // The last packet of a frame is lost. When the next frame starts, the
    // incomplete one is shown, with its own pts, then the next.
    let packets: Vec<&[u8]> = large[1].packets(1200).collect();
    for packet in &packets[..packets.len() - 1] {
        decoder.decode(packet, 300)?;
    }
    assert!(take(&mut decoder)?.is_empty());
    let mut encoder = PyroWaveEncoder::new(
        context.clone(),
        PyroWaveConfig::new(320, 240, PyroWaveChroma::Yuv444),
    )?;
    // A frame with a later counter than large[1]'s.
    let mut planes = PyroWavePlanes::new(
        &context,
        320,
        240,
        PyroWaveChroma::Yuv444,
        PyroWavePlaneFormat::Unorm8,
    )?;
    planes.upload(&picture(
        320,
        240,
        PyroWaveChroma::Yuv444,
        PyroWavePlaneFormat::Unorm8,
        9,
    ))?;
    let mut next = encoder.encode_planes(&planes)?;
    while next.sequence() != (large[1].sequence() + 1) & 7 {
        next = encoder.encode_planes(&planes)?;
    }
    assert_eq!(decoder.decode(next.data(), 400)?, DecodeStatus::Decoded);
    let pts: Vec<u64> = take(&mut decoder)?.iter().map(|f| f.pts()).collect();
    assert_eq!(pts, vec![300, 400]);

    // Flush shows an incomplete frame too; without a policy, nothing is.
    // Small packets, so that one lost is a small share of the blocks.
    let packets: Vec<&[u8]> = large[0].packets(256).collect();
    let last = packets.last().unwrap().len();
    assert!(
        last * 20 < large[0].data().len(),
        "one packet is under 5% of the frame"
    );
    decoder.reset()?;
    for packet in &packets[..packets.len() - 1] {
        decoder.decode(packet, 500)?;
    }
    decoder.flush()?;
    assert_eq!(take(&mut decoder)?.len(), 1);

    let mut strict = Decoder::new_pyrowave(
        context.clone(),
        PyroWaveDecodeConfig::default().with_partial(None),
    )?;
    for packet in &packets[..packets.len() - 1] {
        strict.decode(packet, 600)?;
    }
    strict.flush()?;
    assert!(take(&mut strict)?.is_empty());

    // A partial frame too broken by the policy is dropped as well.
    let mut picky = Decoder::new_pyrowave(
        context.clone(),
        PyroWaveDecodeConfig::default().with_partial(Some(PyroWavePartial {
            pristine_bands: 2,
            min_ratio: 0.999,
        })),
    )?;
    for packet in &packets[..packets.len() - 1] {
        picky.decode(packet, 700)?;
    }
    picky.flush()?;
    assert!(take(&mut picky)?.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn split_halves_run_on_two_threads() -> TestResult {
    let context = context();
    let frames = encode(&context, 256, 144, PyroWaveChroma::Yuv420, 6)?;
    let decoder = Decoder::new_pyrowave(context.clone(), PyroWaveDecodeConfig::default())?;
    let (mut sink, mut source) = decoder.split();
    let data: Vec<Vec<u8>> = frames.iter().map(|f| f.data().to_vec()).collect();
    let producer = std::thread::spawn(move || -> crate::error::Result<()> {
        for (i, frame) in data.iter().enumerate() {
            sink.decode(frame, i as u64)?;
        }
        sink.finish()
    });
    let mut pts = Vec::new();
    while let Some(frame) = pollster::block_on(source.next_frame())? {
        pts.push(frame.pts());
    }
    producer.join().unwrap()?;
    assert_eq!(pts, (0..6).collect::<Vec<u64>>());
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn frames_are_shared_with_a_consumer_family() -> TestResult {
    let context = context();
    let families = unsafe {
        context
            .instance()
            .get_physical_device_queue_family_properties(context.physical_device())
    };
    let ours = [
        context.compute_queue_family(),
        context.transfer_queue_family(),
    ];
    let Some(consumer) = (0..families.len() as u32).find(|f| !ours.contains(f)) else {
        println!("no queue family besides compute and transfer: skipped");
        return Ok(());
    };
    let frames = encode(&context, 256, 144, PyroWaveChroma::Yuv420, 1)?;
    let mut decoder = Decoder::new_pyrowave(
        context.clone(),
        PyroWaveDecodeConfig::default().with_consumer_queue_family(consumer),
    )?;
    decoder.decode(frames[0].data(), 0)?;
    let frame = take(&mut decoder)?.pop().expect("one frame");
    let downloaded = YuvDownloader::new(&context)?.download(&frame)?;
    assert_eq!(downloaded.y.len(), 256 * 144);
    println!("consumer family {consumer}, besides {ours:?}");
    Ok(())
}
