//! Acknowledged references: recovery from a loss that covers the whole
//! reference window.
//!
//! The encoder keeps a window of two references and asks for
//! acknowledgements. A simulated client acknowledges each frame that asks,
//! a few frames later (its round trip), until it loses 20 or 80 frames in a
//! row. One client also stops acknowledging for 300 frames first, so the
//! anchor expires and a new one takes its place. The invalidation that
//! follows the loss leaves nothing in the window, so the encoder has to
//! recover from the anchor, the newest frame acknowledged before the loss,
//! and not with a key frame.
//!
//! The stream is checked twice:
//!  - whole, with ffmpeg's `-err_detect explode`, frame by frame against the
//!    source: the decoder holds the references the encoder does;
//!  - without the lost frames, as a client would decode it: the frames from
//!    the recovery on are as good as those before the loss. In H.264 that is
//!    what needs the anchor to be a long-term reference, since a decoder
//!    fills the gap in `frame_num` and its sliding window drops short-term
//!    references for it.
//!
//! Ignored by default: requires a Vulkan Video device and ffmpeg. Run with
//! `cargo test --test acknowledged -- --ignored --nocapture`.

#[allow(dead_code)]
mod common;

use pixelforge::{
    BitDepth, ChromaFormat, Codec, EncodeConfig, Encoder, Frame, RateControl, VideoContextBuilder,
    YuvLayout, YuvUploader,
};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::Path;
use std::process::Command;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
/// The frames generated, for the longest scenario.
const SOURCE_FRAMES: u64 = 600;
/// Frames from a packet to its acknowledgement.
const ROUND_TRIP: u64 = 4;
/// How far below the worst frame before the loss a frame may be.
const MAX_DROP: f64 = 3.0;

/// One run of a codec.
struct Scenario {
    name: &'static str,
    frames: u64,
    /// The frames the client loses: more than the window.
    lost: Range<u64>,
    /// The frames the client does not acknowledge, as a client that turned
    /// acknowledgements off for a while.
    silent: Range<u64>,
    /// How many references a frame predicts from.
    active: Option<u32>,
    /// How many references the window holds.
    window: u32,
}

const SCENARIOS: [Scenario; 5] = [
    Scenario {
        name: "20 frames lost",
        frames: 150,
        lost: 90..110,
        silent: 0..0,
        active: None,
        window: 2,
    },
    Scenario {
        name: "20 frames lost, predicting from 1",
        frames: 150,
        lost: 90..110,
        silent: 0..0,
        active: Some(1),
        window: 2,
    },
    // More than the 64 frames an 8-bit H.265 POC can tell apart.
    Scenario {
        name: "80 frames lost",
        frames: 150,
        lost: 30..110,
        silent: 0..0,
        active: None,
        window: 2,
    },
    // No acknowledgements for longer than any anchor may stay, so it
    // expires, and then a loss across frame 512, where AV1's order hint
    // wraps, and where H.264's `frame_num` would with 8 bits: ffmpeg then
    // showed no frame after the loss.
    Scenario {
        name: "no acknowledgements for 300 frames, then 20 lost across a wrap",
        frames: 600,
        lost: 505..525,
        silent: 100..400,
        active: None,
        window: 2,
    },
    // The recovery frame drops the whole window (13 with H.264 on a device
    // with 17 DPB slots), more marking operations than one H.264 slice
    // header gets.
    Scenario {
        name: "20 frames lost from a wide window",
        frames: 150,
        lost: 90..110,
        silent: 0..0,
        active: None,
        window: 16,
    },
];

#[test]
#[ignore = "requires a Vulkan Video device and ffmpeg"]
fn acknowledged_references() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let dir = common::scratch_dir("acknowledged");
    let source = dir.join(format!("source{SOURCE_FRAMES}.yuv"));
    generate_source(&source)?;
    let mut frames = Vec::new();
    File::open(&source)?.read_to_end(&mut frames)?;

    let context = VideoContextBuilder::new()
        .app_name("Acknowledged references")
        .enable_validation(cfg!(debug_assertions))
        .build()?;

    let mut failures = Vec::new();
    for codec in [Codec::H264, Codec::H265, Codec::AV1] {
        if !context.supports_encode(codec) {
            println!("{codec:?}: skipped (encode not supported)");
            continue;
        }
        for (index, scenario) in SCENARIOS.iter().enumerate() {
            let name = format!("{codec:?}, {}", scenario.name);
            match run(&context, &dir, codec, index, scenario, &frames) {
                Ok(()) => println!("{name}: PASS"),
                Err(e) => {
                    println!("{name}: FAIL: {e}");
                    failures.push(format!("{name}: {e}"));
                }
            }
        }
    }
    if !failures.is_empty() {
        return Err(failures.join("; ").into());
    }
    Ok(())
}

fn generate_source(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if path.exists() {
        return Ok(());
    }
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!(
            "testsrc2=size={WIDTH}x{HEIGHT}:rate=30:duration={}",
            SOURCE_FRAMES / 30
        ))
        .args(["-pix_fmt", "yuv420p", "-f", "rawvideo", "-y"])
        .arg(path)
        .output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into());
    }
    Ok(())
}

fn run(
    context: &pixelforge::VideoContext,
    dir: &Path,
    codec: Codec,
    index: usize,
    scenario: &Scenario,
    frames: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let lost = scenario.lost.clone();
    // The frame encoded after the client reported the loss.
    let recovery = lost.end;
    let config = match codec {
        Codec::H264 => EncodeConfig::h264(WIDTH, HEIGHT),
        Codec::H265 => EncodeConfig::h265(WIDTH, HEIGHT),
        Codec::AV1 => EncodeConfig::av1(WIDTH, HEIGHT),
    }
    .with_rate_control(RateControl::Cqp { qp: 20 })
    .with_chroma_format(ChromaFormat::Yuv420)
    .with_bit_depth(BitDepth::Eight)
    .with_gop_size(0)
    .with_max_reference_frames(scenario.window)
    .with_acknowledged_references(true);
    let config = match scenario.active {
        Some(active) => config.with_active_reference_frames(active),
        None => config,
    };
    let mut encoder = Encoder::new(context.clone(), config)?;
    let mut uploader = YuvUploader::for_encoder(&encoder)?;
    let frame_size = (WIDTH * HEIGHT * 3 / 2) as usize;

    let mut pending = VecDeque::new();
    let mut packets = Vec::new();
    // Acknowledgements on their way: (due before frame, pts).
    let mut acknowledgements: VecDeque<(u64, u64)> = VecDeque::new();
    let mut asked = 0;

    let mut take = |packet: pixelforge::EncodedPacket,
                    acknowledgements: &mut VecDeque<(u64, u64)>| {
        if packet.asks_acknowledgement {
            asked += 1;
            if !lost.contains(&packet.pts) && !scenario.silent.contains(&packet.pts) {
                acknowledgements.push_back((packet.pts + ROUND_TRIP, packet.pts));
            }
        }
        packets.push(packet);
    };

    for i in 0..scenario.frames {
        while acknowledgements.front().is_some_and(|&(due, _)| due <= i) {
            let (_, pts) = acknowledgements.pop_front().unwrap();
            encoder.acknowledge_reference(pts);
        }
        if i == recovery && !encoder.invalidate_reference_frames(lost.start) {
            return Err("the invalidation left nothing to recover from".into());
        }
        let start = i as usize * frame_size;
        let slot = encoder.input_slot()?;
        uploader.upload_to(&slot, YuvLayout::I420, &frames[start..start + frame_size])?;
        pending.push_back(encoder.submit(Frame::input(slot))?);
        // Packets come back at once, as a streaming host takes them.
        while let Some(future) = pending.pop_front() {
            take(pollster::block_on(future)?, &mut acknowledgements);
        }
    }
    encoder.flush()?;
    drop(take);

    if asked < 5 {
        return Err(format!("only {asked} packets asked for an acknowledgement").into());
    }
    let key_frames: Vec<u64> = packets
        .iter()
        .filter(|p| p.pts > 0 && p.is_key_frame())
        .map(|p| p.pts)
        .collect();
    if !key_frames.is_empty() {
        return Err(format!("key frames after the first: {key_frames:?}").into());
    }
    let recovered: Vec<u64> = packets
        .iter()
        .filter(|p| p.is_recovery_frame)
        .map(|p| p.pts)
        .collect();
    if recovered != [recovery] {
        return Err(format!("frames {recovered:?} were marked as the recovery frame").into());
    }

    let ext = if codec == Codec::AV1 { "obu" } else { "bin" };

    // Whole: the decoder holds what the encoder does.
    let whole = dir.join(format!("whole_{codec:?}_{index}.{ext}"));
    write_stream(&whole, packets.iter())?;
    let decoded = decode(&whole, true)?;
    let shown: Vec<u64> = (0..scenario.frames).collect();
    check(&decoded, frames, &shown, lost.start, "whole stream")?;

    // As a client decodes it: without the lost frames.
    let received = dir.join(format!("received_{codec:?}_{index}.{ext}"));
    let kept = packets.iter().filter(|p| !lost.contains(&p.pts));
    write_stream(&received, kept)?;
    let decoded = decode(&received, false)?;
    let shown: Vec<u64> = (0..scenario.frames).filter(|i| !lost.contains(i)).collect();
    check(
        &decoded,
        frames,
        &shown,
        lost.start,
        "stream without the lost frames",
    )?;
    Ok(())
}

fn write_stream<'a>(
    path: &Path,
    packets: impl Iterator<Item = &'a pixelforge::EncodedPacket>,
) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    for packet in packets {
        file.write_all(&packet.data)?;
    }
    Ok(())
}

/// Decode `path` with ffmpeg into raw 4:2:0 frames.
fn decode(path: &Path, strict: bool) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut command = Command::new("ffmpeg");
    command.args(["-hide_banner", "-loglevel", "error"]);
    if strict {
        command.args(["-err_detect", "explode"]);
    }
    let output = command
        .arg("-i")
        .arg(path)
        .args(["-vf", &format!("crop={WIDTH}:{HEIGHT}:0:0")])
        .args(["-fps_mode", "passthrough", "-pix_fmt", "yuv420p"])
        .args(["-f", "rawvideo", "-"])
        .output()?;
    if !output.status.success() || (strict && !output.stderr.is_empty()) {
        return Err(format!(
            "ffmpeg decode of {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(output.stdout)
}

/// Compare the decoded frames with the source frames `shown`, and fail if a
/// frame is more than [`MAX_DROP`] below the worst before `loss`.
fn check(
    decoded: &[u8],
    source: &[u8],
    shown: &[u64],
    loss: u64,
    what: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let frame_size = (WIDTH * HEIGHT * 3 / 2) as usize;
    let count = decoded.len() / frame_size;
    if count != shown.len() {
        return Err(format!("{what}: {count} frames decoded, {} expected", shown.len()).into());
    }
    let psnr: Vec<(u64, f64)> = shown
        .iter()
        .enumerate()
        .map(|(index, &frame)| {
            let a = &decoded[index * frame_size..][..frame_size];
            let b = &source[frame as usize * frame_size..][..frame_size];
            (frame, psnr(a, b))
        })
        .collect();
    let worst_before = psnr
        .iter()
        .filter(|(frame, _)| *frame < loss)
        .map(|(_, p)| *p)
        .fold(f64::INFINITY, f64::min);
    for &(frame, p) in &psnr {
        if p < worst_before - MAX_DROP {
            return Err(format!(
                "{what}: frame {frame} has PSNR {p:.2} dB, the worst before the loss \
                 {worst_before:.2} dB"
            )
            .into());
        }
    }
    let after = psnr.iter().filter(|(frame, _)| *frame >= loss);
    let worst_after = after.map(|(_, p)| *p).fold(f64::INFINITY, f64::min);
    println!("  {what}: worst before the loss {worst_before:.2} dB, after {worst_after:.2} dB");
    Ok(())
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let squared: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
        .sum();
    if squared == 0 {
        return 100.0;
    }
    let mse = squared as f64 / a.len() as f64;
    10.0 * (255.0 * 255.0 / mse).log10()
}
