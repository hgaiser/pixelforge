//! Encode raw YUV to PyroWave, and decode it back.
//!
//! Usage:
//!   cargo run -p pixelforge-tools --bin pyrowave -- encode input.yuv output.pwv \
//!       --size 1920x1080 [--chroma 420|444] [--bits 8|16] [--fps 60] \
//!       [--max-frame-bytes N | --mbps N]
//!   cargo run -p pixelforge-tools --bin pyrowave -- decode input.pwv [output.yuv] \
//!       [--bits 8|16] [--packet 1400] [--drop-every N]
//!
//! The YUV is planar, as ffmpeg's `yuv420p` and `yuv444p`, or with
//! `--bits 16` its `yuv420p16le` and `yuv444p16le`. (10-bit samples belong in
//! the high bits: convert `yuv420p10le` with `-pix_fmt yuv420p16le`.) The
//! `.pwv` file is upstream's `PWV1` format, which its `pyrowave-encode` and
//! `pyrowave-decode` write and read. `scripts/pyrowave_interop.sh` exchanges
//! files with upstream's library through this tool.
//!
//! `decode --packet N` splits each frame into packets of at most N bytes
//! before decoding, and `--drop-every N` then loses every Nth packet, to see
//! what a lossy network does to the picture.
//!
//! `PIXELFORGE_VALIDATION=1` turns on the validation layers.

use pixelforge::VideoContextBuilder;
use pixelforge::pyrowave::{
    Pwv1Header, PyroWaveChroma, PyroWaveColor, PyroWaveConfig, PyroWaveDecoder, PyroWaveEncoder,
    PyroWavePlaneFormat, PyroWavePlanes,
};
use std::io::{Read, Write};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "usage: pyrowave encode <input.yuv> <output.pwv> --size WxH [--chroma 420|444] \
                     [--bits 8|16] [--fps N] [--max-frame-bytes N | --mbps N]\n       \
                     pyrowave decode <input.pwv> [output.yuv] [--bits 8|16] [--packet N] \
                     [--drop-every N]";

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let (positional, options) = split_args(&args)?;
    let context = VideoContextBuilder::new()
        .require_pyrowave()
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    match positional.first().map(String::as_str) {
        Some("encode") if positional.len() == 3 => {
            encode(context, &positional[1], &positional[2], &options)
        }
        Some("decode") if (2..=3).contains(&positional.len()) => {
            decode(context, &positional[1], positional.get(2), &options)
        }
        _ => Err(USAGE.into()),
    }
}

/// `--name value` options.
type Options = Vec<(String, String)>;

/// Positional arguments, and `--name value` options.
fn split_args(args: &[String]) -> Result<(Vec<String>, Options)> {
    let mut positional = Vec::new();
    let mut options = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if let Some(name) = arg.strip_prefix("--") {
            let value = iter.next().ok_or(format!("--{name} needs a value"))?;
            options.push((name.to_string(), value.clone()));
        } else {
            positional.push(arg.clone());
        }
    }
    Ok((positional, options))
}

fn option<'a>(options: &'a [(String, String)], name: &str) -> Option<&'a str> {
    options
        .iter()
        .rev()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.as_str())
}

fn parse<T: std::str::FromStr>(options: &[(String, String)], name: &str) -> Result<Option<T>> {
    option(options, name)
        .map(|v| {
            v.parse()
                .map_err(|_| format!("--{name} {v}: not a number").into())
        })
        .transpose()
}

fn format_of(options: &[(String, String)]) -> Result<PyroWavePlaneFormat> {
    match option(options, "bits").unwrap_or("8") {
        "8" => Ok(PyroWavePlaneFormat::Unorm8),
        "16" => Ok(PyroWavePlaneFormat::Unorm16),
        other => Err(format!("--bits {other}: 8 or 16").into()),
    }
}

fn encode(
    context: pixelforge::VideoContext,
    input: &str,
    output: &str,
    options: &[(String, String)],
) -> Result<()> {
    let size = option(options, "size").ok_or("--size WxH is required")?;
    let (width, height) = size.split_once('x').ok_or("--size WxH")?;
    let (width, height): (u32, u32) = (width.parse()?, height.parse()?);
    let chroma = match option(options, "chroma").unwrap_or("420") {
        "420" => PyroWaveChroma::Yuv420,
        "444" => PyroWaveChroma::Yuv444,
        other => return Err(format!("--chroma {other}: 420 or 444").into()),
    };
    let format = format_of(options)?;
    let fps: u32 = parse(options, "fps")?.unwrap_or(60);
    let mut config = PyroWaveConfig::new(width, height, chroma).with_color(PyroWaveColor::SDR);
    if let Some(bytes) = parse::<usize>(options, "max-frame-bytes")? {
        config = config.with_max_frame_bytes(bytes);
    } else if let Some(mbps) = parse::<f64>(options, "mbps")? {
        config = config.with_bit_rate((mbps * 1e6) as u64, f64::from(fps));
    }

    let mut planes = PyroWavePlanes::new(&context, width, height, chroma, format)?;
    let mut encoder = PyroWaveEncoder::new(context, config)?;
    let mut reader = std::io::BufReader::new(std::fs::File::open(input)?);
    let mut writer = std::io::BufWriter::new(std::fs::File::create(output)?);
    writer.write_all(
        &Pwv1Header {
            width,
            height,
            chroma,
            color: config.color,
            frame_rate_num: fps,
            frame_rate_den: 1,
            reference_bit_depth: format.sample_size() as u8 * 8,
        }
        .to_bytes(),
    )?;

    let mut yuv = vec![0u8; planes.frame_size()];
    let (mut frames, mut bytes, mut largest) = (0usize, 0usize, 0usize);
    let mut busy = Duration::ZERO;
    while read_frame(&mut reader, &mut yuv)? {
        planes.upload(&yuv)?;
        let start = Instant::now();
        let frame = encoder.encode_planes(&planes)?;
        busy += start.elapsed();
        writer.write_all(&(frame.data().len() as u32).to_le_bytes())?;
        writer.write_all(frame.data())?;
        frames += 1;
        bytes += frame.data().len();
        largest = largest.max(frame.data().len());
    }
    writer.flush()?;
    if frames == 0 {
        return Err("no whole frame in the input".into());
    }
    println!(
        "{frames} frames of {width}x{height} {chroma:?} {format:?}: {bytes} bytes, \
         {:.1} Mbit/s at {fps} fps, largest frame {largest} of {} allowed, \
         {:.3} ms per encode (submit to read back)",
        bytes as f64 * 8.0 * f64::from(fps) / frames as f64 / 1e6,
        config.max_frame_bytes,
        busy.as_secs_f64() * 1e3 / frames as f64
    );
    Ok(())
}

/// Read one frame, or return false at the end of the input.
fn read_frame(reader: &mut impl Read, frame: &mut [u8]) -> Result<bool> {
    let mut filled = 0;
    while filled < frame.len() {
        match reader.read(&mut frame[filled..])? {
            0 if filled == 0 => return Ok(false),
            0 => return Err("the input ends inside a frame".into()),
            n => filled += n,
        }
    }
    Ok(true)
}

fn decode(
    context: pixelforge::VideoContext,
    input: &str,
    output: Option<&String>,
    options: &[(String, String)],
) -> Result<()> {
    let data = std::fs::read(input)?;
    let header = Pwv1Header::parse(&data).ok_or("not a PWV1 file")?;
    let format = format_of(options)?;
    let packet_size: Option<usize> = parse(options, "packet")?;
    let drop_every: Option<usize> = parse(options, "drop-every")?;
    let mut decoder =
        PyroWaveDecoder::new(context, header.width, header.height, header.chroma, format)?;
    let mut writer = output
        .map(|path| std::fs::File::create(path).map(std::io::BufWriter::new))
        .transpose()?;

    // A frame too broken to show repeats the one before, as a player would,
    // so the output stays in step with the input.
    let mut last: Option<Vec<u8>> = None;
    let mut offset = Pwv1Header::SIZE;
    let (mut frames, mut packets, mut dropped, mut partial) = (0usize, 0usize, 0usize, 0usize);
    let mut busy = Duration::ZERO;
    while offset + 4 <= data.len() {
        let size = u32::from_le_bytes(data[offset..offset + 4].try_into()?) as usize;
        let frame = data
            .get(offset + 4..offset + 4 + size)
            .ok_or("the file ends inside a frame")?;
        offset += 4 + size;

        // Split at block boundaries, as an encoder's packets would be.
        let pieces = match packet_size {
            Some(max) => split(frame, max),
            None => vec![frame],
        };
        for piece in pieces {
            packets += 1;
            if drop_every.is_some_and(|n| packets % n == 0) {
                dropped += 1;
                continue;
            }
            decoder.push_packet(piece)?;
        }
        if !decoder.is_ready(false) {
            if !decoder.is_ready(true) {
                println!("frame {frames}: too few packets, the last frame repeated");
                if let (Some(writer), Some(last)) = (writer.as_mut(), &last) {
                    writer.write_all(last)?;
                }
                frames += 1;
                continue;
            }
            partial += 1;
        }
        let start = Instant::now();
        let planes = decoder.decode()?;
        busy += start.elapsed();
        if let Some(writer) = writer.as_mut() {
            let yuv = planes.download()?;
            writer.write_all(&yuv)?;
            last = Some(yuv);
        }
        frames += 1;
    }
    if let Some(writer) = writer.as_mut() {
        writer.flush()?;
    }
    println!(
        "{frames} frames of {}x{} {:?}: {packets} packets, {dropped} dropped, \
         {partial} frames decoded with blocks missing, {:.3} ms per decode",
        header.width,
        header.height,
        header.chroma,
        busy.as_secs_f64() * 1e3 / frames.max(1) as f64
    );
    Ok(())
}

/// Split a frame at block boundaries into pieces of at most `max` bytes, as
/// `PyroWaveFrame::packets` does on the encoding side.
fn split(frame: &[u8], max: usize) -> Vec<&[u8]> {
    let mut pieces = Vec::new();
    let (mut start, mut offset) = (0, 0);
    while offset + 8 <= frame.len() {
        let extended = frame[offset + 3] & 0x80 != 0;
        let size = if extended {
            8
        } else {
            (usize::from(u16::from_le_bytes([frame[offset + 2], frame[offset + 3]]) & 0xfff) * 4)
                .max(8)
        };
        if offset + size - start > max && offset > start {
            pieces.push(&frame[start..offset]);
            start = offset;
        }
        offset += size;
    }
    pieces.push(&frame[start..]);
    pieces
}
