//! H.264, H.265, and AV1 level verification.
//!
//! Encodes streams that ask for 16 references and checks, with ffmpeg's
//! `trace_headers` (and direct OBU parsing for AV1), that H.264 and H.265 give
//! a DPB that their level allows (H.264 A.3.1, H.265 A.4.2), and that H.265
//! and AV1 give the level that the stream's size and frame rate need. Strict
//! decoders (Apple VideoToolbox, Chromium's WebCodecs AV1 validator) reject
//! streams that violate their declared level.
//!
//! Ignored by default: requires a Vulkan Video device and ffmpeg. Run with
//! `cargo test -- --ignored`.

#[allow(dead_code)]
mod common;

use pixelforge::{
    BitDepth, ChromaFormat, Codec, EncodeConfig, Encoder, Frame, RateControl, VideoContextBuilder,
    YuvLayout, YuvUploader,
};
use std::fs::File;
use std::io::Write;
use std::process::Command;

const FRAMES: u64 = 4;

struct Case {
    codec: Codec,
    width: u32,
    height: u32,
    frame_rate: u32,
    /// The level the SPS must give, as its `level_idc` or
    /// `general_level_idc`. `None` where it depends on the highest level the
    /// device encodes.
    level_idc: Option<u32>,
}

const fn case(codec: Codec, width: u32, height: u32, frame_rate: u32, level: Option<u32>) -> Case {
    Case {
        codec,
        width,
        height,
        frame_rate,
        level_idc: level,
    }
}

#[test]
#[ignore = "requires a Vulkan Video device and ffmpeg"]
fn levels() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();

    let context = VideoContextBuilder::new()
        .app_name("Level verification")
        .enable_validation(cfg!(debug_assertions))
        .build()?;

    let dir = common::scratch_dir("levels");
    // H.265 `general_level_idc` is 30 times the level. 4K at 120 fps needs
    // level 5.2 for its sample rate. AV1 uses `seq_level_idx` from Annex A.3.
    let cases = [
        case(Codec::H264, 1920, 1080, 120, None),
        case(Codec::H264, 3840, 2160, 60, None),
        case(Codec::H264, 3840, 2160, 120, None),
        case(Codec::H265, 1920, 1080, 120, Some(153)),
        case(Codec::H265, 2736, 1260, 120, Some(153)),
        case(Codec::H265, 3840, 2160, 80, Some(156)),
        case(Codec::H265, 3840, 2160, 120, Some(156)),
        case(Codec::AV1, 1920, 1200, 60, Some(9)),
        case(Codec::AV1, 1920, 1080, 120, Some(12)),
        case(Codec::AV1, 3840, 2160, 60, Some(13)),
        case(Codec::AV1, 3840, 2160, 120, Some(14)),
    ];

    let mut failures = Vec::new();
    for case in &cases {
        let name = format!(
            "{:?} {}x{}@{}",
            case.codec, case.width, case.height, case.frame_rate
        );
        if !context.supports_encode(case.codec) {
            println!("{name}: skipped (encode not supported)");
            continue;
        }
        match run_case(&context, &dir, case) {
            Ok(summary) => println!("{name}: PASS ({summary})"),
            Err(e) => {
                println!("{name}: FAIL: {e}");
                failures.push(format!("{name}: {e}"));
            }
        }
    }
    if !failures.is_empty() {
        return Err(format!("level verification failed: {}", failures.join("; ")).into());
    }
    Ok(())
}

/// Encode `case` and check its SPS. Returns what the SPS gives.
fn run_case(
    context: &pixelforge::VideoContext,
    dir: &std::path::Path,
    case: &Case,
) -> Result<String, Box<dyn std::error::Error>> {
    let output = dir.join(format!(
        "{:?}_{}x{}_{}.bin",
        case.codec, case.width, case.height, case.frame_rate
    ));

    let config = match case.codec {
        Codec::H264 => EncodeConfig::h264(case.width, case.height),
        Codec::H265 => EncodeConfig::h265(case.width, case.height),
        Codec::AV1 => EncodeConfig::av1(case.width, case.height),
    }
    .with_rate_control(RateControl::Cqp { qp: 30 })
    .with_chroma_format(ChromaFormat::Yuv420)
    .with_bit_depth(BitDepth::Eight)
    .with_frame_rate(case.frame_rate, 1)
    .with_gop_size(0)
    .with_max_reference_frames(16)
    .with_active_reference_frames(1);
    let mut encoder = Encoder::new(context.clone(), config)?;
    let mut uploader = YuvUploader::for_encoder(&encoder)?;

    let luma = (case.width * case.height) as usize;
    let chroma = (case.width.div_ceil(2) * case.height.div_ceil(2)) as usize;
    let mut file = File::create(&output)?;
    let mut keyframe = None;
    for i in 0..FRAMES {
        // A flat picture whose brightness changes, so each frame predicts.
        let mut yuv = vec![(64 + 32 * i) as u8; luma];
        yuv.resize(luma + 2 * chroma, 128);
        let slot = encoder.input_slot()?;
        uploader.upload_to(&slot, YuvLayout::I420, &yuv)?;
        let packet = pollster::block_on(encoder.submit(Frame::input(slot))?)?;
        if keyframe.is_none() && packet.is_key_frame() {
            keyframe = Some(packet.data.clone());
        }
        file.write_all(&packet.data)?;
    }
    encoder.flush()?;
    drop(file);

    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg.args(["-hide_banner", "-loglevel", "trace"]);
    if case.codec == Codec::AV1 {
        ffmpeg.args(["-f", "obu"]);
    }
    let trace = ffmpeg
        .arg("-i")
        .arg(&output)
        .args(["-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"])
        .output()?;
    let log = String::from_utf8_lossy(&trace.stderr);

    if case.codec == Codec::AV1 {
        let keyframe = keyframe.ok_or("no AV1 key frame emitted")?;
        let seq_level_idx = verify_av1_keyframe(&keyframe, case.width, case.height)?;
        let traced_level =
            traced_value(&log, "seq_level_idx[0]").ok_or("no seq_level_idx[0] in the AV1 trace")?;
        let summary = format!("seq_level_idx[0] {seq_level_idx}");
        if traced_level != seq_level_idx {
            return Err(format!("{summary}: trace_headers reported {traced_level}").into());
        }
        if let Some(expected) = case.level_idc
            && seq_level_idx != expected
        {
            return Err(format!("{summary}: expected seq_level_idx[0] {expected}").into());
        }
        return Ok(summary);
    }

    let (level_name, dpb_name) = match case.codec {
        Codec::H264 => ("level_idc", "max_dec_frame_buffering"),
        _ => ("general_level_idc", "sps_max_dec_pic_buffering_minus1[0]"),
    };
    let level_idc = traced_value(&log, level_name).ok_or("no level in the trace")?;
    let dpb = traced_value(&log, dpb_name).ok_or("no DPB size in the trace")?;
    let summary = format!("{level_name} {level_idc}, {dpb_name} {dpb}");

    if let Some(expected) = case.level_idc
        && level_idc != expected
    {
        return Err(format!("{summary}: expected level_idc {expected}").into());
    }
    let allowed = match case.codec {
        Codec::H264 => h264_max_dpb_frames(case.width, case.height, level_idc),
        _ => h265_max_dpb_size(case.width, case.height, level_idc).map(|size| size - 1),
    }
    .ok_or_else(|| format!("{summary}: unknown level"))?;
    if dpb > allowed {
        return Err(format!("{summary}: the level allows {allowed}").into());
    }
    match case.codec {
        Codec::H264 => {
            let timing_present = traced_value(&log, "timing_info_present_flag")
                .ok_or("no timing_info_present_flag")?;
            if timing_present != 1 {
                return Err(format!(
                    "{summary}: expected timing_info_present_flag=1, got {timing_present}"
                )
                .into());
            }
            let num_units =
                traced_value(&log, "num_units_in_tick").ok_or("no num_units_in_tick")?;
            let time_scale = traced_value(&log, "time_scale").ok_or("no time_scale")?;
            if num_units == 0 || time_scale != case.frame_rate * 2 * num_units {
                return Err(format!(
                    "{summary}: expected H.264 timing {}/{} (2*fps), got time_scale={time_scale} num_units={num_units}",
                    case.frame_rate * 2,
                    1
                )
                .into());
            }
        }
        Codec::H265 => {
            for (flag, units_key, scale_key) in [
                (
                    "vui_timing_info_present_flag",
                    "vui_num_units_in_tick",
                    "vui_time_scale",
                ),
                (
                    "vps_timing_info_present_flag",
                    "vps_num_units_in_tick",
                    "vps_time_scale",
                ),
            ] {
                let present = traced_value(&log, flag)
                    .ok_or_else(|| format!("{summary}: no {flag} in trace"))?;
                if present != 1 {
                    return Err(format!("{summary}: expected {flag}=1, got {present}").into());
                }
                let units = traced_value(&log, units_key)
                    .ok_or_else(|| format!("{summary}: no {units_key} in trace"))?;
                let scale = traced_value(&log, scale_key)
                    .ok_or_else(|| format!("{summary}: no {scale_key} in trace"))?;
                if units == 0 || scale != case.frame_rate * units {
                    return Err(format!(
                        "{summary}: expected {scale_key}/{units_key} = {}/1, got {scale}/{units}",
                        case.frame_rate
                    )
                    .into());
                }
            }
        }
        Codec::AV1 => {}
    }
    Ok(summary)
}

/// H.264 `MaxDpbFrames` (A.3.1) for a `level_idc` of 10 times the level.
fn h264_max_dpb_frames(width: u32, height: u32, level_idc: u32) -> Option<u32> {
    let max_dpb_mbs = match level_idc {
        40 => 32_768,
        41 => 32_768,
        42 => 34_816,
        50 => 110_400,
        51 | 52 => 184_320,
        60..=62 => 696_320,
        _ => return None,
    };
    let frame_mbs = width.div_ceil(16) * height.div_ceil(16);
    Some((max_dpb_mbs / frame_mbs).min(16))
}

/// H.265 `MaxDpbSize` (A.4.2) for a `general_level_idc` of 30 times the
/// level, with the picture aligned to the encoder's 32x32 coding blocks.
fn h265_max_dpb_size(width: u32, height: u32, level_idc: u32) -> Option<u32> {
    let max_luma_ps: u64 = match level_idc {
        120 | 123 => 2_228_224,
        150 | 153 | 156 => 8_912_896,
        180 | 183 | 186 => 35_651_584,
        _ => return None,
    };
    let luma_ps = u64::from(width.next_multiple_of(32)) * u64::from(height.next_multiple_of(32));
    Some(if luma_ps <= max_luma_ps >> 2 {
        16
    } else if luma_ps <= max_luma_ps >> 1 {
        12
    } else if luma_ps <= (3 * max_luma_ps) >> 2 {
        8
    } else {
        6
    })
}

/// Parse an AV1 key frame's OBUs and verify it starts with a temporal
/// delimiter, has a sequence header whose `seq_level_idx[0]` allows
/// `width` x `height`, and carries a `KEY_FRAME` (`show_existing_frame == 0`).
/// Returns `seq_level_idx[0]`.
fn verify_av1_keyframe(
    data: &[u8],
    width: u32,
    height: u32,
) -> Result<u32, Box<dyn std::error::Error>> {
    const OBU_SEQUENCE_HEADER: u8 = 1;
    const OBU_TEMPORAL_DELIMITER: u8 = 2;
    const OBU_FRAME_HEADER: u8 = 3;
    const OBU_FRAME: u8 = 6;

    let mut pos = 0usize;
    let mut first_obu = None;
    let mut seq_level_idx = None;
    let mut saw_key_frame = false;

    while pos < data.len() {
        let header = data[pos];
        pos += 1;
        let obu_type = (header >> 3) & 0x0f;
        let has_extension = (header >> 2) & 1 != 0;
        let has_size = (header >> 1) & 1 != 0;
        if has_extension {
            pos = pos.checked_add(1).ok_or("truncated AV1 OBU extension")?;
        }
        let size = if has_size {
            let (value, len) = read_leb128(&data[pos..])?;
            pos += len;
            value
        } else {
            data.len() - pos
        };
        let end = pos.checked_add(size).ok_or("truncated AV1 OBU payload")?;
        let payload = data.get(pos..end).ok_or("truncated AV1 OBU payload")?;
        pos = end;

        first_obu.get_or_insert(obu_type);
        match obu_type {
            OBU_SEQUENCE_HEADER => {
                let mut bits = BitReader::new(payload);
                let _profile = bits.read(3)?;
                let _still_picture = bits.read(1)?;
                let reduced = bits.read(1)? != 0;
                let level = if reduced {
                    bits.read(5)?
                } else {
                    if bits.read(1)? != 0 {
                        // timing_info_present_flag
                        return Err("unexpected timing_info in AV1 sequence header".into());
                    }
                    let _initial_display_delay_present = bits.read(1)?;
                    let _op_cnt_minus_1 = bits.read(5)?;
                    let _idc = bits.read(12)?;
                    let level = bits.read(5)?;
                    if level > 7 {
                        let _tier = bits.read(1)?;
                    }
                    level
                };
                seq_level_idx = Some(level);
            }
            OBU_FRAME_HEADER | OBU_FRAME => {
                let mut bits = BitReader::new(payload);
                let show_existing_frame = bits.read(1)?;
                let frame_type = bits.read(2)?;
                if show_existing_frame == 0 && frame_type == 0 {
                    saw_key_frame = true;
                }
            }
            _ => {}
        }
    }

    if first_obu != Some(OBU_TEMPORAL_DELIMITER) {
        return Err(format!("expected leading OBU_TEMPORAL_DELIMITER, got {first_obu:?}").into());
    }
    let level = seq_level_idx.ok_or("no OBU_SEQUENCE_HEADER in AV1 key frame")?;
    let max_pic_size =
        av1_max_pic_size(level).ok_or_else(|| format!("unknown AV1 seq_level_idx {level}"))?;
    let pic_size = u64::from(width) * u64::from(height);
    if pic_size > max_pic_size {
        return Err(format!(
            "AV1 seq_level_idx {level} allows MaxPicSize {max_pic_size}, smaller than {width}x{height} ({pic_size})"
        )
        .into());
    }
    if !saw_key_frame {
        return Err("no KEY_FRAME OBU in AV1 key frame packet".into());
    }
    Ok(level)
}

fn av1_max_pic_size(seq_level_idx: u32) -> Option<u64> {
    Some(match seq_level_idx {
        0 => 147_456,
        1 => 278_784,
        4 => 665_856,
        5 => 1_065_024,
        8 | 9 => 2_359_296,
        12..=15 => 8_912_896,
        16..=19 => 35_651_584,
        _ => return None,
    })
}

fn read_leb128(data: &[u8]) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let mut value = 0usize;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= usize::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            return Ok((value, i + 1));
        }
    }
    Err("invalid LEB128 in AV1 OBU".into())
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read(&mut self, count: usize) -> Result<u32, Box<dyn std::error::Error>> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *self
                .data
                .get(self.bit_pos / 8)
                .ok_or("truncated AV1 OBU bitstream")?;
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            value = (value << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Ok(value)
    }
}

/// The value of the last `name` in a `trace_headers` log. Its lines end with
/// `name <bits> = <value>`.
fn traced_value(log: &str, name: &str) -> Option<u32> {
    log.lines().rev().find_map(|line| {
        let (left, value) = line.rsplit_once('=')?;
        left.split_whitespace()
            .any(|word| word == name)
            .then(|| value.trim().parse().ok())?
    })
}
