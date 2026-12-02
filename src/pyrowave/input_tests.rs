//! The shared input path into the PyroWave encoder, checked byte for byte.
//!
//! Encoding is deterministic, so a frame that reaches the encoder by
//! [`PyroWaveEncoder::submit`] must give exactly the bytes the same samples
//! give through [`PyroWaveEncoder::encode_planes`]. That checks the copy from
//! a two-plane YUV image, the colour converter's two-plane output, and the
//! swizzled views that read Cb and Cr out of one interleaved plane, which
//! would otherwise only show as a slightly wrong colour.
//!
//! Ignored by default: they need a device. Run with `cargo test --features
//! pyrowave --lib pyrowave -- --ignored --nocapture`.

use crate::test_source as source;
use ash::vk;

use super::bitstream::{PyroWaveChroma, PyroWaveColor};
use super::gpu::{Buffer, Commands, Image, Memory};
use super::input::converter_config;
use super::{PyroWaveConfig, PyroWaveEncoder, PyroWavePlaneFormat, PyroWavePlanes};
use crate::converter::{ColorConverter, ColorSpec, OutputFormat, RgbFormat};
use crate::encoder::input::SourceOwnership;
use crate::{Frame, Handoff, RgbSource, Source, SourceImage, VideoContext, VideoContextBuilder};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

fn context() -> VideoContext {
    crate::test_logging::init();
    VideoContextBuilder::new()
        .app_name("pixelforge-pyrowave-input")
        .require_pyrowave()
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()
        .expect("a device that runs PyroWave")
}

/// Every chroma format and sample size.
fn cases() -> [(PyroWaveChroma, PyroWavePlaneFormat); 4] {
    [
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm8),
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm16),
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm8),
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm16),
    ]
}

/// Planar Y, Cb, Cr from a luma plane and an interleaved chroma plane.
fn planar(luma: &[u8], chroma: &[u8], sample: usize) -> Vec<u8> {
    let mut out = luma.to_vec();
    for component in 0..2 {
        for pair in chroma.chunks_exact(2 * sample) {
            out.extend_from_slice(&pair[component * sample..(component + 1) * sample]);
        }
    }
    out
}

/// The interleaved chroma plane of planar Cb and Cr.
fn interleaved(cb: &[u8], cr: &[u8], sample: usize) -> Vec<u8> {
    cb.chunks_exact(sample)
        .zip(cr.chunks_exact(sample))
        .flat_map(|(b, r)| b.iter().chain(r).copied())
        .collect()
}

/// A test picture of each plane's size, as `upload` takes it.
fn yuv_frame(chroma: PyroWaveChroma, format: PyroWavePlaneFormat) -> Vec<u8> {
    let (cw, ch) = chroma.chroma_size(WIDTH, HEIGHT);
    let mut out = Vec::new();
    for (plane, (w, h)) in [(WIDTH, HEIGHT), (cw, ch), (cw, ch)]
        .into_iter()
        .enumerate()
    {
        for y in 0..h {
            for x in 0..w {
                let v = ((x * (3 + plane as u32) + y * 7) ^ (x / 9 * 31)) % 1024;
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

/// BGRA pixels that are never grey.
fn bgra_frame() -> Vec<u8> {
    let mut out = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            out.extend_from_slice(&[
                (x * 3 + y) as u8,
                (x ^ (y * 5)) as u8,
                (x * 7 + y * 11) as u8,
                255,
            ]);
        }
    }
    out
}

/// Check Cb and Cr of the planar 4:4:4 frame `yuv`, converted from [`bgra_frame`] to
/// full-range BT.709, against the same maths on the CPU. One code value of slack: the GPU may
/// order and fuse the float operations differently.
fn check_444_chroma(yuv: &[u8], format: PyroWavePlaneFormat) {
    let sample = format.sample_size();
    let pixels = (WIDTH * HEIGHT) as usize;
    let code = |plane: usize, i: usize| -> f64 {
        let at = (plane * pixels + i) * sample;
        match sample {
            // 10-bit samples sit in the top bits of 16.
            2 => f64::from(u16::from_le_bytes([yuv[at], yuv[at + 1]]) >> 6),
            _ => f64::from(yuv[at]),
        }
    };
    let max = if sample == 2 { 1023.0 } else { 255.0 };
    let bgra = bgra_frame();
    let mut worst = 0f64;
    for (i, px) in bgra.as_chunks::<4>().0.iter().enumerate() {
        let [b, g, r] = [px[0], px[1], px[2]].map(|v| f64::from(v) / 255.0);
        let cb = (0.5 - 0.1146 * r - 0.3854 * g + 0.5 * b).clamp(0.0, 1.0);
        let cr = (0.5 + 0.5 * r - 0.4542 * g - 0.0458 * b).clamp(0.0, 1.0);
        worst = worst
            .max((code(1, i) - (cb * max).round()).abs())
            .max((code(2, i) - (cr * max).round()).abs());
    }
    assert!(
        worst <= 1.0,
        "{format:?}: the converter's 4:4:4 chroma is {worst} code values off the model"
    );
}

/// Encode the planar frame `yuv` with a YUV encoder of `config`.
fn encode_by_planes(
    context: &VideoContext,
    config: PyroWaveConfig,
    yuv: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut planes =
        PyroWavePlanes::new(context, WIDTH, HEIGHT, config.chroma, config.input_format)?;
    planes.upload(yuv)?;
    let mut encoder = PyroWaveEncoder::new(context.clone(), config.with_source(Source::Yuv))?;
    Ok(encoder.encode_planes(&planes)?.into_data())
}

/// The two-plane format for `chroma` and `format`.
fn two_plane_format(chroma: PyroWaveChroma, format: PyroWavePlaneFormat) -> vk::Format {
    match (chroma, format) {
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm8) => {
            vk::Format::G8_B8R8_2PLANE_420_UNORM
        }
        (PyroWaveChroma::Yuv420, PyroWavePlaneFormat::Unorm16) => {
            vk::Format::G16_B16R16_2PLANE_420_UNORM
        }
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm8) => {
            vk::Format::G8_B8R8_2PLANE_444_UNORM
        }
        (PyroWaveChroma::Yuv444, PyroWavePlaneFormat::Unorm16) => {
            vk::Format::G16_B16R16_2PLANE_444_UNORM
        }
    }
}

/// Run `record` on the compute queue and wait.
fn one_shot(context: &VideoContext, record: impl FnOnce(&Commands)) -> TestResult {
    let mut commands = Commands::new(context)?;
    commands.begin()?;
    record(&commands);
    commands.submit(&[])?;
    commands.wait()?;
    Ok(())
}

fn general(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn yuv_source_images_encode_as_their_planes() -> TestResult {
    let context = context();
    // Every two-plane format, and P010, whose planes are 10 bits in 16.
    let p010 = (
        PyroWaveChroma::Yuv420,
        PyroWavePlaneFormat::Unorm16,
        vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
    );
    let formats = cases()
        .map(|(chroma, format)| (chroma, format, two_plane_format(chroma, format)))
        .into_iter()
        .chain([p010]);
    for (chroma, format, vk_format) in formats {
        let features = unsafe {
            context
                .instance()
                .get_physical_device_format_properties(context.physical_device(), vk_format)
        }
        .optimal_tiling_features;
        let needed = vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        if !features.contains(needed) {
            println!("{vk_format:?} cannot be copied on this device: skipped");
            continue;
        }

        let yuv = yuv_frame(chroma, format);
        let sample = format.sample_size();
        let (cw, ch) = chroma.chroma_size(WIDTH, HEIGHT);
        let luma_bytes = (WIDTH * HEIGHT) as usize * sample;
        let chroma_bytes = (cw * ch) as usize * sample;
        let uv = interleaved(
            &yuv[luma_bytes..luma_bytes + chroma_bytes],
            &yuv[luma_bytes + chroma_bytes..],
            sample,
        );

        // The frame as one two-plane image of the caller's.
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let image = Image::new(&context, vk_format, (WIDTH, HEIGHT), 1, 1, usage)?;
        let mut staging = Buffer::new(
            &context,
            (luma_bytes + uv.len()) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Memory::Upload,
        )?;
        staging.write(0, &yuv[..luma_bytes])?;
        staging.write(luma_bytes, &uv)?;
        one_shot(&context, |commands| {
            commands.image_barriers(&[general(image.image)]);
            let region = |aspect, offset, (width, height)| vk::BufferImageCopy {
                buffer_offset: offset as u64,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
            };
            unsafe {
                context.device().cmd_copy_buffer_to_image(
                    commands.cmd,
                    staging.buffer,
                    image.image,
                    vk::ImageLayout::GENERAL,
                    &[
                        region(vk::ImageAspectFlags::PLANE_0, 0, (WIDTH, HEIGHT)),
                        region(vk::ImageAspectFlags::PLANE_1, luma_bytes, (cw, ch)),
                    ],
                )
            };
            commands.barrier(
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ,
            );
        })?;

        let config = PyroWaveConfig::new(WIDTH, HEIGHT, chroma).with_input_format(format);
        let source = SourceImage::new(
            &context,
            image.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        let mut encoder = PyroWaveEncoder::new(context.clone(), config)?;
        let submitted = encoder.submit(Frame::image(&source))?.into_data();
        let released = source.released();
        assert_eq!(released.len(), 1, "the frame marks its read of the image");
        source.wait_released()?;

        let expected = encode_by_planes(&context, config, &yuv)?;
        assert!(
            submitted == expected,
            "{vk_format:?}: a two-plane source image encodes differently from its planes"
        );
        println!("{vk_format:?}: {} bytes, the same", submitted.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn rgb_source_images_encode_as_converting_by_hand() -> TestResult {
    let context = context();
    let pixels = bgra_frame();
    let rgb = unsafe { source::create_src_image(&context, WIDTH, HEIGHT, &pixels)? };
    for (chroma, format) in cases() {
        let config = PyroWaveConfig::new(WIDTH, HEIGHT, chroma)
            .with_input_format(format)
            .with_source(Source::Rgb(RgbSource::new(
                RgbFormat::BGRA,
                ColorSpec::Srgb,
            )));

        let source = SourceImage::new(
            &context,
            rgb.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        let mut encoder = PyroWaveEncoder::new(context.clone(), config)?;
        let submitted = encoder.submit(Frame::image(&source))?.into_data();
        assert_eq!(source.released().len(), 1);
        drop(source);

        // By hand: the same conversion into planes of the test's own, its
        // output read back, split into Y, Cb and Cr, and encoded as planes.
        let converter_config = converter_config(&config)?.unwrap();
        let output = converter_config.output_format;
        let mut converter = ColorConverter::new(context.clone(), converter_config)?;
        let (luma_format, chroma_format) = match format {
            PyroWavePlaneFormat::Unorm8 => (vk::Format::R8_UNORM, vk::Format::R8G8_UNORM),
            PyroWavePlaneFormat::Unorm16 => (vk::Format::R16_UNORM, vk::Format::R16G16_UNORM),
        };
        let chroma_size = chroma.chroma_size(WIDTH, HEIGHT);
        let usage = vk::ImageUsageFlags::TRANSFER_DST;
        let luma = Image::new(&context, luma_format, (WIDTH, HEIGHT), 1, 1, usage)?;
        let chroma_image = Image::new(&context, chroma_format, chroma_size, 1, 1, usage)?;
        one_shot(&context, |commands| {
            commands.image_barriers(&[general(luma.image), general(chroma_image.image)])
        })?;
        let ownership = SourceOwnership {
            old_layout: vk::ImageLayout::GENERAL,
            acquire_from: None,
            release_to: None,
            final_layout: vk::ImageLayout::GENERAL,
        };
        let done = converter.convert_into_planes(
            rgb.image,
            ownership,
            luma.image,
            chroma_image.image,
            &[],
            &[],
        )?;
        context.wait_point(done)?;

        let size = output.output_size(WIDTH, HEIGHT) as u64;
        let readback = Buffer::new(
            &context,
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            Memory::Readback,
        )?;
        one_shot(&context, |commands| unsafe {
            context.device().cmd_copy_buffer(
                commands.cmd,
                converter.output_buffer(),
                readback.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size,
                }],
            );
            commands.barrier(
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
        })?;
        let bytes = readback.read()?;
        let sample = format.sample_size();
        let luma_bytes = (WIDTH * HEIGHT) as usize * sample;
        // The 4:4:4 outputs start their chroma plane 4-byte aligned.
        let chroma_start = match output {
            OutputFormat::YUV444 | OutputFormat::YUV444P10 => crate::align4(luma_bytes),
            _ => luma_bytes,
        };
        let chroma_bytes = (chroma_size.0 * chroma_size.1) as usize * 2 * sample;
        let yuv = planar(
            &bytes[..luma_bytes],
            &bytes[chroma_start..chroma_start + chroma_bytes],
            sample,
        );
        // The encoder reads whatever the converter wrote, so a wrong value encodes the same
        // both ways: check the 4:4:4 chroma itself. (4:2:0 chroma is filtered over its
        // neighbours.)
        if chroma == PyroWaveChroma::Yuv444 {
            check_444_chroma(&yuv, format);
        }
        // Frames converted at 4:2:0 say where the converter put the chroma.
        let by_hand = config.with_color(PyroWaveColor {
            chroma_siting_left: chroma == PyroWaveChroma::Yuv420,
            ..config.color
        });
        let expected = encode_by_planes(&context, by_hand, &yuv)?;
        assert!(
            submitted == expected,
            "{chroma:?} {format:?}: an RGB source image encodes differently from converting it \
             by hand"
        );
        println!("{chroma:?} {format:?}: {} bytes, the same", submitted.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn frames_from_input_slots_are_refused() -> TestResult {
    let context = context();
    let mut encoder = PyroWaveEncoder::new(
        context.clone(),
        PyroWaveConfig::new(WIDTH, HEIGHT, PyroWaveChroma::Yuv420),
    )?;
    let slot = crate::encoder::frame::InputSlot {
        image: vk::Image::null(),
        encoder: 0,
        ticket: 0,
    };
    assert!(encoder.submit(Frame::input(slot)).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a device that runs PyroWave"]
fn rgb_submission_is_the_same_on_a_video_context() -> TestResult {
    let encode = |context: &VideoContext| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let rgb = unsafe { source::create_src_image(context, WIDTH, HEIGHT, &bgra_frame())? };
        let source = SourceImage::new(
            context,
            rgb.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        let config = PyroWaveConfig::new(WIDTH, HEIGHT, PyroWaveChroma::Yuv420).with_source(
            Source::Rgb(RgbSource::new(RgbFormat::BGRA, ColorSpec::Srgb)),
        );
        let mut encoder = PyroWaveEncoder::new(context.clone(), config)?;
        Ok(encoder.submit(Frame::image(&source))?.into_data())
    };
    let compute_only = encode(&context())?;
    let Ok(video) = VideoContextBuilder::new()
        .require_pyrowave()
        .require_encode(crate::Codec::H264)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()
    else {
        println!("no H.264 encoder on this device: skipped");
        return Ok(());
    };
    assert!(encode(&video)? == compute_only);
    Ok(())
}
