//! Pixelforge on a device the caller created, from an instance that asked for
//! Vulkan 1.1.
//!
//! An application that shares its device with pixelforge chose that device's
//! API version for its own reasons, and plenty choose less than 1.3. On such a
//! device the core 1.2 and 1.3 entry points are null, so anything pixelforge
//! reaches that way crashes. These tests build exactly that device, hand
//! pixelforge a spare queue where the hardware has one, and check the output
//! against a context pixelforge created itself on the same GPU.

use ash::vk;
use ash::vk::TaggedStructure;
#[allow(dead_code)]
mod common;
use common::decode_stream;
use common::source::create_src_image;

use pixelforge::decoder::{DecodeConfig, Decoder};
use pixelforge::encoder::Codec;
use pixelforge::vulkan::{DeviceQueue, DeviceRequirements, VideoContext, VideoContextBuilder};
use pixelforge::{
    BFrameSupport, BitDepth, ChromaFormat, ColorSpec, ConversionPreference, EncodeConfig, Encoder,
    Frame, Handoff, RateControl, RgbFormat, RgbSource, Source, SourceImage, TimelinePoint,
};

/// An instance and device the test owns, destroyed on drop after everything
/// built on them.
struct AppDevice {
    entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
}

impl Drop for AppDevice {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn validation_requested() -> bool {
    std::env::var("PIXELFORGE_VALIDATION").is_ok()
}

/// Create a Vulkan 1.1 instance, with validation when asked for.
fn instance_1_1() -> Result<(ash::Entry, ash::Instance), Box<dyn std::error::Error>> {
    let entry = unsafe { ash::Entry::load()? };
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"pixelforge-adopted-test")
        .api_version(vk::API_VERSION_1_1);
    let validation = c"VK_LAYER_KHRONOS_validation";
    let has_validation = unsafe { entry.enumerate_instance_layer_properties()? }
        .iter()
        .any(|l| unsafe { std::ffi::CStr::from_ptr(l.layer_name.as_ptr()) } == validation);
    let layers = if validation_requested() && has_validation {
        vec![validation.as_ptr()]
    } else {
        Vec::new()
    };
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers);
    let instance = unsafe { entry.create_instance(&info, None)? };
    Ok((entry, instance))
}

/// Create the application's device from `reqs`, keeping queue 0 of every
/// family for itself wherever the family has a second queue.
fn create_app_device(
    entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    reqs: &DeviceRequirements,
) -> Result<AppDevice, Box<dyn std::error::Error>> {
    let family_props =
        unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let priorities = [1.0f32; 2];
    let queue_infos: Vec<vk::DeviceQueueCreateInfo> = reqs
        .queue_families
        .iter()
        .map(|&f| {
            let count = family_props[f as usize].queue_count.min(2) as usize;
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(f)
                .queue_priorities(&priorities[..count])
        })
        .collect();
    let ext_ptrs: Vec<_> = reqs.extensions.iter().map(|e| e.as_ptr()).collect();

    // The per-feature structs, since this device is not 1.3: the promoted
    // struct types are the same types under their extension names.
    let features = reqs.features;
    let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default()
        .synchronization2(features.synchronization2);
    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default()
        .timeline_semaphore(features.timeline_semaphore);
    let mut ycbcr = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
        .sampler_ycbcr_conversion(features.sampler_ycbcr_conversion);
    let mut ycbcr_444 =
        vk::PhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT::default().ycbcr2plane444_formats(true);
    let mut av1 = vk::PhysicalDeviceVideoEncodeAV1FeaturesKHR::default().video_encode_av1(true);
    let mut unified = vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR::default()
        .unified_image_layouts(true)
        .unified_image_layouts_video(true);
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&ext_ptrs)
        .push(&mut sync2)
        .push(&mut timeline)
        .push(&mut ycbcr);
    if features.ycbcr_2plane_444_formats {
        info = info.push(&mut ycbcr_444);
    }
    if features.video_encode_av1 {
        info = info.push(&mut av1);
    }
    if reqs.unified_image_layouts {
        info = info.push(&mut unified);
    }
    #[cfg(feature = "pyrowave")]
    let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default()
        .shader_float16(features.shader_float16);
    #[cfg(feature = "pyrowave")]
    let mut storage8 = vk::PhysicalDevice8BitStorageFeatures::default()
        .storage_buffer8_bit_access(features.storage_buffer8_bit_access);
    #[cfg(feature = "pyrowave")]
    let mut storage16 = vk::PhysicalDevice16BitStorageFeatures::default()
        .storage_buffer16_bit_access(features.storage_buffer16_bit_access);
    #[cfg(feature = "pyrowave")]
    let mut subgroup_size = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
        .subgroup_size_control(features.subgroup_size_control)
        .compute_full_subgroups(features.compute_full_subgroups);
    #[cfg(feature = "pyrowave")]
    let core = vk::PhysicalDeviceFeatures {
        shader_int16: features.shader_int16.into(),
        shader_storage_image_write_without_format: features
            .shader_storage_image_write_without_format
            .into(),
        ..Default::default()
    };
    #[cfg(feature = "pyrowave")]
    if features.shader_float16 {
        info = info
            .push(&mut float16)
            .push(&mut storage8)
            .push(&mut storage16)
            .push(&mut subgroup_size)
            .enabled_features(&core);
    }
    let device = unsafe { instance.create_device(physical_device, &info, None)? };
    Ok(AppDevice {
        entry,
        instance,
        physical_device,
        device,
    })
}

/// The last queue this test created in `family`: a spare where there are two.
fn spare(app: &AppDevice, family: u32) -> DeviceQueue {
    let props = unsafe {
        app.instance
            .get_physical_device_queue_family_properties(app.physical_device)
    };
    DeviceQueue::new(family, props[family as usize].queue_count.min(2) - 1)
}

/// Decode `stream` on `context` and read every frame back.
fn decode_all(
    context: &VideoContext,
    stream: &[u8],
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let mut readback = pixelforge::YuvDownloader::new(context)?;
    let mut decoder = Decoder::new(
        context.clone(),
        DecodeConfig::new(Codec::H264).with_byte_stream(),
    )?;
    let mut frames = Vec::new();
    decode_stream(&mut decoder, stream, |frame| {
        let data = readback.download(&frame)?;
        frames.push([data.y, data.uv].concat());
        Ok(())
    })?;
    drop(decoder);
    drop(readback);
    Ok(frames)
}

/// The GPU a context pixelforge created for itself would pick, found on
/// `instance` by name so an adopted context can be compared against it.
fn same_gpu(instance: &ash::Instance, own: &VideoContext) -> vk::PhysicalDevice {
    let name = own.device_properties().device_name;
    unsafe { instance.enumerate_physical_devices() }
        .expect("physical devices")
        .into_iter()
        .find(|&pd| unsafe { instance.get_physical_device_properties(pd) }.device_name == name)
        .expect("the GPU the own context used")
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn decode_on_a_vulkan_1_1_device() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let stream = std::fs::read("tests/data/bframes.264")?;

    let own = VideoContextBuilder::new()
        .enable_validation(validation_requested())
        .require_decode(Codec::H264)
        .build()?;
    let expected = decode_all(&own, &stream)?;

    let (entry, instance) = instance_1_1()?;
    let builder = VideoContextBuilder::new().require_decode(Codec::H264);
    let physical_device = same_gpu(&instance, &own);
    drop(own);
    let reqs = builder.device_requirements(&entry, &instance, physical_device)?;
    let app = create_app_device(entry, instance, physical_device, &reqs)?;

    let mut builder = builder
        .with_decode_queue(spare(&app, reqs.queues.decode.unwrap()))
        .with_transfer_queue(spare(&app, reqs.queues.transfer))
        .with_compute_queue(spare(&app, reqs.queues.compute));
    if reqs.unified_image_layouts {
        builder = builder.declare_unified_image_layouts();
    }
    let context = builder.build_from_existing(
        app.entry.clone(),
        app.instance.clone(),
        app.physical_device,
        app.device.clone(),
    )?;
    let actual = decode_all(&context, &stream)?;
    drop(context);

    assert_eq!(actual.len(), expected.len(), "frame count");
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert!(a == e, "frame {i} differs from the own-context decode");
    }
    Ok(())
}

/// The owner given to an adopted context lives as long as the context's last
/// clone, and locking all its queues covers a device-wide wait.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn an_adopted_context_keeps_its_device_owner() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let own = VideoContextBuilder::new()
        .enable_validation(validation_requested())
        .require_decode(Codec::H264)
        .build()?;
    let (entry, instance) = instance_1_1()?;
    let builder = VideoContextBuilder::new().require_decode(Codec::H264);
    let physical_device = same_gpu(&instance, &own);
    drop(own);
    let reqs = builder.device_requirements(&entry, &instance, physical_device)?;
    let app = std::sync::Arc::new(create_app_device(entry, instance, physical_device, &reqs)?);

    let mut builder = builder
        .with_decode_queue(spare(&app, reqs.queues.decode.unwrap()))
        .with_transfer_queue(spare(&app, reqs.queues.transfer))
        .with_compute_queue(spare(&app, reqs.queues.compute))
        .with_device_owner(app.clone());
    if reqs.unified_image_layouts {
        builder = builder.declare_unified_image_layouts();
    }
    let context = builder.build_from_existing(
        app.entry.clone(),
        app.instance.clone(),
        app.physical_device,
        app.device.clone(),
    )?;
    let clone = context.clone();
    drop(context);
    assert_eq!(std::sync::Arc::strong_count(&app), 2);

    let queue = clone.transfer_queue();
    {
        let _held = clone.lock_all_queues();
        unsafe { app.device.device_wait_idle()? };
    }
    // The guard is gone, so the context's own queue calls run again.
    unsafe { clone.wait_queue_idle(queue)? };

    drop(clone);
    assert_eq!(std::sync::Arc::strong_count(&app), 1);
    Ok(())
}

const ENCODE_WIDTH: u32 = 320;
const ENCODE_HEIGHT: u32 = 240;
const ENCODE_FRAMES: u32 = 8;

/// A BGRA frame that moves with `n`, so the encoder has motion to code.
fn moving_frame(n: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((ENCODE_WIDTH * ENCODE_HEIGHT * 4) as usize);
    for y in 0..ENCODE_HEIGHT {
        for x in 0..ENCODE_WIDTH {
            let (sx, sy) = (x + n * 3, y + n);
            let r = (sx ^ sy) as u8;
            let g = sx.wrapping_mul(2).wrapping_add(sy) as u8;
            let b = (sy * 3) as u8;
            data.extend_from_slice(&[b, g, r, 255]);
        }
    }
    data
}

/// How [`encode_all`] orders each frame against the caller's rendering.
#[derive(Clone, Copy, PartialEq)]
enum Wait {
    /// Each frame is submitted once rendered, and its source is waited for
    /// on the CPU before the next one.
    Cpu,
    /// Each frame waits on the GPU for a point the caller signals only after
    /// the submission: the conversion has to wait for it, and nothing waits
    /// on the CPU until the packets are collected.
    Gpu,
}

/// Encode `ENCODE_FRAMES` RGB frames as H.264 on `context`, the way a capture
/// pipeline would: the encoder converts each one with the colour converter's
/// shader, straight into its input image.
///
/// With `b_frames`, some frames are encoded later than they are submitted,
/// in an order of their own: the submissions and their waits have to hold
/// for that too.
fn encode_all(
    context: &VideoContext,
    wait: Wait,
    b_frames: u32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let device = context.device();
    let mut encoder = Encoder::new(
        context.clone(),
        EncodeConfig::h264(ENCODE_WIDTH, ENCODE_HEIGHT)
            .with_rate_control(RateControl::Cqp { qp: 22 })
            .with_frame_rate(30, 1)
            .with_b_frames(b_frames)
            .with_source(Source::Rgb(RgbSource::new(
                RgbFormat::BGRA,
                ColorSpec::Srgb,
            )))
            .with_conversion(ConversionPreference::Shader),
    )?;

    // Stands in for the caller's own rendering: each frame waits for a value
    // the "renderer" signals once the frame is ready. The KHR entry points,
    // since the adopted device is Vulkan 1.1.
    let timeline_fns = ash::khr::timeline_semaphore::Device::load(context.instance(), device);
    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let rendered = unsafe {
        device.create_semaphore(
            &vk::SemaphoreCreateInfo::default().push(&mut type_info),
            None,
        )?
    };

    // Every source stays alive until the end. The images are dropped after
    // their `SourceImage`s, which wait for the frames that read them.
    let mut images = Vec::new();
    let mut sources = Vec::new();
    let mut pending = Vec::new();
    for n in 0..ENCODE_FRAMES {
        let image =
            unsafe { create_src_image(context, ENCODE_WIDTH, ENCODE_HEIGHT, &moving_frame(n))? };
        let source = SourceImage::new(
            context,
            image.image,
            Handoff::Device {
                layout: vk::ImageLayout::GENERAL,
            },
        )?;
        let future = match wait {
            Wait::Cpu => {
                let future = encoder.submit(Frame::image(&source))?;
                source.wait_released()?;
                future
            }
            Wait::Gpu => {
                let ready = TimelinePoint::new(rendered, u64::from(n) + 1);
                let future = encoder.submit(Frame::image(&source).wait(&[ready]))?;
                // Signalled only after the frame was submitted, so it really
                // has to wait.
                unsafe {
                    timeline_fns.signal_semaphore(
                        &vk::SemaphoreSignalInfo::default()
                            .semaphore(rendered)
                            .value(ready.value),
                    )?
                };
                future
            }
        };
        images.push(image);
        sources.push(source);
        pending.push(future);
    }
    // The last B-frames wait for a reference frame that does not come.
    encoder.flush()?;
    let mut stream = Vec::new();
    for future in pending {
        stream.extend_from_slice(&pollster::block_on(future)?.data);
    }
    drop(sources);
    drop(encoder);
    drop(images);
    unsafe { device.destroy_semaphore(rendered, None) };
    Ok(stream)
}

/// The B-frame counts to encode with: none, and two where the device can.
fn b_frame_counts(context: &VideoContext) -> Vec<u32> {
    let support = context.supports_b_frames(Codec::H264, ChromaFormat::Yuv420, BitDepth::Eight);
    if support == BFrameSupport::None {
        vec![0]
    } else {
        vec![0, 2]
    }
}

/// Luma PSNR between two NV12 frames of the encode size.
fn luma_psnr(a: &[u8], b: &[u8]) -> f64 {
    let n = (ENCODE_WIDTH * ENCODE_HEIGHT) as usize;
    let mse = a[..n]
        .iter()
        .zip(&b[..n])
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>()
        / n as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn encode_on_a_vulkan_1_1_device() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let own = VideoContextBuilder::new()
        .enable_validation(validation_requested())
        .require_encode(Codec::H264)
        .require_decode(Codec::H264)
        .build()?;
    // Without B-frames, and with them where the device has them.
    let b_frame_counts = b_frame_counts(&own);
    let mut expected = Vec::new();
    for &b_frames in &b_frame_counts {
        expected.push(encode_all(&own, Wait::Cpu, b_frames)?);
    }

    let (entry, instance) = instance_1_1()?;
    let builder = VideoContextBuilder::new().require_encode(Codec::H264);
    let physical_device = same_gpu(&instance, &own);
    let reqs = builder.device_requirements(&entry, &instance, physical_device)?;
    assert!(
        reqs.extensions.contains(&ash::khr::push_descriptor::NAME),
        "the converter needs push descriptors, which every driver this runs on has"
    );
    let app = create_app_device(entry, instance, physical_device, &reqs)?;
    let context = builder
        .with_encode_queue(spare(&app, reqs.queues.encode.unwrap()))
        .with_transfer_queue(spare(&app, reqs.queues.transfer))
        .with_compute_queue(spare(&app, reqs.queues.compute))
        .build_from_existing(
            app.entry.clone(),
            app.instance.clone(),
            app.physical_device,
            app.device.clone(),
        )?;
    let mut actual = Vec::new();
    for &b_frames in &b_frame_counts {
        actual.push(encode_all(&context, Wait::Gpu, b_frames)?);
    }
    drop(context);

    // Both streams decoded by the same decoder, so any difference is the
    // encode's, or the handoff's: an encode that did not wait for its
    // conversion would pick up the previous frame or a half-written one, far
    // below the floor here. The floor is not equality because not every
    // encoder is reproducible: RADV gives bit-identical streams, while ANV has
    // been seen as low as 47 dB between two runs of the same synchronous path.
    for ((expected, actual), b_frames) in expected.iter().zip(&actual).zip(&b_frame_counts) {
        let expected_frames = decode_all(&own, expected)?;
        let actual_frames = decode_all(&own, actual)?;
        assert_eq!(actual_frames.len(), ENCODE_FRAMES as usize, "frame count");
        assert_eq!(expected_frames.len(), actual_frames.len(), "frame count");
        let psnrs: Vec<f64> = actual_frames
            .iter()
            .zip(&expected_frames)
            .map(|(a, e)| luma_psnr(a, e))
            .collect();
        println!(
            "adopted vs own encode, {b_frames} B-frames, luma PSNR per frame: {:?}; streams \
             bit-identical: {}",
            psnrs,
            actual == expected
        );
        for (i, psnr) in psnrs.iter().enumerate() {
            assert!(
                *psnr >= 40.0,
                "{b_frames} B-frames, frame {i}: {psnr:.2} dB against the own-context encode"
            );
        }
    }
    Ok(())
}

/// One adopted device that both encodes and decodes: what it encodes decodes
/// on it to what a context pixelforge created decodes from the same stream.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn encode_and_decode_on_one_adopted_device() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let own = VideoContextBuilder::new()
        .enable_validation(validation_requested())
        .require_encode(Codec::H264)
        .require_decode(Codec::H264)
        .build()?;

    let (entry, instance) = instance_1_1()?;
    let physical_device = same_gpu(&instance, &own);
    assert!(
        VideoContextBuilder::new()
            .device_requirements(&entry, &instance, physical_device)
            .is_err(),
        "requirements without a codec"
    );
    let builder = VideoContextBuilder::new()
        .require_encode(Codec::H264)
        .require_decode(Codec::H264);
    let reqs = builder.device_requirements(&entry, &instance, physical_device)?;
    for name in [
        ash::khr::video_encode_h264::NAME,
        ash::khr::video_decode_h264::NAME,
    ] {
        assert!(reqs.extensions.contains(&name), "{name:?} is missing");
    }
    let app = create_app_device(entry, instance, physical_device, &reqs)?;
    let mut builder = builder
        .with_encode_queue(spare(&app, reqs.queues.encode.unwrap()))
        .with_decode_queue(spare(&app, reqs.queues.decode.unwrap()))
        .with_transfer_queue(spare(&app, reqs.queues.transfer))
        .with_compute_queue(spare(&app, reqs.queues.compute));
    if reqs.unified_image_layouts {
        builder = builder.declare_unified_image_layouts();
    }
    let context = builder.build_from_existing(
        app.entry.clone(),
        app.instance.clone(),
        app.physical_device,
        app.device.clone(),
    )?;
    let b_frames = *b_frame_counts(&own).last().expect("never empty");
    let stream = encode_all(&context, Wait::Gpu, b_frames)?;
    let actual = decode_all(&context, &stream)?;
    drop(context);

    let expected = decode_all(&own, &stream)?;
    assert_eq!(actual.len(), ENCODE_FRAMES as usize, "frame count");
    assert!(actual == expected, "the adopted decode differs");
    Ok(())
}

/// PyroWave alone on a Vulkan 1.1 device: no codec, so no video queue, and
/// every feature from the requirements. The frames must be the same bytes as
/// on a context pixelforge made itself, since it is the same GPU running the
/// same shaders.
#[cfg(feature = "pyrowave")]
#[test]
#[ignore = "requires a device that runs PyroWave"]
fn pyrowave_on_a_vulkan_1_1_device() -> Result<(), Box<dyn std::error::Error>> {
    use pixelforge::pyrowave::{
        PyroWaveChroma, PyroWaveConfig, PyroWaveDecoder, PyroWaveEncoder, PyroWavePlaneFormat,
        PyroWavePlanes,
    };

    common::init_logging();
    let own = VideoContextBuilder::new()
        .require_pyrowave()
        .enable_validation(validation_requested())
        .build()?;
    let (entry, instance) = instance_1_1()?;
    let physical_device = same_gpu(&instance, &own);
    let builder = VideoContextBuilder::new().require_pyrowave();
    let reqs = builder.device_requirements(&entry, &instance, physical_device)?;
    assert!(reqs.queues.encode.is_none() && reqs.queues.decode.is_none());
    assert!(!reqs.extensions.contains(&ash::khr::video_queue::NAME));
    let app = create_app_device(entry, instance, physical_device, &reqs)?;
    let adopted = builder.build_from_existing(
        app.entry.clone(),
        app.instance.clone(),
        app.physical_device,
        app.device.clone(),
    )?;
    assert!(adopted.supports_pyrowave());
    // DMA-BUF input works there as on a context pixelforge made.
    #[cfg(feature = "dmabuf")]
    {
        let config = PyroWaveConfig::new(640, 360, PyroWaveChroma::Yuv420);
        let own_format = PyroWaveEncoder::new(own.clone(), config)?.dmabuf_format();
        let adopted_format = PyroWaveEncoder::new(adopted.clone(), config)?.dmabuf_format();
        assert_eq!(own_format.is_ok(), adopted_format.is_ok());
        if let (Ok(own), Ok(adopted)) = (own_format, adopted_format) {
            assert_eq!(own.modifiers.len(), adopted.modifiers.len());
        }
    }

    let (width, height, chroma) = (640, 360, PyroWaveChroma::Yuv420);
    let format = PyroWavePlaneFormat::Unorm8;
    let frame: Vec<u8> = (0..width * height * 3 / 2)
        .map(|i| ((i % width) ^ (i / width)) as u8)
        .collect();
    let run = |context: &VideoContext| -> Result<(Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
        let mut planes = PyroWavePlanes::new(context, width, height, chroma, format)?;
        planes.upload(&frame)?;
        let mut encoder =
            PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
        let encoded = encoder.encode_planes(&planes)?;
        let mut decoder = PyroWaveDecoder::new(context.clone(), width, height, chroma, format)?;
        decoder.push_packet(encoded.data())?;
        let decoded = decoder.decode()?.download()?;
        Ok((encoded.into_data(), decoded))
    };
    let (own_frame, own_decoded) = run(&own)?;
    let (adopted_frame, adopted_decoded) = run(&adopted)?;
    assert_eq!(own_frame, adopted_frame);
    assert_eq!(own_decoded, adopted_decoded);

    // Through the shared Decoder, as two-plane 4:4:4 frames, which need the
    // YCbCr features the requirements ask for.
    assert!(reqs.features.sampler_ycbcr_conversion);
    if reqs.features.ycbcr_2plane_444_formats {
        let chroma = PyroWaveChroma::Yuv444;
        let frame444: Vec<u8> = (0..width * height * 3).map(|i| (i % 253) as u8).collect();
        let decode444 = |context: &VideoContext| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let mut planes = PyroWavePlanes::new(context, width, height, chroma, format)?;
            planes.upload(&frame444)?;
            let mut encoder =
                PyroWaveEncoder::new(context.clone(), PyroWaveConfig::new(width, height, chroma))?;
            let encoded = encoder.encode_planes(&planes)?;
            let mut decoder = pixelforge::decoder::Decoder::new_pyrowave(
                context.clone(),
                pixelforge::pyrowave::PyroWaveDecodeConfig::default(),
            )?;
            decoder.decode(encoded.data(), 0)?;
            let pixelforge::decoder::FramePoll::Frame(frame) = decoder.try_next_frame()? else {
                return Err("no frame".into());
            };
            let downloaded = pixelforge::YuvDownloader::new(context)?.download(&frame)?;
            Ok([downloaded.y, downloaded.uv].concat())
        };
        assert_eq!(decode444(&own)?, decode444(&adopted)?);
    }
    drop(adopted);
    drop(app);
    Ok(())
}
