# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.19.0] - 01-01-2027

### Added

- Tone map HDR10 and linear sources to SDR (BT.2390), for encoding HDR content in an SDR stream. `RgbSource::with_peak_nits` says how bright the content gets; the default is 1000 nits.

### Changed

- `RgbSource` and `ColorConverterConfig` have a new public field each, `peak_nits` and `source_peak_nits`. Code that builds them with a struct literal must set it.

## [0.18.1] - 24-12-2026

### Fixed

- Keep the pixels of an imported DMA-BUF on its first read. On AMD with Mesa 26.3 or later, the first frame from a compressed buffer was black. (hgaiser/moonshine#314)

## [0.18.0] - 24-12-2026

### Added

- Add BT.601 SDR output with `StreamColor::Sdr601` and `ColorSpec::Bt601`, for clients that ask for it. (#72, @freender)

### Changed

- `StreamColor` and `ColorSpec` have a new variant each. Code that matches on them must handle it.

### Fixed

- Write the AV1 level that the size and frame rate need, not always 3.1: Chrome refused streams above 720p. (#73, @hypertxtc)
- Name the transfer function of AV1 streams in HLG as HLG, not BT.709.

## [0.17.0] - 23-12-2026

### Added

- Add packed 4:4:4 with `EncodeConfig::with_packed_yuv444`: a 4:2:0 stream that carries full-resolution chroma, for decoders without 4:4:4. `packed_yuv444_size` gives the coded size.
- Add `VideoContext::supports_encode_size`: whether the device can encode pictures of a given size.

### Changed

- `EncodeConfig` has a new public field, `packed_picture`. Code that builds it with a struct literal must set it.

## [0.16.0] - 20-12-2026

### Added

- Add HLG output with `StreamColor::Hlg` and `ColorSpec::Bt2020Hlg`: the colour converter turns SDR, linear and PQ sources into HLG for a 1000 nit display. PyroWave encodes it with `PyroWaveColor::HLG`.
- Add acknowledged references (Moonlight's "LTR frames") with `EncodeConfig::with_acknowledged_references` and `Encoder::acknowledge_reference`: after a loss that covers the whole reference window, the encoder recovers from the newest acknowledged frame instead of sending an IDR. It takes two more DPB slots and does not work with B-frames.
- Add `Encoder::set_frame_rate`, to budget the bitrate for the frame rate a source actually delivers, without a key frame. The stream headers keep the frame rate the encoder was made with.
- Add scaling of RGB sources of another size with `RgbSource::with_size`: the colour converter keeps the aspect ratio and fills the rest with black. `pixelforge::converter::fit` gives where the picture goes.

### Changed

- New public fields and variants: `EncodeConfig::acknowledged_references`, `EncodedPacket::asks_acknowledgement`, `RgbSource::size`, `PyroWaveColor::hlg_transfer`, `StreamColor::Hlg` and `ColorSpec::Bt2020Hlg`. Build `EncodeConfig` and `RgbSource` with their constructors rather than struct literals.
- `ColorDescription::is_hdr` is true for HLG as well as PQ.

### Fixed

- Fix H.264 streams that NVIDIA's driver broke after a loss of many references: a slice header now gets at most 7 memory management control operations besides the one that ends the list, and the rest go into the next reference frames.
- Fix AV1 decoding on devices where the DPB and the output images are distinct.
- Write the frame rate into the H.264 and H.265 VUI and the H.265 VPS timing info, @KamilPostrozny (#71)
- Fix the drop order of the encoder's converter, and wait for the device to be idle before it is destroyed, @repparw (#48)

## [0.15.0] - 03-12-2026

### Added

- Add PyroWave behind the `pyrowave` feature: an intra-only wavelet codec on compute shaders, for low delay at a high bitrate. `pixelforge::pyrowave` encodes RGB or YUV sources at 4:2:0 or 4:4:4, in 8 or 16 bits, and decodes, also on GPUs without Vulkan Video.
- Add `VideoContext::lock_queue` and `lock_all_queues`, to hold the context's queues for calls that the submit and wait methods do not cover, such as `vkQueuePresentKHR` or `vkDeviceWaitIdle`, @trmosala (#68)
- Add `VideoContextBuilder::with_device_owner`, to keep what owns an adopted device alive until the last clone of the context is gone, @trmosala (#68)

### Changed

- Read the encoded bitstream back from host-cached memory, @porkloin (#67)

### Fixed

- Fix wrong colours in 8-bit 4:4:4 conversions from RGB: Cr was written into the Cb byte, so pictures came out blue and green.
- Fix decoder races: wait for both fences of a slot before reusing it, @trmosala (#66), keep copied frame images alive as long as their frames, @trmosala (#65), drain the submitted work before the reorder pool is dropped (#65), and order the copy's layout transitions with its semaphores, @trmosala (#63)

## [0.14.1] - 26-11-2026

### Fixed

- Keep the H.264 and H.265 DPB within what the stream's level allows. At large sizes the encoder holds fewer references than `max_reference_frames` asks for (5 at 4K) instead of breaking the level. Apple VideoToolbox stops decoding an H.265 stream whose DPB is too large for its level. A larger DPB raises an H.264 stream to level 5.2 at most.
- Give H.265 streams the level their size and frame rate need, instead of always level 5.1. 4K at 120 fps gets level 5.2.
- Make the bitstream buffer size a multiple of `minBitstreamBufferSizeAlignment`. At sizes such as 2736x1260 the encode broke a Vulkan valid usage rule.

## [0.14.0] - 20-11-2026

### Added

- Add `VideoInstance`, `VideoContextBuilder::build_instance` and `VideoContextBuilder::build_on`, to build contexts one after another on one shared Vulkan instance. Each context still gets a device of its own, and dropping it destroys the device with everything it still holds. An application that builds a context per stream should share an instance: when the last instance of a process is destroyed, the Vulkan loader unloads the driver, and NVIDIA's driver fails `vkCreateInstance` after about 26 reloads (`libnvidia-tls.so` uses static TLS, which glibc does not give back).

### Changed

- `VideoContextBuilder::build` creates its instance through `build_instance` and its context through `build_on`. Its behaviour is the same.

## [0.13.0] - 18-11-2026

### Added

- Add `EncodeConfig::with_active_reference_frames`, to predict from fewer references than the device allows while keeping the whole window for invalidation. On RADV, H.264 takes about 75% longer to encode a frame with two references than with one, @porkloin (#62)
- Add `EncodedPacket::is_recovery_frame`, set on the first frame shown after an invalidation that recovers without a keyframe, so a streaming host can tell the client where to start decoding again, @porkloin (#62)
- Add `Encoder::set_rate_control`, to change the bitrate of a running encoder without an IDR.
- Add `Decoder::reset` and `DecodeSink::reset`, to seek without rebuilding the decoder. It keeps the session and the parameter sets, and feeding goes on at a keyframe, @trmosala (#61)
- Add `Decoder::flush` and `DecodeSink::flush`, to deliver the frames held for reordering and keep the source open, @trmosala (#61)
- Add `VideoContext::submit`, `submit2` and `wait_queue_idle`, to use a queue of the context under its lock.

### Changed

- **Breaking:** `Encoder::invalidate_reference_frames` returns whether a reference survived (`false`: the next frame is an IDR), @porkloin (#62)
- **Breaking:** The fields of `DecodedFrame` are private. Read them with accessors, for example `frame.image()`.
- **Breaking:** Every submission takes a lock for its queue, as a queue is externally synchronized. An application that shares a queue with a context submits through `VideoContext::submit` or `submit2`.
- Download decoded frames through cached host memory, which is faster for `YuvDownloader`.

### Fixed

- Fix the first picture of a byte-stream `decode` call getting the `pts` of the previous call, or 0 on a new decoder, @trmosala (#61)
- Wait on the pipeline fences, not on the whole device, when a decoder or a download waits.
- Fix an adopted device's queues: fetch them with `vkGetDeviceQueue2` and their flags.

## [0.12.1] - 15-11-2026

### Fixed

- Make 16x16 the smallest H.265 coding block again. With 8x8, NVIDIA encodes about ten times slower (about 11 ms instead of 1 ms per 1080p frame on an RTX 5080), so latency went up. Streams are 3% to 18% larger again.

## [0.12.0] - 13-11-2026

### Added

- Add B-frame encoding for H.264, H.265 and AV1: `EncodeConfig::with_b_frames`, `with_b_frame_references` (pyramids), `VideoContext::supports_b_frames` and `BFrameSupport`.
- Add `EncodeConfig::with_quality_level` and `VideoContext::encode_quality_levels`.
- Add `YuvDownloader` and `DownloadedFrame`, to copy decoded frames to CPU memory.
- Add the `encode_gpu` example, which encodes RGB frames drawn into the application's own Vulkan image.
- Add the `tools` workspace crate (not published), with `encode` and `decode` tools for checking the library.

### Changed

- **Breaking:** `EncodedPacket::dts` is an `i64`, as it starts below zero with B-frames.
- **Breaking:** A future from `Encoder::submit` resolves with the next packet in decode order, which with B-frames is not the packet of the submitted frame.
- Reference frame invalidation works with B-frames.
- The H.264 encoder writes the lowest level that the stream needs, not always 4.1.
- The AV1 encoder uses CDEF and loop restoration. Streams are 3% to 10% smaller at the same quality, and encoding is slightly slower.
- The examples are short and show one use each. The testing options moved to the tools.

### Fixed

- Fix the H.264 encoder turning the deblocking filter off. Streams are about 10% smaller.
- Fix the H.264 encoder's CBR and VBR holding the QP between 18 and 42.
- Fix H.264 reference frame invalidation, where the next P-frame predicted from lost frames.
- Fix the H.264 decoder's reorder depth for streams without a VUI.
- Let the H.265 encoder use 8x8 coding blocks. Streams are 3% to 18% smaller.
- Fix the H.265 picture order count wrapping after 256 frames between IDR frames.
- Honour the AV1 coded picture alignment of the device in the encoder.
- Fix AV1 `show_existing_frame` copies in the decoder starting before the slot was free.

## [0.11.0] - 06-11-2026

### Added

- Add H.265 and AV1 decoding: `DecodeConfig::new(codec)`.
- Add `EncodeConfig::new(codec, width, height)` for a codec chosen at runtime.
- Add RGB input: `Source::Rgb`, converted by the encoder where the device supports it. (#46, @DatCaptainHorse)
- Add `Encoder::submit` and `Frame`, to submit frames without CPU waits.
- Add `Encoder::input_slot` and `InputSlot`, to write frames directly into the encoder's input image.
- Add `Encoder::repeat`, to encode the last frame again.
- Add `PixelForgeError::DeviceLost`, reported when the device is lost.
- Add `VideoContext::supports_rgb_encode_input`.

### Changed

- **Breaking:** `Encoder::encode`, `encode_after` and `input_image` are removed. Use `Encoder::submit` instead.
- **Breaking:** `RateControl` replaces `RateControlMode`, `quality_level`, `target_bitrate` and `max_bitrate`.
- **Breaking:** `DecodeConfig::h264()` is replaced by `DecodeConfig::new(codec)`.
- **Breaking:** `ColorConverter` is no longer public.
- **Breaking:** `EncodeConfig::with_b_frames` is removed. No codec encodes B-frames yet.
- **Breaking:** `StreamColor` replaces `ColorDescription` in the encode API.
- **Breaking:** `EncodedPacket::is_key_frame` is a method. IDR frames are `FrameType::Idr`.
- **Breaking:** Several types are renamed, including `InputImage` to `YuvUploader` and `PixelFormat` to `ChromaFormat`.
- **Breaking:** `PixelForgeError` has fewer, typed variants.
- `Encoder::reconfigure(source, color)` changes the source and stream colour together.
- `EncodedPacket::stats` is always present. Only `gpu_time_ns` is optional.

### Fixed

- Fix the reference window being smaller than the references per frame.
- Fix H.264 encoding on profiles the device does not support.
- Fix shaders to SPIR-V 1.3, so Vulkan 1.1 devices accept them.
- Fix packet wall latency, which started after the encode submit.
- Fix RGB chroma siting for drivers that site chroma differently. (#49, @porkloin)

### Removed

- The encoder's internal modules are no longer public.

## [0.10.0] - 19-10-2026

### Added

- Add H.264 decoding support.
- Add queue selection for adopted devices.
- Add encoding on a caller-created device.
- Add `VideoContext::supports_encode_format`.
- Route validation layer messages into `tracing`.

### Changed

- Use push descriptors in the colour converter instead of `VK_EXT_descriptor_buffer`.
- Require the `timelineSemaphore` feature when adopting a device for decode.
- Allow adopted devices to use any Vulkan version from 1.1 up.

### Fixed

- Enable the ycbcr and 4:4:4 features without requiring descriptor buffers.
- Stop the colour converter reusing a stale source view.
- Order the DPB encode-layout barrier before the encode.
- Fix H.264 decoding on NVIDIA hardware.
- Check encode requirements on the queue family the caller chose.
- Stop requesting 4:4:4 and AV1 encode features when the driver has them disabled.
- Keep a converter's timeline semaphore alive until the context is dropped.

### Removed

- Remove host readback and `copy_frame_to_planes`.
- Remove `PixelForgeError::NeedsKeyframe`.
- Remove the free-standing stream splitter.

## [0.9.1] - 01-09-2026

### Fixed

- Reset AV1 coding state on every key frame so CBR/VBR streams with on-demand IDRs stay decodable. (#31, @lutyjj)

## [0.9.0] - 18-08-2026

### Fixed

- Detect when an encoded frame overflows its bitstream buffer and report it instead of reading out of bounds, preventing a segfault on large scene-cut frames.
- Scale the H.264/H.265 bitstream buffer by resolution so a single frame can't overflow the fixed minimum.

## [0.8.1] - 02-08-2026

### Fixed

- Check for `VK_EXT_ycbcr_2plane_444_formats` support before enabling it, so device creation succeeds on devices without the extension. (#29, @DatCaptainHorse)

## [0.8.0] - 02-08-2026

### Added

- Add `ColorDescription::with_full_range` and `ColorDescription::is_hdr`. (#30, @lutyjj)

## [0.7.2] - 2026-07-29

### Fixed

- Acquire the queue family on the first DMA-BUF import. (#25, @schlegp)
- Fix AV1 encoding on AMD RADV — layered DPB, converter layout barrier, GOP clamping. (#27, @schlegp)
- Skip encode timestamp queries on unsupported queues; guard `timestamp_query_pool` destruction. (#28, @schlegp)

## [0.7.1] - 2026-07-21

### Fixed
- `ColorDescription::bt709()` now defaults to `full_range: false` - BT.709 quantization per ITU-R BT.709-6 is limited (studio) range [16–235], not full range. Previously defaulted to `full_range: true`, which caused washed-out SDR blacks when clients decoded as limited range. Fixed in https://github.com/hgaiser/pixelforge/pull/24
- `ColorConverterConfig::new()` now defaults to `full_range: false` to match the BT.709 standard and the `ColorDescription::bt709()` default. (https://github.com/hgaiser/pixelforge/pull/24)

## [0.7.0] - 2026-06-26

### Added
- Encode pipelining with timeline semaphores by @urwrstkn8mare in https://github.com/hgaiser/pixelforge/pull/21
- Async push-based encode readback on a dedicated completion thread by @urwrstkn8mare in https://github.com/hgaiser/pixelforge/pull/21
- Reference frame invalidation (RFI) for H.264/H.265/AV1; AV1 multi-reference prediction by @urwrstkn8mare in https://github.com/hgaiser/pixelforge/pull/21

### Changed
- Unified per-codec encoders into generic `CodecEncoder<C>` with shared `EncoderCommon` by @urwrstkn8mare in https://github.com/hgaiser/pixelforge/pull/21

## [0.6.0] - 2026-06-12

### Added
- CI check for README.md consistency in GitHub Actions workflow.

### Changed
- Cleaner `p_next` chain handling — replaced manual pointer arithmetic with safer `extend`-based construction across H.265 init, session parameters, resources, and Vulkan utilities.

### Fixed
- AV1 reference-frame handling — corrected reference frame list population and cleared clippy warnings.
- AV1 CBR/VBR modes no longer set `min_q_index`/`max_q_index`, which are incompatible with those rate-control modes.
- Missing rate-control push entries in `VkVideoCodingControlInfoKHR` for H.264, H.265, and AV1 encoders.
- AV1 init now uses `extend` for proper `VkVideoEncodeInfoKHR` construction.

## [0.5.0] - 2026-06-09

### Added
- `Bt709LinearToBt2020Pq` color space — converts linear BT.709 (scRGB, FP16) to BT.2020+PQ via gamut mapping + PQ OETF. Used for HDR games that present with `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT`. `sdr_reference_white_nits` controls the tone-mapping scale (80 nits per IEC 61966-2-2).
- `set_sdr_reference_white_nits()` — dynamically updates the SDR reference white level via push constants without recreating the pipeline.

## [0.4.0] - 2026-06-05

### Added
- `shader/` directory — contains GLSL source (`color_convert.comp`), compile script (`compile.sh`), precompiled SPIR-V (`color_convert.spv`), and documentation (`README.md`).
- Shader development workflow documented in README.md.

### Removed
- `shaderc` dependency — shaders are now precompiled to SPIR-V and embedded at build time via `include_bytes!`. No `glslc` or Vulkan SDK required to build the crate.
- `build.rs` — no longer needed since shaders are precompiled.
- `shader.rs` — SPIR-V constant and `get_spirv_code()` moved to `pipeline.rs`.
