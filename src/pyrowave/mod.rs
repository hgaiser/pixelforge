//! PyroWave: an intra-only wavelet codec for streaming at very low latency,
//! encoded and decoded with compute shaders.
//!
//! [PyroWave](https://github.com/Themaister/pyrowave) codes each frame on its
//! own with the CDF 9/7 wavelet of JPEG 2000 and no entropy coding to speak
//! of. That costs bits, a few hundred Mbit/s for 1080p at 60 frames per
//! second, and buys an encode and a decode of well under a millisecond each,
//! a rate control that meets a frame size in one pass, and a stream in which
//! a lost packet blurs part of one frame and nothing after it. It is made for
//! game streaming over a local network.
//!
//! It needs no video queue: any GPU with the compute features listed under
//! [`VideoContextBuilder::require_pyrowave`](crate::VideoContextBuilder::require_pyrowave)
//! runs it. The bitstream is upstream's v1 (`bitstream/bitstream.md`). The
//! device tests check the frames against a decoder written from that
//! specification, and `scripts/pyrowave_interop.sh` against upstream's own
//! implementation: on one device, both encoders give the same frames but for
//! padding bits, and both decoders the same samples. Across devices decoding
//! is not bit-exact, as the wavelet is computed in floating point.
//!
//! Frames go in as three planes, Y, Cb and Cr ([`PyroWavePlanes`], or views
//! of the caller's own images, see [`PyroWaveEncoder::encode`]), or through
//! pixelforge's shared input path, as for the video encoders: a
//! [`Frame`](crate::Frame) of a [`SourceImage`](crate::SourceImage) or a
//! DMA-BUF, YUV or RGB as [`PyroWaveConfig::source`] says, given to
//! [`PyroWaveEncoder::submit`]. RGB is converted by the colour converter.
//! Frames come out through pixelforge's shared [`Decoder`](crate::decoder::Decoder)
//! ([`Decoder::new_pyrowave`](crate::decoder::Decoder::new_pyrowave)) as
//! [`DecodedFrame`](crate::decoder::DecodedFrame)s in NV12 or P010, like the
//! video codecs' frames, or as three planes from the low-level
//! [`PyroWaveDecoder`] underneath it.
//!
//! The shaders are upstream's, under the MIT licence (see
//! `shader/pyrowave/LICENSE`).

mod assembler;
mod bitstream;
mod decoder;
pub(crate) mod device;
mod encoder;
#[cfg(feature = "dmabuf")]
mod external;
mod gpu;
mod input;
mod layout;
mod packet;
mod planes;
mod rate;
mod shaders;
pub(crate) mod stream;

#[cfg(test)]
mod device_tests;
#[cfg(test)]
mod input_tests;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod stream_tests;

pub use bitstream::{MAX_DIMENSION, Pwv1Header, PyroWaveChroma, PyroWaveColor};
pub use decoder::{PartialFrame, PyroWaveDecoder, PyroWaveOutput};
pub use encoder::{PyroWaveConfig, PyroWaveEncoder, PyroWaveFrame, PyroWaveInput};
pub use planes::{PyroWavePlaneFormat, PyroWavePlanes};
pub use stream::{PyroWaveDecodeConfig, PyroWavePartial};

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    /// An application moves these between threads: a capture thread
    /// encodes, a network thread decodes.
    #[test]
    fn the_codec_types_are_send() {
        assert_send::<PyroWaveEncoder>();
        assert_send::<PyroWaveDecoder>();
        assert_send::<PyroWavePlanes>();
        assert_send::<PyroWaveFrame>();
    }
}
