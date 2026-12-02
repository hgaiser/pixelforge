# PyroWave shaders

These are the compute shaders of [PyroWave](https://github.com/Themaister/pyrowave)
by Hans-Kristian Arntzen, under the MIT licence in `LICENSE`, copied from
upstream's `shaders/` at commit `a32b05e` (bitstream v1).

One change, marked `pixelforge:` in `block_packing.comp`: the shared memory
that collects sign bits is cleared at the start. Upstream leaves it as it
was, so the bits after each block's last sign are whatever the memory held,
which made the output differ between runs. The bitstream format is the
same; decoders ignore those bits. Keep the change when updating the shaders.
`../compile.sh` builds the variants pixelforge uses into the `.spv` files
next to them, which `src/pyrowave/shaders.rs` embeds.
