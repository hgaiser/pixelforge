#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SPV_PATH="$SCRIPT_DIR/color_convert.spv"

if ! command -v glslc &>/dev/null; then
    echo "Error: glslc not found. Install the Vulkan SDK or glslc package." >&2
    exit 1
fi

echo "Compiling color_convert.comp → color_convert.spv"
glslc -x glsl --target-env=vulkan1.1 -O \
    "$SCRIPT_DIR/color_convert.comp" \
    -o "$SPV_PATH"

FILE_SIZE=$(stat -c%s "$SPV_PATH" 2>/dev/null || stat -f%z "$SPV_PATH" 2>/dev/null)
echo "Written $FILE_SIZE bytes to $SPV_PATH"

# PyroWave, ported from https://github.com/Themaister/pyrowave (MIT, see
# pyrowave/LICENSE). Only the variants pixelforge uses are built: FP32 math
# with FP16 storage (upstream's PRECISION=1, its default) and FP16 shared
# memory, which the device features pyrowave needs already imply.
PW="$SCRIPT_DIR/pyrowave"
pyrowave() {
    local src="$1" out="$2"
    shift 2
    echo "Compiling pyrowave/$src → pyrowave/$out"
    glslc -x glsl --target-env=vulkan1.1 -O -I "$PW" "$@" "$PW/$src" -o "$PW/$out"
}
pyrowave dwt.comp dwt.spv -DPRECISION=1 -DFP16=1
pyrowave idwt.comp idwt.spv -DPRECISION=1 -DFP16=1
pyrowave wavelet_quant.comp wavelet_quant.spv
pyrowave wavelet_dequant.comp wavelet_dequant.spv -DSTORAGE_MODE=0
pyrowave block_packing.comp block_packing.spv
pyrowave analyze_rate_control.comp analyze_rate_control.spv
pyrowave analyze_rate_control_finalize.comp analyze_rate_control_finalize.spv
pyrowave resolve_rate_control.comp resolve_rate_control.spv

# pixelforge's own, for decoded frames in the layout the video decoders give.
echo "Compiling pyrowave_pack.comp → pyrowave_pack.spv"
glslc -x glsl --target-env=vulkan1.1 -O "$SCRIPT_DIR/pyrowave_pack.comp" \
    -o "$SCRIPT_DIR/pyrowave_pack.spv"

# An example and a test carry shaders of their own.
for path in examples/shader/sample_frame tests/shader/sample_planes; do
    name="$(basename "$path")"
    EXAMPLE_SRC="$PROJECT_ROOT/$path.comp"
    EXAMPLE_SPV="$PROJECT_ROOT/$path.spv"
    echo "Compiling $name.comp → $name.spv"
    glslc -x glsl --target-env=vulkan1.1 -O "$EXAMPLE_SRC" -o "$EXAMPLE_SPV"
    FILE_SIZE=$(stat -c%s "$EXAMPLE_SPV" 2>/dev/null || stat -f%z "$EXAMPLE_SPV" 2>/dev/null)
    echo "Written $FILE_SIZE bytes to $EXAMPLE_SPV"
done
