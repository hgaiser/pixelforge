#!/usr/bin/env bash
# Checks pixelforge's PyroWave against upstream's own implementation.
#
# Builds upstream's C library (Themaister/pyrowave at the commit the shaders
# came from) once into target/pyrowave-ref, and a small program on its C API
# (scripts/pyrowave_refcodec.c). Then, for several sizes, chroma formats and
# budgets, on frames ffmpeg generates:
#
# - both encoders encode the same frames: the frames must be equal but for
#   the padding bits after each block's signs, which upstream leaves as its
#   memory was and pixelforge zeroes;
# - each decoder decodes the other's frames: the samples must equal what
#   the other's own decoder gives;
# - at 10 bits, pixelforge's P010 through the shared Decoder must equal
#   upstream's yuv420p10le output shifted into the high bits.
#
# Both run here, on the same device. Decoding is floating point, so across
# devices the samples may differ slightly; on one device they match.
#
# Building upstream runs its checkout_granite.sh and CMake.
#
# Usage: scripts/pyrowave_interop.sh
set -euo pipefail

commit="a32b05e"
root="$(git rev-parse --show-toplevel)"
ref="$root/target/pyrowave-ref"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

if [ ! -f "$ref/build/output/lib/libpyrowave-shared.so" ]; then
    rm -rf "$ref"
    git clone --quiet https://github.com/Themaister/pyrowave "$ref"
    git -C "$ref" checkout --quiet "$commit"
    (cd "$ref" && bash checkout_granite.sh >/dev/null 2>&1)
    cmake -S "$ref" -B "$ref/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$ref/build/output" >/dev/null
    ninja -C "$ref/build" install >/dev/null
fi
out="$ref/build/output"
cc -O2 -w -o "$work/refcodec" "$root/scripts/pyrowave_refcodec.c" -I"$out/include" \
    -L"$out/lib" -lpyrowave-shared -Wl,-rpath,"$out/lib"
(cd "$root" && cargo build --quiet --release -p pixelforge-tools --bin pyrowave)
tool="$root/target/release/pyrowave"
compare="$root/scripts/pyrowave_compare.py"

failed=0
# name width height chroma max-frame-bytes
while read -r name width height chroma bytes; do
    yuv="$work/$name.yuv"
    # testsrc2 rounds odd sizes down, so scale to them.
    ffmpeg -hide_banner -loglevel error -f lavfi \
        -i "testsrc2=size=1920x1080:rate=30:duration=0.34" \
        -vf "scale=${width}:${height}" -pix_fmt "yuv${chroma}p" -f rawvideo "$yuv"
    "$tool" encode "$yuv" "$work/pf.pwv" --size "${width}x${height}" --chroma "$chroma" \
        --max-frame-bytes "$bytes" >/dev/null
    "$work/refcodec" encode "$yuv" "$work/ref.pwv" "$width" "$height" "$chroma" "$bytes" 2>/dev/null
    "$tool" decode "$work/pf.pwv" "$work/pf_pf.yuv" >/dev/null
    "$work/refcodec" decode "$work/pf.pwv" "$work/pf_ref.yuv" 2>/dev/null
    "$tool" decode "$work/ref.pwv" "$work/ref_pf.yuv" >/dev/null
    "$work/refcodec" decode "$work/ref.pwv" "$work/ref_ref.yuv" 2>/dev/null
    for check in "pwv $work/pf.pwv $work/ref.pwv" \
        "yuv $work/pf_pf.yuv $work/pf_ref.yuv" \
        "yuv $work/ref_pf.yuv $work/ref_ref.yuv"; do
        set -- $check
        printf '%-14s %-4s ' "$name" "$1"
        python3 -I "$compare" $check || failed=1
    done
done <<CASES
1080p-420 1920 1080 420 416666
1080p-420-low 1920 1080 420 60000
1080p-444 1920 1080 444 400000
333x217-444 333 217 444 30000
64x40-444 64 40 444 4000
334x218-420 334 218 420 8000
CASES
# The last case is 4:2:0, which the 10-bit check below decodes again.
last_width=334
last_height=218

# 10 bits: upstream's yuv420p10le output, shifted into the high bits, is
# pixelforge's P010 from the shared Decoder.
(cd "$root" && cargo build --quiet --release -p pixelforge-tools --bin decode)
for stream in pf ref; do
    PIXELFORGE_PYROWAVE_P010=1 "$root/target/release/decode" "$work/$stream.pwv" \
        "$work/p010.yuv" >/dev/null
    "$work/refcodec" decode10 "$work/$stream.pwv" "$work/p10.yuv" 2>/dev/null
    printf '%-14s %-4s ' "p010-$stream" "p010"
    python3 -I "$compare" p010 "$work/p010.yuv" "$work/p10.yuv" "$last_width" "$last_height" \
        || failed=1
done

if [ "$failed" -ne 0 ]; then
    echo "PyroWave differs from upstream" >&2
    exit 1
fi
echo "PyroWave matches upstream"
