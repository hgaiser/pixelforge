#!/usr/bin/env python3
"""Compare two PWV1 files, or two raw YUV files, for scripts/pyrowave_interop.sh.

  pyrowave_compare.py pwv a.pwv b.pwv   frames equal but for padding bits
  pyrowave_compare.py yuv a.yuv b.yuv   samples equal
  pyrowave_compare.py p010 a.yuv b.yuv W H
                                        4:2:0 P010 frames equal yuv420p10le
                                        ones shifted into the high bits

Exits 1 if they are not.
"""
import sys


def frames(path):
    data = open(path, "rb").read()
    offset, out = 24, []
    while offset + 4 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "little")
        out.append(data[offset + 4:offset + 4 + size])
        offset += 4 + size
    return out


def padding_bits(frame):
    """For each byte after a block's last sign bit, the bits that are padding."""
    pad = {}
    offset = 8
    while offset + 8 <= len(frame):
        w0 = int.from_bytes(frame[offset:offset + 4], "little")
        if w0 >> 31:
            offset += 8
            continue
        ballot, words = w0 & 0xFFFF, (w0 >> 16) & 0xFFF
        block = frame[offset:offset + 4 * words]
        n = bin(ballot).count("1")
        p, signs = 8 + 3 * n, 0
        for i in range(n):
            code = block[8 + 2 * i] | block[9 + 2 * i] << 8
            shared = block[8 + 2 * n + i] & 0xF
            for subblock in range(8):
                mask = 0
                for _ in range(shared + ((code >> (2 * subblock)) & 3)):
                    mask |= block[p]
                    p += 1
                signs += bin(mask).count("1")
        end = p + signs // 8
        if end < len(block):
            pad[offset + end] = 0xFF & ~((1 << (signs % 8)) - 1)
            for j in range(end + 1, len(block)):
                pad[offset + j] = 0xFF
        offset += 4 * words
    return pad


def compare_pwv(a, b):
    a, b = frames(a), frames(b)
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        print("frame count or sizes differ")
        return False
    padding = content = 0
    for x, y in zip(a, b):
        pad = padding_bits(x)
        for j in range(len(x)):
            diff = x[j] ^ y[j]
            if diff & ~pad.get(j, 0):
                content += 1
            elif diff:
                padding += 1
    print(f"{len(a)} frames, {padding} bytes differ in padding bits only, {content} in content")
    return content == 0


def compare_yuv(a, b):
    a, b = open(a, "rb").read(), open(b, "rb").read()
    if len(a) != len(b):
        print(f"{len(a)} and {len(b)} bytes")
        return False
    diff = sum(1 for x, y in zip(a, b) if x != y)
    print(f"{diff} of {len(a)} samples differ")
    return diff == 0


def compare_p010(a, b, width, height):
    """P010 frames in `a` against yuv420p10le frames in `b`."""
    a, b = open(a, "rb").read(), open(b, "rb").read()
    luma, chroma = width * height, (width // 2) * (height // 2)
    frame = (luma + 2 * chroma) * 2
    if len(a) != len(b) or len(a) % frame:
        print(f"{len(a)} and {len(b)} bytes")
        return False
    diff = 0
    for start in range(0, len(a), frame):
        p010 = memoryview(a)[start:start + frame].cast("H")
        planar = memoryview(b)[start:start + frame].cast("H")
        uv = p010[luma:]
        expected = [v >> 6 for v in p010[:luma]]
        expected += [v >> 6 for v in uv[0::2]] + [v >> 6 for v in uv[1::2]]
        diff += sum(1 for x, z in zip(expected, planar) if x != z)
        # P010 keeps its low 6 bits zero.
        diff += sum(1 for v in p010 if v & 0x3F)
    print(f"{diff} of {len(a) // 2} samples differ")
    return diff == 0


if __name__ == "__main__":
    kind, a, b = sys.argv[1:4]
    if kind == "pwv":
        ok = compare_pwv(a, b)
    elif kind == "p010":
        ok = compare_p010(a, b, int(sys.argv[4]), int(sys.argv[5]))
    else:
        ok = compare_yuv(a, b)
    sys.exit(0 if ok else 1)
