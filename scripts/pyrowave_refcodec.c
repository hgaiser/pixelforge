// Upstream PyroWave as a reference: encode raw planar YUV to PWV1, or
// decode PWV1 to raw planar YUV, through its C API.
//   refcodec encode in.yuv out.pwv W H 420|444 max_frame_bytes
//   refcodec decode in.pwv out.yuv
//   refcodec decode10 in.pwv out.yuv   (4:2:0 only: yuv420p10le, 10 bits in
//                                        the low bits of 16)
#include <pyrowave/pyrowave.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define CHECK(x) do { pyrowave_result r_ = (x); if (r_ != PYROWAVE_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #x, r_); exit(1); } } while (0)

static void fill_buffer(pyrowave_cpu_buffer *b, uint8_t *data, int w, int h, int c444)
{
	int cw = c444 ? w : (w + 1) / 2, ch = c444 ? h : (h + 1) / 2;
	memset(b, 0, sizeof(*b));
	b->data[0] = data;
	b->data[1] = data + (size_t)w * h;
	b->data[2] = data + (size_t)w * h + (size_t)cw * ch;
	b->row_stride_in_bytes[0] = w;
	b->row_stride_in_bytes[1] = cw;
	b->row_stride_in_bytes[2] = cw;
	b->plane_size_in_bytes[0] = (size_t)w * h;
	b->plane_size_in_bytes[1] = (size_t)cw * ch;
	b->plane_size_in_bytes[2] = (size_t)cw * ch;
	b->width = w;
	b->height = h;
	b->format = c444 ? PYROWAVE_CPU_BUFFER_FORMAT_YUV444P : PYROWAVE_CPU_BUFFER_FORMAT_YUV420P;
}

static size_t frame_size(int w, int h, int c444)
{
	int cw = c444 ? w : (w + 1) / 2, ch = c444 ? h : (h + 1) / 2;
	return (size_t)w * h + 2 * (size_t)cw * ch;
}

int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage\n"); return 1; }
	pyrowave_device device;
	CHECK(pyrowave_create_default_device(&device));

	if (strcmp(argv[1], "encode") == 0 && argc == 8)
	{
		int w = atoi(argv[4]), h = atoi(argv[5]), c444 = strcmp(argv[6], "444") == 0;
		size_t max_bytes = strtoull(argv[7], NULL, 0);
		pyrowave_encoder_create_info info = { device, w, h, c444 ? PYROWAVE_CHROMA_SUBSAMPLING_444 : PYROWAVE_CHROMA_SUBSAMPLING_420 };
		pyrowave_encoder enc;
		CHECK(pyrowave_encoder_create(&info, &enc));
		FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
		if (!in || !out) return 1;
		// PWV1 header: magic, sequence header (width, height, chroma), 30/1 fps, 8 bits, version 1.
		uint32_t w0 = (uint32_t)(w - 1) | (uint32_t)(h - 1) << 14;
		uint32_t w1 = (uint32_t)c444 << 26;
		uint32_t hdr[5] = { 0x31565750u, w0, w1, 30, 1 };
		uint8_t tail[4] = { 8, 1, 0, 0 };
		fwrite(hdr, 4, 5, out);
		fwrite(tail, 1, 4, out);
		size_t fs = frame_size(w, h, c444);
		uint8_t *yuv = malloc(fs), *bits = malloc(max_bytes + 4096);
		int frames = 0;
		while (fread(yuv, 1, fs, in) == fs)
		{
			pyrowave_cpu_buffer b;
			fill_buffer(&b, yuv, w, h, c444);
			pyrowave_rate_control rc = { max_bytes };
			CHECK(pyrowave_encoder_encode_cpu(enc, &b, &rc));
			size_t n = 0;
			CHECK(pyrowave_encoder_compute_num_packets(enc, SIZE_MAX / 2, &n));
			pyrowave_packet *packets = calloc(n, sizeof(*packets));
			size_t out_n = 0;
			CHECK(pyrowave_encoder_packetize(enc, packets, SIZE_MAX / 2, &out_n, bits, max_bytes + 4096));
			size_t total = 0;
			for (size_t i = 0; i < out_n; i++) total = packets[i].offset + packets[i].size;
			uint32_t size32 = (uint32_t)total;
			fwrite(&size32, 4, 1, out);
			fwrite(bits, 1, total, out);
			free(packets);
			frames++;
		}
		fclose(out);
		fprintf(stderr, "reference encoded %d frames\n", frames);
		pyrowave_encoder_destroy(enc);
	}
	else if ((strcmp(argv[1], "decode") == 0 || strcmp(argv[1], "decode10") == 0) && argc == 4)
	{
		FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
		if (!in || !out) return 1;
		uint32_t hdr[6];
		if (fread(hdr, 4, 6, in) != 6 || hdr[0] != 0x31565750u) { fprintf(stderr, "not PWV1\n"); return 1; }
		int w = (hdr[1] & 0x3fff) + 1, h = ((hdr[1] >> 14) & 0x3fff) + 1, c444 = (hdr[2] >> 26) & 1;
		pyrowave_decoder_create_info info = { device, w, h, c444 ? PYROWAVE_CHROMA_SUBSAMPLING_444 : PYROWAVE_CHROMA_SUBSAMPLING_420, false };
		pyrowave_decoder dec;
		CHECK(pyrowave_decoder_create(&info, &dec));
		int ten = strcmp(argv[1], "decode10") == 0;
		if (ten && c444) { fprintf(stderr, "decode10 is 4:2:0 only\n"); return 1; }
		size_t fs = frame_size(w, h, c444) * (ten ? 2 : 1);
		uint8_t *yuv = malloc(fs);
		int frames = 0;
		uint32_t size;
		while (fread(&size, 4, 1, in) == 1)
		{
			uint8_t *data = malloc(size);
			if (fread(data, 1, size, in) != size) return 1;
			CHECK(pyrowave_decoder_push_packet(dec, data, size));
			if (!pyrowave_decoder_decode_is_ready(dec, false)) { fprintf(stderr, "frame %d not ready\n", frames); return 1; }
			pyrowave_cpu_buffer b;
			fill_buffer(&b, yuv, w, h, c444);
			if (ten)
			{
				// Two bytes a sample.
				for (int p = 0; p < 3; p++)
				{
					b.row_stride_in_bytes[p] *= 2;
					b.plane_size_in_bytes[p] *= 2;
				}
				b.data[1] = yuv + (size_t)w * h * 2;
				b.data[2] = yuv + (size_t)w * h * 2 + (size_t)w * h / 2;
				b.format = PYROWAVE_CPU_BUFFER_FORMAT_YUV420P10;
			}
			CHECK(pyrowave_decoder_decode_cpu_buffer_synchronous(dec, &b));
			fwrite(yuv, 1, fs, out);
			free(data);
			frames++;
		}
		fclose(out);
		fprintf(stderr, "reference decoded %d frames\n", frames);
		pyrowave_decoder_destroy(dec);
	}
	else
	{
		fprintf(stderr, "usage\n");
		return 1;
	}
	pyrowave_device_destroy(device);
	return 0;
}
