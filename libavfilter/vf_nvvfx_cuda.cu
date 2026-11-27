/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/*
 * NV12 / P010 to the packed full range R'G'B'A (8:8:8:8 or 10:10:10:2) the
 * frame generation model works on, and back.
 */

extern "C"
{

__device__ static inline int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

__device__ static inline unsigned char to_u8(float v)
{
    return (unsigned char)(v <= 0.0f ? 0.0f : v >= 255.0f ? 255.0f : v + 0.5f);
}

/*
 * yscale / cscale are the excursions of luma and chroma in 8 bit codes and
 * black the code of black; cosited tells that chroma sits on the first luma
 * sample of its pair horizontally.
 */
__global__ void to_rgba(unsigned char *dst, int dst_pitch,
                        const unsigned char *luma, const unsigned char *chroma,
                        int luma_pitch, int chroma_pitch, int width, int height,
                        float kr, float kb, float black, float yscale,
                        float cscale, int cosited)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;

    int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
    /* position in the chroma plane, bilinear */
    float cx = cosited ? x * 0.5f : (x - 0.5f) * 0.5f;
    float cy = (y - 0.5f) * 0.5f;
    int bx = (int)(cx + 1.0f) - 1, by = (int)(cy + 1.0f) - 1;
    float fx = cx - bx, fy = cy - by;
    int x0 = clampi(bx, 0, cw - 1), x1 = clampi(bx + 1, 0, cw - 1);
    int y0 = clampi(by, 0, ch - 1), y1 = clampi(by + 1, 0, ch - 1);
    const unsigned char *r0 = chroma + y0 * chroma_pitch;
    const unsigned char *r1 = chroma + y1 * chroma_pitch;
    float u = (1 - fy) * ((1 - fx) * r0[2 * x0]     + fx * r0[2 * x1]) +
                    fy * ((1 - fx) * r1[2 * x0]     + fx * r1[2 * x1]);
    float v = (1 - fy) * ((1 - fx) * r0[2 * x0 + 1] + fx * r0[2 * x1 + 1]) +
                    fy * ((1 - fx) * r1[2 * x0 + 1] + fx * r1[2 * x1 + 1]);

    float l  = (luma[y * luma_pitch + x] - black) / yscale;
    float cb = (u - 128.0f) / cscale;
    float cr = (v - 128.0f) / cscale;
    float r = l + 2.0f * (1.0f - kr) * cr;
    float b = l + 2.0f * (1.0f - kb) * cb;
    float g = (l - kr * r - kb * b) / (1.0f - kr - kb);

    unsigned char *out = dst + y * dst_pitch + 4 * x;
    out[0] = to_u8(255.0f * r);
    out[1] = to_u8(255.0f * g);
    out[2] = to_u8(255.0f * b);
    out[3] = 255;
}

/* One thread per chroma sample, covering its 2x2 block of luma samples. */
__global__ void from_rgba(unsigned char *luma, unsigned char *chroma,
                          const unsigned char *src, int luma_pitch,
                          int chroma_pitch, int src_pitch, int width,
                          int height, float kr, float kb, float black,
                          float yscale, float cscale, int cosited)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= (width + 1) >> 1 || cy >= (height + 1) >> 1)
        return;

    float kg = 1.0f - kr - kb;
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            int x = 2 * cx + i, y = 2 * cy + j;
            if (x >= width || y >= height)
                continue;
            const unsigned char *p = src + y * src_pitch + 4 * x;
            float l = (kr * p[0] + kg * p[1] + kb * p[2]) / 255.0f;
            luma[y * luma_pitch + x] = to_u8(black + yscale * l);
        }
    }

    /* [1 2 1] across when co-sited, else the plain block */
    float r = 0, g = 0, b = 0, total = 0;
    for (int j = 0; j < 2; j++) {
        for (int i = cosited ? -1 : 0; i <= 1; i++) {
            float w = cosited && i == 0 ? 2.0f : 1.0f;
            int x = clampi(2 * cx + i, 0, width - 1);
            int y = clampi(2 * cy + j, 0, height - 1);
            const unsigned char *p = src + y * src_pitch + 4 * x;
            r += w * p[0];
            g += w * p[1];
            b += w * p[2];
            total += w;
        }
    }
    r /= total * 255.0f;
    g /= total * 255.0f;
    b /= total * 255.0f;

    float l = kr * r + kg * g + kb * b;
    unsigned char *out = chroma + cy * chroma_pitch + 2 * cx;
    out[0] = to_u8(128.0f + cscale * (b - l) / (2.0f * (1.0f - kb)));
    out[1] = to_u8(128.0f + cscale * (r - l) / (2.0f * (1.0f - kr)));
}

__device__ static inline unsigned int to_u10(float v)
{
    return (unsigned int)(v <= 0.0f ? 0.0f : v >= 1023.0f ? 1023.0f : v + 0.5f);
}

/*
 * As to_rgba, for P010 (pitches in bytes, codes of 10 bits in the high bits of
 * 16) into packed R10G10B10A2. The R'G'B' stored is gain * R'G'B' + offset:
 * headroom for video whose colours fall outside the range.
 */
__global__ void to_rgb10(unsigned char *dst, int dst_pitch,
                         const unsigned char *luma, const unsigned char *chroma,
                         int luma_pitch, int chroma_pitch, int width, int height,
                         float kr, float kb, float black, float yscale,
                         float cscale, int cosited, float gain, float offset)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;

    int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
    float cx = cosited ? x * 0.5f : (x - 0.5f) * 0.5f;
    float cy = (y - 0.5f) * 0.5f;
    int bx = (int)(cx + 1.0f) - 1, by = (int)(cy + 1.0f) - 1;
    float fx = cx - bx, fy = cy - by;
    int x0 = clampi(bx, 0, cw - 1), x1 = clampi(bx + 1, 0, cw - 1);
    int y0 = clampi(by, 0, ch - 1), y1 = clampi(by + 1, 0, ch - 1);
    const unsigned short *r0 = (const unsigned short *)(chroma + y0 * chroma_pitch);
    const unsigned short *r1 = (const unsigned short *)(chroma + y1 * chroma_pitch);
    float u = (1 - fy) * ((1 - fx) * r0[2 * x0]     + fx * r0[2 * x1]) +
                    fy * ((1 - fx) * r1[2 * x0]     + fx * r1[2 * x1]);
    float v = (1 - fy) * ((1 - fx) * r0[2 * x0 + 1] + fx * r0[2 * x1 + 1]) +
                    fy * ((1 - fx) * r1[2 * x0 + 1] + fx * r1[2 * x1 + 1]);

    const unsigned short *line = (const unsigned short *)(luma + y * luma_pitch);
    float l  = (line[x] / 64.0f - black) / yscale;
    float cb = (u / 64.0f - 512.0f) / cscale;
    float cr = (v / 64.0f - 512.0f) / cscale;
    float r = l + 2.0f * (1.0f - kr) * cr;
    float b = l + 2.0f * (1.0f - kb) * cb;
    float g = (l - kr * r - kb * b) / (1.0f - kr - kb);

    unsigned int *out = (unsigned int *)(dst + y * dst_pitch) + x;
    *out = to_u10(1023.0f * (gain * r + offset))       |
           to_u10(1023.0f * (gain * g + offset)) << 10 |
           to_u10(1023.0f * (gain * b + offset)) << 20 | 3u << 30;
}

__global__ void from_rgb10(unsigned char *luma, unsigned char *chroma,
                           const unsigned char *src, int luma_pitch,
                           int chroma_pitch, int src_pitch, int width,
                           int height, float kr, float kb, float black,
                           float yscale, float cscale, int cosited,
                           float gain, float offset)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= (width + 1) >> 1 || cy >= (height + 1) >> 1)
        return;

    float kg = 1.0f - kr - kb;
    float r = 0, g = 0, b = 0, total = 0;
    for (int j = 0; j < 2; j++) {
        int y = clampi(2 * cy + j, 0, height - 1);
        const unsigned int *line = (const unsigned int *)(src + y * src_pitch);

        for (int i = 0; i < 2; i++) {
            int x = 2 * cx + i;
            if (x >= width || 2 * cy + j >= height)
                continue;
            unsigned int p = line[x];
            float pr = ((p & 1023u) / 1023.0f - offset) / gain;
            float pg = (((p >> 10) & 1023u) / 1023.0f - offset) / gain;
            float pb = (((p >> 20) & 1023u) / 1023.0f - offset) / gain;
            float l = kr * pr + kg * pg + kb * pb;
            unsigned short *out = (unsigned short *)(luma + y * luma_pitch);
            out[x] = (unsigned short)(to_u10(black + yscale * l) << 6);
        }

        /* [1 2 1] across when co-sited, else the plain block */
        for (int i = cosited ? -1 : 0; i <= 1; i++) {
            float w = cosited && i == 0 ? 2.0f : 1.0f;
            unsigned int p = line[clampi(2 * cx + i, 0, width - 1)];
            r += w * ((p & 1023u) / 1023.0f - offset) / gain;
            g += w * (((p >> 10) & 1023u) / 1023.0f - offset) / gain;
            b += w * (((p >> 20) & 1023u) / 1023.0f - offset) / gain;
            total += w;
        }
    }
    r /= total;
    g /= total;
    b /= total;

    float l = kr * r + kg * g + kb * b;
    unsigned short *out = (unsigned short *)(chroma + cy * chroma_pitch) + 2 * cx;
    out[0] = (unsigned short)(to_u10(512.0f + cscale * (b - l) / (2.0f * (1.0f - kb))) << 6);
    out[1] = (unsigned short)(to_u10(512.0f + cscale * (r - l) / (2.0f * (1.0f - kr))) << 6);
}

}
