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

#pragma shader_stage(compute)

#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require

layout (local_size_x_id = 253, local_size_y_id = 254, local_size_z_id = 255) in;

/*
 * Turns raw optical flow into the motion vectors DLSS-G is given. Raw flow is
 * noise on flat or defocused areas, which shows up as blotches, so:
 *   CHECK    keep only vectors that the backward flow agrees with
 *   PUSH     average the kept vectors down a pyramid
 *   PULL     fill the holes from the coarser levels
 *   MEDIAN   median filter
 *   UPSAMPLE scale to full resolution, in full resolution pixels
 */
#define CHECK    0
#define PUSH     1
#define PULL     2
#define MEDIAN   3
#define UPSAMPLE 4

#define MAX_LEVELS 14

layout (set = 0, binding = 0) uniform isampler2D flow_fwd; /* current -> previous, S10.5 */
layout (set = 0, binding = 1) uniform isampler2D flow_bwd; /* previous -> current, S10.5 */
layout (set = 0, binding = 2, rgba16f) uniform image2D pyr[MAX_LEVELS]; /* xy vector, z valid */
layout (set = 0, binding = 3, rg16f) uniform image2D smoothed;
layout (set = 0, binding = 4) uniform writeonly image2D mvec;

layout (push_constant, scalar) uniform pushConstants {
    int   mode;
    int   level;
    int   radius;     /* median radius, 0..2 */
    float tolerance;  /* consistency tolerance in flow pixels, <= 0 disables */
    vec2  scale;      /* full resolution / flow resolution */
};

vec2 backward_at(vec2 p)
{
    ivec2 size = textureSize(flow_bwd, 0);
    p = clamp(p, vec2(0.0), vec2(size - 1));
    ivec2 a = ivec2(p), b = min(a + 1, size - 1);
    vec2 f = p - vec2(a);
    vec2 top = mix(vec2(texelFetch(flow_bwd, a, 0).rg), vec2(texelFetch(flow_bwd, ivec2(b.x, a.y), 0).rg), f.x);
    vec2 bot = mix(vec2(texelFetch(flow_bwd, ivec2(a.x, b.y), 0).rg), vec2(texelFetch(flow_bwd, b, 0).rg), f.x);
    return mix(top, bot, f.y) / 32.0;
}

void check(ivec2 pos)
{
    if (any(greaterThanEqual(pos, imageSize(pyr[0]))))
        return;
    vec2 f = vec2(texelFetch(flow_fwd, pos, 0).rg) / 32.0;
    bool ok = true;
    if (tolerance > 0.0)
        ok = length(f + backward_at(vec2(pos) + f)) <= tolerance + 0.05 * length(f);
    imageStore(pyr[0], pos, ok ? vec4(f, 1.0, 0.0) : vec4(0.0));
}

void push_level(ivec2 pos)
{
    if (any(greaterThanEqual(pos, imageSize(pyr[level]))))
        return;
    ivec2 size = imageSize(pyr[level - 1]);
    vec2 sum = vec2(0.0);
    float n = 0.0;
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            ivec2 p = 2 * pos + ivec2(i, j);
            if (all(lessThan(p, size))) {
                vec4 v = imageLoad(pyr[level - 1], p);
                if (v.z > 0.5) {
                    sum += v.xy;
                    n += 1.0;
                }
            }
        }
    }
    imageStore(pyr[level], pos, n > 0.0 ? vec4(sum / n, 1.0, 0.0) : vec4(0.0));
}

void pull_level(ivec2 pos)
{
    if (any(greaterThanEqual(pos, imageSize(pyr[level]))))
        return;
    if (imageLoad(pyr[level], pos).z > 0.5)
        return;
    ivec2 size = imageSize(pyr[level + 1]);
    vec2 p = clamp((vec2(pos) - 0.5) / 2.0, vec2(0.0), vec2(size - 1));
    ivec2 a = ivec2(p), b = min(a + 1, size - 1);
    vec2 f = p - vec2(a);
    vec2 v = mix(mix(imageLoad(pyr[level + 1], a).xy, imageLoad(pyr[level + 1], ivec2(b.x, a.y)).xy, f.x),
                 mix(imageLoad(pyr[level + 1], ivec2(a.x, b.y)).xy, imageLoad(pyr[level + 1], b).xy, f.x), f.y);
    imageStore(pyr[level], pos, vec4(v, 1.0, 0.0));
}

float median_of(inout float v[25], int n)
{
    /* partial selection sort up to the middle element */
    for (int i = 0; i <= n / 2; i++) {
        int m = i;
        for (int j = i + 1; j < n; j++)
            if (v[j] < v[m])
                m = j;
        float t = v[i];
        v[i] = v[m];
        v[m] = t;
    }
    return v[n / 2];
}

void median_filter(ivec2 pos)
{
    ivec2 size = imageSize(pyr[0]);
    if (any(greaterThanEqual(pos, size)))
        return;
    float x[25], y[25];
    int n = 0;
    for (int j = -radius; j <= radius; j++) {
        for (int i = -radius; i <= radius; i++) {
            vec2 v = imageLoad(pyr[0], clamp(pos + ivec2(i, j), ivec2(0), size - 1)).xy;
            x[n] = v.x;
            y[n] = v.y;
            n++;
        }
    }
    imageStore(smoothed, pos, vec4(median_of(x, n), median_of(y, n), 0.0, 0.0));
}

void upsample(ivec2 pos)
{
    if (any(greaterThanEqual(pos, imageSize(mvec))))
        return;
    ivec2 size = imageSize(smoothed);
    vec2 p = clamp((vec2(pos) + 0.5) / scale - 0.5, vec2(0.0), vec2(size - 1));
    ivec2 a = ivec2(p), b = min(a + 1, size - 1);
    vec2 f = p - vec2(a);
    vec2 v = mix(mix(imageLoad(smoothed, a).xy, imageLoad(smoothed, ivec2(b.x, a.y)).xy, f.x),
                 mix(imageLoad(smoothed, ivec2(a.x, b.y)).xy, imageLoad(smoothed, b).xy, f.x), f.y);
    imageStore(mvec, pos, vec4(v * scale, 0.0, 0.0));
}

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    switch (mode) {
    case CHECK:    check(pos);         break;
    case PUSH:     push_level(pos);    break;
    case PULL:     pull_level(pos);    break;
    case MEDIAN:   median_filter(pos); break;
    case UPSAMPLE: upsample(pos);      break;
    }
}
