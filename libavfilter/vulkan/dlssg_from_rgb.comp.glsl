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

/* R'G'B' back to semi-planar Y'CbCr; the exact inverse of dlssg_to_rgb. */
layout (set = 0, binding = 0) uniform sampler2D rgb_img;
layout (set = 0, binding = 1) uniform writeonly image2D out_luma;
layout (set = 0, binding = 2) uniform writeonly image2D out_chroma;

layout (push_constant, scalar) uniform pushConstants {
    ivec2 size;
    ivec2 sub;
    ivec2 cosited;
    vec2  k;
    float cscale;
    float cmid;
};

vec3 rgb_at(ivec2 p)
{
    return texelFetch(rgb_img, clamp(p, ivec2(0), size - 1), 0).rgb;
}

float luma_of(vec3 c)
{
    return dot(c, vec3(k.x, 1.0 - k.x - k.y, k.y));
}

/* One invocation per chroma sample, covering its block of luma samples. */
void main()
{
    ivec2 cpos = ivec2(gl_GlobalInvocationID.xy);
    ivec2 block = ivec2(1) << sub;
    ivec2 csize = (size + block - 1) >> sub;
    if (any(greaterThanEqual(cpos, csize)))
        return;

    ivec2 origin = cpos * block;
    for (int j = 0; j < block.y; j++) {
        for (int i = 0; i < block.x; i++) {
            ivec2 p = origin + ivec2(i, j);
            if (all(lessThan(p, size)))
                imageStore(out_luma, p, vec4(luma_of(rgb_at(p))));
        }
    }

    /* Filter RGB down to the chroma position; [1 2 1] when co-sited. */
    vec3 sum = vec3(0.0);
    float total = 0.0;
    ivec2 first = ivec2(cosited.x != 0 && block.x > 1 ? -1 : 0,
                        cosited.y != 0 && block.y > 1 ? -1 : 0);
    ivec2 last  = ivec2(cosited.x != 0 && block.x > 1 ? 1 : block.x - 1,
                        cosited.y != 0 && block.y > 1 ? 1 : block.y - 1);
    for (int j = first.y; j <= last.y; j++) {
        for (int i = first.x; i <= last.x; i++) {
            float w = (cosited.x != 0 && block.x > 1 && i == 0 ? 2.0 : 1.0) *
                      (cosited.y != 0 && block.y > 1 && j == 0 ? 2.0 : 1.0);
            sum += w * rgb_at(origin + ivec2(i, j));
            total += w;
        }
    }
    vec3 c = sum / total;
    float y = luma_of(c);
    float cb = (c.b - y) / (2.0 * (1.0 - k.y)) / cscale + cmid;
    float cr = (c.r - y) / (2.0 * (1.0 - k.x)) / cscale + cmid;
    imageStore(out_chroma, cpos, vec4(cb, cr, 0.0, 1.0));
}
