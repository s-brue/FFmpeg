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

/* Downscaled luma of both frames for the optical flow engine, plus the sum of
 * their absolute differences, used to detect scene changes. */
layout (set = 0, binding = 0) uniform sampler2D prev_luma;
layout (set = 0, binding = 1) uniform sampler2D cur_luma;
/* [0] current frame (flow INPUT), [1] previous frame (flow REFERENCE) */
layout (set = 0, binding = 2) uniform writeonly image2D out_gray[2];
layout (set = 0, binding = 3, std430) buffer Stats { uint diff_sum; };

layout (push_constant, scalar) uniform pushConstants {
    ivec2 size; /* visible luma size */
    int div;
};

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, imageSize(out_gray[0]))))
        return;

    float cur = 0.0, prev = 0.0;
    for (int j = 0; j < div; j++) {
        for (int i = 0; i < div; i++) {
            ivec2 p = min(pos * div + ivec2(i, j), size - 1);
            cur  += texelFetch(cur_luma, p, 0).r;
            prev += texelFetch(prev_luma, p, 0).r;
        }
    }
    cur  /= float(div * div);
    prev /= float(div * div);

    imageStore(out_gray[0], pos, vec4(cur));
    imageStore(out_gray[1], pos, vec4(prev));
    atomicAdd(diff_sum, uint(abs(cur - prev) * 255.0 + 0.5));
}
