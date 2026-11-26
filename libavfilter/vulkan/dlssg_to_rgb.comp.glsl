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

/* Semi-planar Y'CbCr to the R'G'B' image DLSS-G works on. The range is not
 * expanded, so that nothing is clipped and the way back is exact. */
layout (set = 0, binding = 0) uniform sampler2D luma_img;
layout (set = 0, binding = 1) uniform sampler2D chroma_img;
layout (set = 0, binding = 2) uniform writeonly image2D out_rgb;

layout (push_constant, scalar) uniform pushConstants {
    ivec2 size;     /* visible luma size */
    ivec2 sub;      /* log2 chroma subsampling */
    ivec2 cosited;  /* chroma sits on the first luma sample in x / y */
    vec2  k;        /* Kr, Kb */
    float cscale;   /* chroma excursion relative to luma excursion */
    float cmid;     /* neutral chroma value */
};

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, size)))
        return;

    ivec2 csize = (size + (ivec2(1) << sub) - 1) >> sub;
    vec2 scale = vec2(ivec2(1) << sub);
    vec2 offset = vec2(cosited.x != 0 ? 0.0 : (scale.x - 1.0) * 0.5,
                       cosited.y != 0 ? 0.0 : (scale.y - 1.0) * 0.5);
    vec2 cp = (vec2(pos) - offset) / scale;
    ivec2 base = ivec2(floor(cp));
    vec2 f = cp - vec2(base);

    ivec2 a = clamp(base,                ivec2(0), csize - 1);
    ivec2 b = clamp(base + ivec2(1, 0),  ivec2(0), csize - 1);
    ivec2 c = clamp(base + ivec2(0, 1),  ivec2(0), csize - 1);
    ivec2 d = clamp(base + ivec2(1, 1),  ivec2(0), csize - 1);
    vec2 uv = mix(mix(texelFetch(chroma_img, a, 0).rg, texelFetch(chroma_img, b, 0).rg, f.x),
                  mix(texelFetch(chroma_img, c, 0).rg, texelFetch(chroma_img, d, 0).rg, f.x), f.y);

    float y  = texelFetch(luma_img, pos, 0).r;
    float cb = (uv.x - cmid) * cscale;
    float cr = (uv.y - cmid) * cscale;

    float r  = y + 2.0 * (1.0 - k.x) * cr;
    float bl = y + 2.0 * (1.0 - k.y) * cb;
    float g  = (y - k.x * r - k.y * bl) / (1.0 - k.x - k.y);

    imageStore(out_rgb, pos, vec4(r, g, bl, 1.0));
}
