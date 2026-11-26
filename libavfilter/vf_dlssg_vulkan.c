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
 * Frame rate multiplication with NVIDIA DLSS Frame Generation.
 *
 * DLSS-G expects what a game engine knows and a video does not:
 *   motion vectors  NVIDIA optical flow (VK_NV_optical_flow), cleaned up
 *   depth           constant
 *   camera          fixed, identity matrices
 *
 * All submissions go to a single compute queue, so submission order plus full
 * barriers orders them; the optical flow queue is joined with two timeline
 * semaphores.
 */

#include <stdlib.h>

#include "libavutil/avstring.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/vulkan.h"

#include "avfilter.h"
#include "filters.h"
#include "ngx_dlssg.h"
#include "video.h"
#include "vulkan_filter.h"

#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

extern const unsigned char ff_dlssg_flowgray_comp_spv_data[];
extern const unsigned int  ff_dlssg_flowgray_comp_spv_len;
extern const unsigned char ff_dlssg_to_rgb_comp_spv_data[];
extern const unsigned int  ff_dlssg_to_rgb_comp_spv_len;
extern const unsigned char ff_dlssg_from_rgb_comp_spv_data[];
extern const unsigned int  ff_dlssg_from_rgb_comp_spv_len;
extern const unsigned char ff_dlssg_vectors_comp_spv_data[];
extern const unsigned int  ff_dlssg_vectors_comp_spv_len;

#define MAX_FACTOR     6
#define MAX_LEVELS     14   /* matches dlssg_vectors.comp.glsl */
#define NB_CONTEXTS    16

enum { VEC_CHECK, VEC_PUSH, VEC_PULL, VEC_MEDIAN, VEC_UPSAMPLE };

typedef struct GrayPush {
    int32_t size[2];
    int32_t div;
} GrayPush;

typedef struct ColorPush {
    int32_t size[2];
    int32_t sub[2];
    int32_t cosited[2];
    float   k[2];
    float   cscale;
    float   cmid;
} ColorPush;

typedef struct VectorPush {
    int32_t mode;
    int32_t level;
    int32_t radius;
    float   tolerance;
    float   scale[2];
} VectorPush;

/* A filter-owned image. */
typedef struct DLSSGImage {
    VkImage        img;
    VkDeviceMemory mem;
    VkImageView    view;
    VkImageView    view_sint;   ///< integer view of the optical flow output
    VkImageLayout  layout;      ///< layout after the last recorded command
    VkFormat       format;
    int            width, height;
} DLSSGImage;

typedef struct DLSSGVulkanContext {
    FFVulkanContext vkctx;

    /* options */
    int    factor;
    int    flow_div;
    float  tolerance;
    int    median;
    float  scene_threshold;
    char  *libpath;

    AVVulkanDeviceQueueFamily  qf;      ///< compute family, one queue only
    AVVulkanDeviceQueueFamily *qf_of;   ///< optical flow family

    FFVkExecPool e;
    FFVkExecPool e_of;

    FFVulkanShader gray, to_rgb, from_rgb, vectors;
    VkSampler      sampler;

    VkSemaphore sem_gray;       ///< compute -> optical flow
    VkSemaphore sem_flow;       ///< optical flow -> compute
    uint64_t    gen;

    VkOpticalFlowSessionNV session;
    DLSSGImage gray_img[2];     ///< [0] current (INPUT), [1] previous (REFERENCE)
    DLSSGImage flow_img[2];     ///< [0] forward, [1] backward
    DLSSGImage pyr[MAX_LEVELS];
    DLSSGImage smoothed;
    DLSSGImage mvec;
    DLSSGImage depth;
    DLSSGImage color[2];        ///< DLSS-G keeps history: alternate the input
    DLSSGImage out;
    int        nb_levels;
    int        color_idx;

    FFVkBuffer stats;           ///< host visible, luma difference sum
    uint32_t  *stats_map;

    FFNGXDlssg *ngx;
    int         count;          ///< generated frames per input pair

    int width, height;
    int flow_width, flow_height;
    int depth_bits;

    AVFrame *prev;              ///< last input frame
    int      history_valid;     ///< DLSS-G holds the frame before the current one
} DLSSGVulkanContext;

#define OFFSET(x) offsetof(DLSSGVulkanContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)

static const AVOption dlssg_vulkan_options[] = {
    { "factor", "frame rate multiplier (limited by the GPU)", OFFSET(factor),
      AV_OPT_TYPE_INT, { .i64 = 2 }, 2, MAX_FACTOR, FLAGS },
    { "flow_div", "downscale before optical flow, 0 chooses by resolution", OFFSET(flow_div),
      AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 8, FLAGS },
    { "tolerance", "forward/backward flow consistency tolerance in flow pixels, 0 disables", OFFSET(tolerance),
      AV_OPT_TYPE_FLOAT, { .dbl = 1.0 }, 0, 100, FLAGS },
    { "median", "motion vector median filter radius", OFFSET(median),
      AV_OPT_TYPE_INT, { .i64 = 2 }, 0, 2, FLAGS },
    { "scene", "mean luma difference treated as a scene change, 0 disables", OFFSET(scene_threshold),
      AV_OPT_TYPE_FLOAT, { .dbl = 0.2 }, 0, 1, FLAGS },
    { "libpath", "directory with the DLSS-G library (default: $DLSSG_LIB_PATH, else next to the program)", OFFSET(libpath),
      AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(dlssg_vulkan);

/* ---- images and barriers ---- */

static void free_image(DLSSGVulkanContext *s, DLSSGImage *im)
{
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    AVVulkanDeviceContext *hwctx = vkctx->hwctx;

    if (im->view)
        vk->DestroyImageView(hwctx->act_dev, im->view, hwctx->alloc);
    if (im->view_sint)
        vk->DestroyImageView(hwctx->act_dev, im->view_sint, hwctx->alloc);
    if (im->img)
        vk->DestroyImage(hwctx->act_dev, im->img, hwctx->alloc);
    if (im->mem)
        vk->FreeMemory(hwctx->act_dev, im->mem, hwctx->alloc);
    memset(im, 0, sizeof(*im));
}

static int create_view(DLSSGVulkanContext *s, VkImage img, VkFormat format, VkImageView *view)
{
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    VkImageViewCreateInfo info = {
        .sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image      = img,
        .viewType   = VK_IMAGE_VIEW_TYPE_2D,
        .format     = format,
        .components = ff_comp_identity_map,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
        },
    };
    VkResult ret = vk->CreateImageView(vkctx->hwctx->act_dev, &info,
                                       vkctx->hwctx->alloc, view);
    if (ret != VK_SUCCESS) {
        av_log(s, AV_LOG_ERROR, "Failed to create image view: %s\n", ff_vk_ret2str(ret));
        return AVERROR_EXTERNAL;
    }
    return 0;
}

/* of_usage != 0 marks an optical flow input or output, which is shared with the
 * optical flow queue family. */
static int create_image(DLSSGVulkanContext *s, DLSSGImage *im, VkFormat format,
                        int width, int height, VkImageUsageFlags usage,
                        VkOpticalFlowUsageFlagsNV of_usage)
{
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    AVVulkanDeviceContext *hwctx = vkctx->hwctx;
    const int flow_out = of_usage == VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV;
    uint32_t families[2] = { s->qf.idx, s->qf_of->idx };
    VkOpticalFlowImageFormatInfoNV of_info = {
        .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV,
        .usage = of_usage,
    };
    VkImageCreateInfo info = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext         = of_usage ? &of_info : NULL,
        .flags         = flow_out ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = format,
        .extent        = { width, height, 1 },
        .mipLevels     = 1,
        .arrayLayers   = 1,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImageMemoryRequirementsInfo2 req_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
    };
    VkMemoryDedicatedRequirements ded_req = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
    };
    VkMemoryRequirements2 req = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        .pNext = &ded_req,
    };
    VkMemoryDedicatedAllocateInfo ded = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    };
    VkResult ret;
    int err;

    if (of_usage && families[0] != families[1]) {
        info.sharingMode           = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices   = families;
    }

    im->format = format;
    im->width  = width;
    im->height = height;
    im->layout = VK_IMAGE_LAYOUT_UNDEFINED;

    ret = vk->CreateImage(hwctx->act_dev, &info, hwctx->alloc, &im->img);
    if (ret != VK_SUCCESS) {
        av_log(s, AV_LOG_ERROR, "Failed to create %ix%i image: %s\n",
               width, height, ff_vk_ret2str(ret));
        return AVERROR_EXTERNAL;
    }

    req_info.image = ded.image = im->img;
    vk->GetImageMemoryRequirements2(hwctx->act_dev, &req_info, &req);
    err = ff_vk_alloc_mem(vkctx, &req.memoryRequirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          &ded, NULL, &im->mem);
    if (err < 0)
        return err;

    ret = vk->BindImageMemory2(hwctx->act_dev, 1, &(VkBindImageMemoryInfo) {
        .sType  = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
        .image  = im->img,
        .memory = im->mem,
    });
    if (ret != VK_SUCCESS) {
        av_log(s, AV_LOG_ERROR, "Failed to bind image memory: %s\n", ff_vk_ret2str(ret));
        return AVERROR_EXTERNAL;
    }

    RET(create_view(s, im->img, format, &im->view));
    if (flow_out)
        RET(create_view(s, im->img, VK_FORMAT_R16G16_SINT, &im->view_sint));

    return 0;
fail:
    return err;
}

static void transition(DLSSGVulkanContext *s, FFVkExecContext *exec,
                       DLSSGImage *im, VkImageLayout layout)
{
    FFVulkanFunctions *vk = &s->vkctx.vkfn;
    VkImageMemoryBarrier2 bar = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout     = im->layout,
        .newLayout     = layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image         = im->img,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
        },
    };

    if (im->layout == layout)
        return;
    vk->CmdPipelineBarrier2(exec->buf, &(VkDependencyInfo) {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &bar,
    });
    im->layout = layout;
}

static void full_barrier(DLSSGVulkanContext *s, FFVkExecContext *exec)
{
    FFVulkanFunctions *vk = &s->vkctx.vkfn;
    VkMemoryBarrier2 bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
                         VK_ACCESS_2_HOST_READ_BIT,
    };
    vk->CmdPipelineBarrier2(exec->buf, &(VkDependencyInfo) {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers    = &bar,
    });
}

/* Start a command buffer that sees everything submitted before it. */
static int begin_exec(DLSSGVulkanContext *s, FFVkExecContext **exec)
{
    int err;

    *exec = ff_vk_exec_get(&s->vkctx, &s->e);
    err = ff_vk_exec_start(&s->vkctx, *exec);
    if (err < 0)
        return err;
    full_barrier(s, *exec);
    return 0;
}

static void dispatch(DLSSGVulkanContext *s, FFVkExecContext *exec,
                     const FFVulkanShader *shd, int width, int height)
{
    s->vkctx.vkfn.CmdDispatch(exec->buf,
                              (width  + shd->lg_size[0] - 1) / shd->lg_size[0],
                              (height + shd->lg_size[1] - 1) / shd->lg_size[1], 1);
}

/* Make an input or output frame usable by this submission. */
static int use_frame(DLSSGVulkanContext *s, FFVkExecContext *exec, AVFrame *f,
                     VkImageView views[AV_NUM_DATA_POINTERS],
                     VkPipelineStageFlags2 stage, VkAccessFlags2 access, VkImageLayout layout)
{
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    VkImageMemoryBarrier2 bar[AV_NUM_DATA_POINTERS];
    int nb_bar = 0;
    int err;

    err = ff_vk_exec_add_dep_frame(vkctx, exec, f, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, stage);
    if (err < 0)
        return err;
    if (views) {
        err = ff_vk_create_imageviews(vkctx, exec, views, f, FF_VK_REP_FLOAT);
        if (err < 0)
            return err;
    }
    ff_vk_frame_barrier(vkctx, exec, f, bar, &nb_bar, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        stage, access, layout, VK_QUEUE_FAMILY_IGNORED);
    vk->CmdPipelineBarrier2(exec->buf, &(VkDependencyInfo) {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = nb_bar,
        .pImageMemoryBarriers    = bar,
    });
    return 0;
}

/* ---- colour ---- */

static ColorPush color_params(DLSSGVulkanContext *s, const AVFrame *f)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(s->vkctx.output_format);
    ColorPush p = {
        .size = { s->width, s->height },
        .sub  = { desc->log2_chroma_w, desc->log2_chroma_h },
        .k    = { 0.2126f, 0.0722f },
    };

    switch (f->colorspace) {
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
        p.k[0] = 0.299f;  p.k[1] = 0.114f;
        break;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
        p.k[0] = 0.2627f; p.k[1] = 0.0593f;
        break;
    case AVCOL_SPC_BT709:
        break;
    default:
        if (s->height < 720) {
            p.k[0] = 0.299f;  p.k[1] = 0.114f;
        }
        break;
    }

    p.cosited[0] = f->chroma_location != AVCHROMA_LOC_CENTER &&
                   f->chroma_location != AVCHROMA_LOC_TOP &&
                   f->chroma_location != AVCHROMA_LOC_BOTTOM;
    p.cosited[1] = f->chroma_location == AVCHROMA_LOC_TOPLEFT ||
                   f->chroma_location == AVCHROMA_LOC_TOP;
    p.cscale = f->color_range == AVCOL_RANGE_JPEG ? 1.0f : 219.0f / 224.0f;
    /* Formats with more than 8 bits keep them in the high bits of 16. */
    p.cmid = s->depth_bits == 8 ? 128.0f / 255.0f : 32768.0f / 65535.0f;
    return p;
}

/* Record the conversion of src into the next DLSS-G colour image. */
static int record_to_rgb(DLSSGVulkanContext *s, FFVkExecContext *exec,
                         VkImageView *src_views, const AVFrame *src)
{
    FFVulkanContext *vkctx = &s->vkctx;
    DLSSGImage *dst = &s->color[s->color_idx];
    ColorPush push = color_params(s, src);

    transition(s, exec, dst, VK_IMAGE_LAYOUT_GENERAL);
    for (int i = 0; i < 2; i++)
        ff_vk_shader_update_img(vkctx, exec, &s->to_rgb, 0, i, 0, src_views[i],
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, s->sampler);
    ff_vk_shader_update_img(vkctx, exec, &s->to_rgb, 0, 2, 0, dst->view,
                            VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
    ff_vk_exec_bind_shader(vkctx, exec, &s->to_rgb);
    ff_vk_shader_update_push_const(vkctx, exec, &s->to_rgb, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
    dispatch(s, exec, &s->to_rgb, s->width, s->height);
    full_barrier(s, exec);
    return 0;
}

/* ---- DLSS-G ---- */

static FFNGXImage ngx_image(const DLSSGImage *im)
{
    return (FFNGXImage) {
        .image = im->img, .view = im->view, .format = im->format,
        .width = im->width, .height = im->height,
    };
}

static int record_evaluate(DLSSGVulkanContext *s, FFVkExecContext *exec, int index, int reset)
{
    DLSSGImage *color = &s->color[s->color_idx];
    FFNGXImage c, d, m, o;
    unsigned ret;

    transition(s, exec, color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(s, exec, &s->mvec, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(s, exec, &s->depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    c = ngx_image(color);
    d = ngx_image(&s->depth);
    m = ngx_image(&s->mvec);
    o = ngx_image(&s->out);

    ret = ff_ngx_dlssg_evaluate(s->ngx, exec->buf, &c, &d, &m, &o, index, s->count, reset);
    if (ret) {
        av_log(s, AV_LOG_ERROR, "DLSS-G evaluation failed: 0x%08x\n", ret);
        return AVERROR_EXTERNAL;
    }
    full_barrier(s, exec);
    return 0;
}

static void record_zero_vectors(DLSSGVulkanContext *s, FFVkExecContext *exec)
{
    const VkClearColorValue zero = { 0 };
    const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    transition(s, exec, &s->mvec, VK_IMAGE_LAYOUT_GENERAL);
    s->vkctx.vkfn.CmdClearColorImage(exec->buf, s->mvec.img, VK_IMAGE_LAYOUT_GENERAL,
                                     &zero, 1, &range);
    full_barrier(s, exec);
}

/* Give DLSS-G a first frame to interpolate from. */
static int seed_history(DLSSGVulkanContext *s, AVFrame *f)
{
    VkImageView views[AV_NUM_DATA_POINTERS];
    FFVkExecContext *exec;
    int err;

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;
    RET(use_frame(s, exec, f, views, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    RET(record_to_rgb(s, exec, views, f));
    record_zero_vectors(s, exec);
    for (int i = 1; i <= s->count; i++)
        RET(record_evaluate(s, exec, i, 1));
    RET(ff_vk_exec_submit(&s->vkctx, exec));
    s->color_idx ^= 1;
    s->history_valid = 1;
    return 0;
fail:
    ff_vk_exec_discard(&s->vkctx, exec);
    return err;
}

/* ---- motion ---- */

/* Grays for the flow engine, current frame to RGB, scene change measure, and
 * the optical flow execution itself. */
static int compute_flow(DLSSGVulkanContext *s, AVFrame *prev, AVFrame *cur, int *scene_change)
{
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    VkImageView prev_views[AV_NUM_DATA_POINTERS];
    VkImageView cur_views[AV_NUM_DATA_POINTERS];
    GrayPush push = { { s->width, s->height }, s->flow_div };
    FFVkExecContext *exec, *first;
    int err;

    s->gen++;

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;
    first = exec;

    RET(use_frame(s, exec, prev, prev_views, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    RET(use_frame(s, exec, cur, cur_views, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));

    /* The previous flow execution must be done reading the grays. */
    ff_vk_exec_add_dep_wait_sem(vkctx, exec, s->sem_flow, s->gen - 1,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    ff_vk_exec_add_dep_signal_sem(vkctx, exec, s->sem_gray, s->gen,
                                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    vk->CmdFillBuffer(exec->buf, s->stats.buf, 0, VK_WHOLE_SIZE, 0);
    full_barrier(s, exec);

    ff_vk_shader_update_img(vkctx, exec, &s->gray, 0, 0, 0, prev_views[0],
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, s->sampler);
    ff_vk_shader_update_img(vkctx, exec, &s->gray, 0, 1, 0, cur_views[0],
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, s->sampler);
    for (int i = 0; i < 2; i++)
        ff_vk_shader_update_img(vkctx, exec, &s->gray, 0, 2, i, s->gray_img[i].view,
                                VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
    RET(ff_vk_shader_update_desc_buffer(vkctx, exec, &s->gray, 0, 3, 0, &s->stats,
                                        0, s->stats.size, VK_FORMAT_UNDEFINED));
    ff_vk_exec_bind_shader(vkctx, exec, &s->gray);
    ff_vk_shader_update_push_const(vkctx, exec, &s->gray, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
    dispatch(s, exec, &s->gray, s->flow_width, s->flow_height);
    full_barrier(s, exec);

    RET(record_to_rgb(s, exec, cur_views, cur));
    RET(ff_vk_exec_submit(vkctx, exec));

    exec = ff_vk_exec_get(vkctx, &s->e_of);
    err = ff_vk_exec_start(vkctx, exec);
    if (err < 0)
        return err;
    ff_vk_exec_add_dep_wait_sem(vkctx, exec, s->sem_gray, s->gen,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    ff_vk_exec_add_dep_signal_sem(vkctx, exec, s->sem_flow, s->gen,
                                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    vk->CmdOpticalFlowExecuteNV(exec->buf, s->session, &(VkOpticalFlowExecuteInfoNV) {
        .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_EXECUTE_INFO_NV,
    });
    RET(ff_vk_exec_submit(vkctx, exec));

    ff_vk_exec_wait(vkctx, first);
    *scene_change = s->scene_threshold > 0 &&
                    s->stats_map[0] / (255.0 * s->flow_width * s->flow_height) > s->scene_threshold;
    return 0;
fail:
    ff_vk_exec_discard(vkctx, exec);
    return err;
}

static void vector_pass(DLSSGVulkanContext *s, FFVkExecContext *exec, VectorPush *push,
                        int mode, int level, int width, int height)
{
    push->mode  = mode;
    push->level = level;
    ff_vk_shader_update_push_const(&s->vkctx, exec, &s->vectors, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(*push), push);
    dispatch(s, exec, &s->vectors, width, height);
    full_barrier(s, exec);
}

static int build_vectors(DLSSGVulkanContext *s, int scene_change)
{
    FFVulkanContext *vkctx = &s->vkctx;
    VectorPush push = {
        .radius    = s->median,
        .tolerance = s->tolerance,
        .scale     = { (float)s->width / s->flow_width, (float)s->height / s->flow_height },
    };
    FFVkExecContext *exec;
    int err;

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;
    ff_vk_exec_add_dep_wait_sem(vkctx, exec, s->sem_flow, s->gen,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    if (scene_change) {
        record_zero_vectors(s, exec);
        return ff_vk_exec_submit(vkctx, exec);
    }

    transition(s, exec, &s->mvec, VK_IMAGE_LAYOUT_GENERAL);
    for (int i = 0; i < 2; i++)
        ff_vk_shader_update_img(vkctx, exec, &s->vectors, 0, i, 0, s->flow_img[i].view_sint,
                                VK_IMAGE_LAYOUT_GENERAL, s->sampler);
    /* every element of the array has to be bound: repeat the last level */
    for (int i = 0; i < MAX_LEVELS; i++)
        ff_vk_shader_update_img(vkctx, exec, &s->vectors, 0, 2, i,
                                s->pyr[FFMIN(i, s->nb_levels - 1)].view,
                                VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
    ff_vk_shader_update_img(vkctx, exec, &s->vectors, 0, 3, 0, s->smoothed.view,
                            VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
    ff_vk_shader_update_img(vkctx, exec, &s->vectors, 0, 4, 0, s->mvec.view,
                            VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
    ff_vk_exec_bind_shader(vkctx, exec, &s->vectors);

    vector_pass(s, exec, &push, VEC_CHECK, 0, s->flow_width, s->flow_height);
    for (int l = 1; l < s->nb_levels; l++)
        vector_pass(s, exec, &push, VEC_PUSH, l, s->pyr[l].width, s->pyr[l].height);
    for (int l = s->nb_levels - 2; l >= 0; l--)
        vector_pass(s, exec, &push, VEC_PULL, l, s->pyr[l].width, s->pyr[l].height);
    vector_pass(s, exec, &push, VEC_MEDIAN, 0, s->flow_width, s->flow_height);
    vector_pass(s, exec, &push, VEC_UPSAMPLE, 0, s->width, s->height);

    return ff_vk_exec_submit(vkctx, exec);
}

/* Evaluate intermediate frame `index` and, unless there is a scene change,
 * write it into out. */
static int generate(DLSSGVulkanContext *s, AVFrame *out, const AVFrame *props,
                    int index, int scene_change)
{
    FFVulkanContext *vkctx = &s->vkctx;
    VkImageView views[AV_NUM_DATA_POINTERS];
    ColorPush push = color_params(s, props);
    FFVkExecContext *exec;
    int err;

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;

    RET(record_evaluate(s, exec, index, scene_change));

    if (!scene_change) {
        const int cw = AV_CEIL_RSHIFT(s->width, push.sub[0]);
        const int ch = AV_CEIL_RSHIFT(s->height, push.sub[1]);

        RET(use_frame(s, exec, out, views, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL));
        ff_vk_shader_update_img(vkctx, exec, &s->from_rgb, 0, 0, 0, s->out.view,
                                VK_IMAGE_LAYOUT_GENERAL, s->sampler);
        ff_vk_shader_update_img(vkctx, exec, &s->from_rgb, 0, 1, 0, views[0],
                                VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
        ff_vk_shader_update_img(vkctx, exec, &s->from_rgb, 0, 2, 0, views[1],
                                VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE);
        ff_vk_exec_bind_shader(vkctx, exec, &s->from_rgb);
        ff_vk_shader_update_push_const(vkctx, exec, &s->from_rgb, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(push), &push);
        dispatch(s, exec, &s->from_rgb, cw, ch);
    }

    return ff_vk_exec_submit(vkctx, exec);
fail:
    ff_vk_exec_discard(vkctx, exec);
    return err;
}

/* ---- frame scheduling ---- */

static int copy_frame(DLSSGVulkanContext *s, AVFrame *out, AVFrame *src)
{
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(vkctx->output_format);
    AVVkFrame *src_vk = (AVVkFrame *)src->data[0];
    AVVkFrame *out_vk = (AVVkFrame *)out->data[0];
    const int src_images = ff_vk_count_images(src_vk);
    const int out_images = ff_vk_count_images(out_vk);
    FFVkExecContext *exec;
    int err;

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;
    RET(use_frame(s, exec, src, NULL, VK_PIPELINE_STAGE_2_COPY_BIT,
                  VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));
    RET(use_frame(s, exec, out, NULL, VK_PIPELINE_STAGE_2_COPY_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));

    for (int i = 0; i < av_pix_fmt_count_planes(vkctx->output_format); i++) {
        VkImageCopy region = {
            .srcSubresource = { .aspectMask = ff_vk_aspect_flag(src, i), .layerCount = 1 },
            .dstSubresource = { .aspectMask = ff_vk_aspect_flag(out, i), .layerCount = 1 },
            .extent = {
                i ? AV_CEIL_RSHIFT(s->width,  desc->log2_chroma_w) : s->width,
                i ? AV_CEIL_RSHIFT(s->height, desc->log2_chroma_h) : s->height,
                1,
            },
        };
        vk->CmdCopyImage(exec->buf,
                         src_vk->img[FFMIN(i, src_images - 1)], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         out_vk->img[FFMIN(i, out_images - 1)], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         1, &region);
    }
    return ff_vk_exec_submit(vkctx, exec);
fail:
    ff_vk_exec_discard(vkctx, exec);
    return err;
}

static AVFrame *new_output(AVFilterContext *ctx, const AVFrame *props, int64_t pts, int64_t duration)
{
    AVFilterLink *outlink = ctx->outputs[0];
    AVFrame *out = ff_get_video_buffer(outlink, outlink->w, outlink->h);

    if (!out)
        return NULL;
    if (av_frame_copy_props(out, props) < 0) {
        av_frame_free(&out);
        return NULL;
    }
    out->pts = pts;
    out->duration = duration;
    return out;
}

static int send_copy(AVFilterContext *ctx, AVFrame *src, int64_t pts, int64_t duration)
{
    DLSSGVulkanContext *s = ctx->priv;
    AVFrame *out = new_output(ctx, src, pts, duration);
    int err;

    if (!out)
        return AVERROR(ENOMEM);
    err = copy_frame(s, out, src);
    if (err < 0) {
        av_frame_free(&out);
        return err;
    }
    return ff_filter_frame(ctx->outputs[0], out);
}

/* Output s->prev followed by the frames between it and cur. */
static int process_pair(AVFilterContext *ctx, AVFrame *cur)
{
    DLSSGVulkanContext *s = ctx->priv;
    AVFrame *prev = s->prev;
    const int n = s->count + 1;
    /* The output time base is the input one divided by n: all exact. */
    const int64_t start = prev->pts * n;
    const int64_t step  = cur->pts - prev->pts;
    AVFrame *gen[MAX_FACTOR - 1] = { 0 };
    int scene_change = 0;
    int err;

    if (!s->history_valid) {
        err = seed_history(s, prev);
        if (err < 0)
            return err;
    }

    err = compute_flow(s, prev, cur, &scene_change);
    if (err < 0)
        return err;
    err = build_vectors(s, scene_change);
    if (err < 0)
        return err;

    for (int i = 0; i < s->count; i++) {
        gen[i] = new_output(ctx, prev, start + (i + 1) * step, step);
        if (!gen[i]) {
            err = AVERROR(ENOMEM);
            goto fail;
        }
        RET(generate(s, gen[i], cur, i + 1, scene_change));
        /* Nothing to interpolate across a cut: hold the previous frame. */
        if (scene_change)
            RET(copy_frame(s, gen[i], prev));
    }
    s->color_idx ^= 1;

    RET(send_copy(ctx, prev, start, step));
    for (int i = 0; i < s->count; i++) {
        AVFrame *out = gen[i];
        gen[i] = NULL;
        RET(ff_filter_frame(ctx->outputs[0], out));
    }
    return 0;
fail:
    for (int i = 0; i < MAX_FACTOR - 1; i++)
        av_frame_free(&gen[i]);
    return err;
}

static int activate(AVFilterContext *ctx)
{
    AVFilterLink *inlink = ctx->inputs[0];
    AVFilterLink *outlink = ctx->outputs[0];
    DLSSGVulkanContext *s = ctx->priv;
    AVFrame *in;
    int64_t pts;
    int err, status;

    FF_FILTER_FORWARD_STATUS_BACK(outlink, inlink);

    err = ff_inlink_consume_frame(inlink, &in);
    if (err < 0)
        return err;
    if (err > 0) {
        if (in->pts == AV_NOPTS_VALUE || (s->prev && in->pts == s->prev->pts)) {
            av_log(ctx, AV_LOG_WARNING, "Dropping frame without a usable timestamp.\n");
            av_frame_free(&in);
            ff_filter_set_ready(ctx, 100);
            return 0;
        }
        if (!s->prev) {
            s->prev = in;
            ff_inlink_request_frame(inlink);
            return 0;
        }
        if (in->pts < s->prev->pts) {
            /* timestamp discontinuity: start over */
            err = send_copy(ctx, s->prev, s->prev->pts * (s->count + 1), 0);
            s->history_valid = 0;
        } else {
            err = process_pair(ctx, in);
        }
        av_frame_free(&s->prev);
        s->prev = in;
        return err;
    }

    if (ff_inlink_acknowledge_status(inlink, &status, &pts)) {
        if (s->prev) {
            err = send_copy(ctx, s->prev, s->prev->pts * (s->count + 1), 0);
            av_frame_free(&s->prev);
            if (err < 0)
                return err;
        }
        ff_outlink_set_status(outlink, status,
                              pts == AV_NOPTS_VALUE ? pts : pts * (s->count + 1));
        return 0;
    }

    FF_FILTER_FORWARD_WANTED(outlink, inlink);

    return FFERROR_NOT_READY;
}

/* ---- setup ---- */

static int init_shaders(AVFilterContext *ctx)
{
    DLSSGVulkanContext *s = ctx->priv;
    FFVulkanContext *vkctx = &s->vkctx;
    int err;

#define SHADER(shd, name, push_type, nb_desc, ...)                                          \
    do {                                                                                    \
        /* desc[] has to live until the shader is linked: it holds the samplers */          \
        const FFVulkanDescriptorSetBinding desc[] = { __VA_ARGS__ };                        \
        ff_vk_shader_load(&s->shd, VK_SHADER_STAGE_COMPUTE_BIT, NULL,                       \
                          (uint32_t []) { 8, 8, 1 }, 0);                                    \
        ff_vk_shader_add_push_const(&s->shd, 0, sizeof(push_type),                          \
                                    VK_SHADER_STAGE_COMPUTE_BIT);                           \
        ff_vk_shader_add_descriptor_set(vkctx, &s->shd, desc, nb_desc, 0);                  \
        RET(ff_vk_shader_link(vkctx, &s->shd, ff_dlssg_ ## name ## _comp_spv_data,          \
                              ff_dlssg_ ## name ## _comp_spv_len, "main"));                 \
        RET(ff_vk_shader_register_exec(vkctx, &s->e, &s->shd));                             \
    } while (0)

/* the sampler array is always handed to Vulkan as immutable samplers */
#define SAMPLED { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .dimensions = 2, \
                  .stages = VK_SHADER_STAGE_COMPUTE_BIT, .samplers = DUP_SAMPLER(s->sampler) }
#define STORAGE(n) { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .dimensions = 2, .elems = n, \
                     .stages = VK_SHADER_STAGE_COMPUTE_BIT }
#define BUFFER { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .stages = VK_SHADER_STAGE_COMPUTE_BIT }

    SHADER(gray, flowgray, GrayPush, 4, SAMPLED, SAMPLED, STORAGE(2), BUFFER);
    SHADER(to_rgb, to_rgb, ColorPush, 3, SAMPLED, SAMPLED, STORAGE(0));
    SHADER(from_rgb, from_rgb, ColorPush, 3, SAMPLED, STORAGE(0), STORAGE(0));
    SHADER(vectors, vectors, VectorPush, 5, SAMPLED, SAMPLED, STORAGE(MAX_LEVELS),
           STORAGE(0), STORAGE(0));

    return 0;
fail:
    return err;
}

static int init_images(AVFilterContext *ctx)
{
    DLSSGVulkanContext *s = ctx->priv;
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkFormat color_fmt = s->depth_bits > 8 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                                                 : VK_FORMAT_R8G8B8A8_UNORM;
    const int fw = s->flow_width, fh = s->flow_height;
    const VkClearColorValue depth_value = { .float32 = { 0.5f } };
    const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    FFVkExecContext *exec;
    int err, w, h;

    for (int i = 0; i < 2; i++) {
        RET(create_image(s, &s->gray_img[i], VK_FORMAT_R8_UNORM, fw, fh,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV));
        RET(create_image(s, &s->flow_img[i], VK_FORMAT_R16G16_S10_5_NV, fw, fh,
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV));
        RET(create_image(s, &s->color[i], color_fmt, s->width, s->height, usage, 0));
    }
    RET(create_image(s, &s->out, color_fmt, s->width, s->height, usage, 0));
    RET(create_image(s, &s->mvec, VK_FORMAT_R16G16_SFLOAT, s->width, s->height, usage, 0));
    RET(create_image(s, &s->depth, VK_FORMAT_R32_SFLOAT, s->width, s->height, usage, 0));
    RET(create_image(s, &s->smoothed, VK_FORMAT_R16G16_SFLOAT, fw, fh, usage, 0));

    w = fw;
    h = fh;
    for (s->nb_levels = 0; s->nb_levels < MAX_LEVELS;) {
        RET(create_image(s, &s->pyr[s->nb_levels++], VK_FORMAT_R16G16B16A16_SFLOAT,
                         w, h, usage, 0));
        if (w == 1 && h == 1)
            break;
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;
    for (int i = 0; i < 2; i++) {
        transition(s, exec, &s->gray_img[i], VK_IMAGE_LAYOUT_GENERAL);
        transition(s, exec, &s->flow_img[i], VK_IMAGE_LAYOUT_GENERAL);
        transition(s, exec, &s->color[i], VK_IMAGE_LAYOUT_GENERAL);
    }
    for (int i = 0; i < s->nb_levels; i++)
        transition(s, exec, &s->pyr[i], VK_IMAGE_LAYOUT_GENERAL);
    transition(s, exec, &s->out, VK_IMAGE_LAYOUT_GENERAL);
    transition(s, exec, &s->mvec, VK_IMAGE_LAYOUT_GENERAL);
    transition(s, exec, &s->smoothed, VK_IMAGE_LAYOUT_GENERAL);
    transition(s, exec, &s->depth, VK_IMAGE_LAYOUT_GENERAL);
    vk->CmdClearColorImage(exec->buf, s->depth.img, VK_IMAGE_LAYOUT_GENERAL,
                           &depth_value, 1, &range);
    full_barrier(s, exec);
    RET(ff_vk_exec_submit(vkctx, exec));

    return 0;
fail:
    return err;
}

static int init_flow_session(AVFilterContext *ctx)
{
    DLSSGVulkanContext *s = ctx->priv;
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    AVVulkanDeviceContext *hwctx = vkctx->hwctx;
    const struct {
        VkOpticalFlowSessionBindingPointNV point;
        VkImageView view;
    } bind[] = {
        { VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV,                s->gray_img[0].view },
        { VK_OPTICAL_FLOW_SESSION_BINDING_POINT_REFERENCE_NV,            s->gray_img[1].view },
        { VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV,          s->flow_img[0].view },
        { VK_OPTICAL_FLOW_SESSION_BINDING_POINT_BACKWARD_FLOW_VECTOR_NV, s->flow_img[1].view },
    };
    VkResult ret;

    if (!(vkctx->optical_flow_props.supportedOutputGridSizes & VK_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_NV)) {
        av_log(ctx, AV_LOG_ERROR, "Optical flow at full output resolution is not supported\n");
        return AVERROR(ENOTSUP);
    }

    ret = vk->CreateOpticalFlowSessionNV(hwctx->act_dev, &(VkOpticalFlowSessionCreateInfoNV) {
        .sType            = VK_STRUCTURE_TYPE_OPTICAL_FLOW_SESSION_CREATE_INFO_NV,
        .width            = s->flow_width,
        .height           = s->flow_height,
        .imageFormat      = VK_FORMAT_R8_UNORM,
        .flowVectorFormat = VK_FORMAT_R16G16_S10_5_NV,
        .outputGridSize   = VK_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_NV,
        .performanceLevel = VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_SLOW_NV,
        .flags            = VK_OPTICAL_FLOW_SESSION_CREATE_BOTH_DIRECTIONS_BIT_NV,
    }, hwctx->alloc, &s->session);
    if (ret != VK_SUCCESS) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create optical flow session: %s\n",
               ff_vk_ret2str(ret));
        return AVERROR_EXTERNAL;
    }

    for (int i = 0; i < FF_ARRAY_ELEMS(bind); i++) {
        ret = vk->BindOpticalFlowSessionImageNV(hwctx->act_dev, s->session, bind[i].point,
                                                bind[i].view, VK_IMAGE_LAYOUT_GENERAL);
        if (ret != VK_SUCCESS) {
            av_log(ctx, AV_LOG_ERROR, "Failed to bind optical flow image: %s\n",
                   ff_vk_ret2str(ret));
            return AVERROR_EXTERNAL;
        }
    }
    return 0;
}

static int has_extension(const AVVulkanDeviceContext *hwctx, const char *name)
{
    for (int i = 0; i < hwctx->nb_enabled_dev_extensions; i++)
        if (!strcmp(hwctx->enabled_dev_extensions[i], name))
            return 1;
    return 0;
}

/* ---- locating the DLSS-G library ---- */

static int has_dlssg_library(const char *dir)
{
#ifdef _WIN32
    char path[4096];
    struct stat st;
    snprintf(path, sizeof(path), "%s\\nvngx_dlssg.dll", dir);
    return !stat(path, &st);
#else
    DIR *d = opendir(dir);
    struct dirent *e;
    int found = 0;

    if (!d)
        return 0;
    while (!found && (e = readdir(d)))
        found = av_strstart(e->d_name, "libnvidia-ngx-dlssg.so", NULL);
    closedir(d);
    return found;
#endif
}

/* The directory of the running program, or a directory relative to it that
 * holds the library. NGX needs an absolute path. */
static int find_dlssg_library(char *dir, size_t size)
{
    char exe[2048];
    char *slash;
#ifdef _WIN32
    static const char *const relative[] = { "", "\\ngx" };
    DWORD len = GetModuleFileNameA(NULL, exe, sizeof(exe));

    if (!len || len >= sizeof(exe))
        return 0;
    slash = strrchr(exe, '\\');
#else
    static const char *const relative[] = { "", "/ngx", "/../lib/ngx" };
    ssize_t len = readlink("/proc/self/exe", exe, sizeof(exe) - 1);

    if (len <= 0)
        return 0;
    exe[len] = 0;
    slash = strrchr(exe, '/');
#endif
    if (!slash)
        return 0;
    *slash = 0;

    for (int i = 0; i < FF_ARRAY_ELEMS(relative); i++) {
        snprintf(dir, size, "%s%s", exe, relative[i]);
        if (has_dlssg_library(dir))
            return 1;
    }
    return 0;
}

static void make_directory(const char *path)
{
#ifdef _WIN32
    _mkdir(path);
#else
    mkdir(path, 0700);
#endif
}

static int init_ngx(AVFilterContext *ctx)
{
    DLSSGVulkanContext *s = ctx->priv;
    FFVulkanContext *vkctx = &s->vkctx;
    AVVulkanDeviceContext *hwctx = vkctx->hwctx;
    static const char *const needed[] = { "VK_NVX_binary_import", "VK_NVX_image_view_handle" };
    const char *lib = s->libpath ? s->libpath : getenv("DLSSG_LIB_PATH");
    const char *cache = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    wchar_t wlib[1024], wdata[1024];
    char data[1024];
    char found[2048];
    FFNGXDevice dev = {
        .instance               = hwctx->inst,
        .phys_dev               = hwctx->phys_dev,
        .device                 = hwctx->act_dev,
        .get_instance_proc_addr = hwctx->get_proc_addr,
    };
    unsigned ret, max_generated = 0;
    FFVkExecContext *exec;
    int err;

    for (int i = 0; i < FF_ARRAY_ELEMS(needed); i++) {
        if (!has_extension(hwctx, needed[i])) {
            av_log(ctx, AV_LOG_ERROR, "The Vulkan device was created without %s\n", needed[i]);
            return AVERROR(ENOTSUP);
        }
    }
    if (!lib || !*lib) {
        if (!find_dlssg_library(found, sizeof(found))) {
            av_log(ctx, AV_LOG_ERROR, "DLSS-G library not found next to the program: set the "
                   "libpath option or DLSSG_LIB_PATH to the directory holding it\n");
            return AVERROR(ENOENT);
        }
        lib = found;
    }
#ifdef _WIN32
    if (!cache || !*cache)
        cache = getenv("LOCALAPPDATA");
#endif

    /* NGX wants a writable directory for logs */
    if (cache && *cache) {
        snprintf(data, sizeof(data), "%s/ffmpeg-dlssg", cache);
    } else if (home && *home) {
        snprintf(data, sizeof(data), "%s/.cache", home);
        make_directory(data);
        av_strlcat(data, "/ffmpeg-dlssg", sizeof(data));
    } else {
        av_strlcpy(data, "/tmp", sizeof(data));
    }
    make_directory(data);

    if (mbstowcs(wlib, lib, FF_ARRAY_ELEMS(wlib)) >= FF_ARRAY_ELEMS(wlib) ||
        mbstowcs(wdata, data, FF_ARRAY_ELEMS(wdata)) >= FF_ARRAY_ELEMS(wdata)) {
        av_log(ctx, AV_LOG_ERROR, "Invalid path for NGX\n");
        return AVERROR(EINVAL);
    }

    dev.get_device_proc_addr = (PFN_vkGetDeviceProcAddr)
        hwctx->get_proc_addr(hwctx->inst, "vkGetDeviceProcAddr");

    ret = ff_ngx_dlssg_open(&s->ngx, &dev, wlib, wdata, &max_generated);
    if (ret) {
        av_log(ctx, AV_LOG_ERROR, "DLSS Frame Generation is not available (NGX 0x%08x). "
               "It needs a GeForce RTX 40 series or newer and the DLSS-G library in %s\n",
               ret, lib);
        return AVERROR_EXTERNAL;
    }

    s->count = s->factor - 1;
    if (s->count > max_generated) {
        av_log(ctx, AV_LOG_WARNING, "This GPU generates at most %ux, using that\n",
               max_generated + 1);
        s->count = max_generated;
    }

    err = begin_exec(s, &exec);
    if (err < 0)
        return err;
    ret = ff_ngx_dlssg_create(s->ngx, exec->buf, s->width, s->height, s->color[0].format);
    if (ret) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create the DLSS-G feature: 0x%08x\n", ret);
        ff_vk_exec_discard(vkctx, exec);
        return AVERROR_EXTERNAL;
    }
    err = ff_vk_exec_submit(vkctx, exec);
    if (err < 0)
        return err;
    ff_vk_exec_wait(vkctx, exec);

    av_log(ctx, AV_LOG_INFO, "DLSS-G %ix%i %ix (GPU maximum %ux), optical flow at %ix%i\n",
           s->width, s->height, s->count + 1, max_generated + 1,
           s->flow_width, s->flow_height);
    return 0;
}

static int init_filter(AVFilterContext *ctx)
{
    DLSSGVulkanContext *s = ctx->priv;
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(vkctx->output_format);
    AVVulkanDeviceQueueFamily *qf;
    uint8_t *map;
    int err;

    if (desc->nb_components != 3 || av_pix_fmt_count_planes(vkctx->output_format) != 2 ||
        (desc->flags & AV_PIX_FMT_FLAG_RGB) ||
        (desc->comp[0].depth > 8 && desc->comp[0].depth + desc->comp[0].shift != 16)) {
        av_log(ctx, AV_LOG_ERROR, "Unsupported software format %s: semi-planar YUV "
               "(nv12, p010, ...) is required\n", desc->name);
        return AVERROR(ENOSYS);
    }
    s->depth_bits = desc->comp[0].depth;
    s->width      = vkctx->output_width;
    s->height     = vkctx->output_height;

    if (!(vkctx->extensions & FF_VK_EXT_OPTICAL_FLOW)) {
        av_log(ctx, AV_LOG_ERROR, "The Vulkan device does not support VK_NV_optical_flow\n");
        return AVERROR(ENOTSUP);
    }
    if (!(vkctx->extensions & FF_VK_EXT_PUSH_DESCRIPTOR)) {
        av_log(ctx, AV_LOG_ERROR, "The Vulkan device does not support push descriptors\n");
        return AVERROR(ENOTSUP);
    }

    qf = ff_vk_qf_find(vkctx, VK_QUEUE_COMPUTE_BIT, 0);
    s->qf_of = ff_vk_qf_find(vkctx, VK_QUEUE_OPTICAL_FLOW_BIT_NV, 0);
    if (!qf || !s->qf_of) {
        av_log(ctx, AV_LOG_ERROR, "Missing compute or optical flow queue\n");
        return AVERROR(ENOTSUP);
    }
    s->qf = *qf;
    s->qf.num = 1;

    /* Flow of a downscaled frame is both cheaper and less noisy. */
    if (!s->flow_div)
        s->flow_div = av_clip((s->width + 480) / 960, 1, 4);
    s->flow_width  = FFMAX(s->width  / s->flow_div, 32);
    s->flow_height = FFMAX(s->height / s->flow_div, 32);

    RET(ff_vk_exec_pool_init(vkctx, &s->qf, &s->e, NB_CONTEXTS, 0, 0, 0, NULL));
    RET(ff_vk_exec_pool_init(vkctx, s->qf_of, &s->e_of, 2, 0, 0, 0, NULL));
    RET(ff_vk_init_sampler(vkctx, &s->sampler, 0, VK_FILTER_NEAREST));

    {
        VkSemaphoreTypeCreateInfo type = {
            .sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        };
        VkSemaphoreCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &type,
        };
        if (vk->CreateSemaphore(vkctx->hwctx->act_dev, &info, vkctx->hwctx->alloc,
                                &s->sem_gray) != VK_SUCCESS ||
            vk->CreateSemaphore(vkctx->hwctx->act_dev, &info, vkctx->hwctx->alloc,
                                &s->sem_flow) != VK_SUCCESS) {
            av_log(ctx, AV_LOG_ERROR, "Failed to create semaphores\n");
            return AVERROR_EXTERNAL;
        }
    }

    RET(ff_vk_create_buf(vkctx, &s->stats, sizeof(uint32_t), NULL, NULL,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    RET(ff_vk_map_buffer(vkctx, &s->stats, &map, 0));
    s->stats_map = (uint32_t *)map;

    RET(init_images(ctx));
    RET(init_flow_session(ctx));
    RET(init_shaders(ctx));
    RET(init_ngx(ctx));

    return 0;
fail:
    return err;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *il = ff_filter_link(inlink);
    FilterLink *ol = ff_filter_link(outlink);
    DLSSGVulkanContext *s = ctx->priv;
    int err, n;

    err = ff_vk_filter_config_output(outlink);
    if (err < 0)
        return err;
    err = init_filter(ctx);
    if (err < 0)
        return err;

    n = s->count + 1;
    outlink->time_base = av_mul_q(inlink->time_base, (AVRational) { 1, n });
    ol->frame_rate = av_mul_q(il->frame_rate, (AVRational) { n, 1 });
    return 0;
}

static av_cold int init(AVFilterContext *ctx)
{
    return ff_vk_filter_init(ctx);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    DLSSGVulkanContext *s = ctx->priv;
    FFVulkanContext *vkctx = &s->vkctx;
    FFVulkanFunctions *vk = &vkctx->vkfn;

    av_frame_free(&s->prev);

    /* Waits for every submission, so everything below is idle afterwards. */
    ff_vk_exec_pool_free(vkctx, &s->e);
    ff_vk_exec_pool_free(vkctx, &s->e_of);

    ff_ngx_dlssg_close(&s->ngx);

    if (s->session)
        vk->DestroyOpticalFlowSessionNV(vkctx->hwctx->act_dev, s->session, vkctx->hwctx->alloc);
    if (s->sem_gray)
        vk->DestroySemaphore(vkctx->hwctx->act_dev, s->sem_gray, vkctx->hwctx->alloc);
    if (s->sem_flow)
        vk->DestroySemaphore(vkctx->hwctx->act_dev, s->sem_flow, vkctx->hwctx->alloc);

    if (vkctx->hwctx) {
        for (int i = 0; i < 2; i++) {
            free_image(s, &s->gray_img[i]);
            free_image(s, &s->flow_img[i]);
            free_image(s, &s->color[i]);
        }
        for (int i = 0; i < MAX_LEVELS; i++)
            free_image(s, &s->pyr[i]);
        free_image(s, &s->smoothed);
        free_image(s, &s->mvec);
        free_image(s, &s->depth);
        free_image(s, &s->out);
    }
    if (s->stats_map)
        ff_vk_unmap_buffer(vkctx, &s->stats, 0);
    ff_vk_free_buf(vkctx, &s->stats);

    ff_vk_shader_free(vkctx, &s->gray);
    ff_vk_shader_free(vkctx, &s->to_rgb);
    ff_vk_shader_free(vkctx, &s->from_rgb);
    ff_vk_shader_free(vkctx, &s->vectors);
    if (s->sampler)
        vk->DestroySampler(vkctx->hwctx->act_dev, s->sampler, vkctx->hwctx->alloc);

    ff_vk_uninit(vkctx);
}

static const AVFilterPad dlssg_vulkan_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = ff_vk_filter_config_input,
    },
};

static const AVFilterPad dlssg_vulkan_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_output,
    },
};

const FFFilter ff_vf_dlssg_vulkan = {
    .p.name         = "dlssg_vulkan",
    .p.description  = NULL_IF_CONFIG_SMALL("Frame rate multiplication with NVIDIA DLSS Frame Generation"),
    .p.priv_class   = &dlssg_vulkan_class,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
    .priv_size      = sizeof(DLSSGVulkanContext),
    .init           = init,
    .uninit         = uninit,
    .activate       = activate,
    FILTER_INPUTS(dlssg_vulkan_inputs),
    FILTER_OUTPUTS(dlssg_vulkan_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VULKAN),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
