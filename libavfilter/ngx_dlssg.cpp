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

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <mutex>
#include <new>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssg_vk.h>

#include "ngx_dlssg.h"

struct FFNGXDlssg {
    VkDevice device;
    NVSDK_NGX_Parameter *params;
    NVSDK_NGX_Handle *handle;
};

/* NGX keeps per-device global state: initialise it once however many filter
 * instances there are, and shut it down with the last one. */
static std::mutex ngx_lock;
static VkDevice ngx_device;
static int ngx_users;

/* Identifies this integration to NGX; any fixed UUID will do. */
static const char project_id[] = "7c1f4a52-93d8-4f0e-9d6b-2a85c3e71b94";

static void release_ngx(VkDevice device)
{
    if (--ngx_users == 0) {
        NVSDK_NGX_VULKAN_Shutdown1(device);
        ngx_device = VK_NULL_HANDLE;
    }
}

unsigned ff_ngx_dlssg_open(FFNGXDlssg **out, const FFNGXDevice *dev,
                           const wchar_t *lib_dir, const wchar_t *data_dir,
                           unsigned *max_generated)
{
    std::lock_guard<std::mutex> guard(ngx_lock);
    NVSDK_NGX_Result ret;

    *out = nullptr;
    if (ngx_users && ngx_device != dev->device)
        return (unsigned)NVSDK_NGX_Result_FAIL_PlatformError;

    FFNGXDlssg *ctx = new (std::nothrow) FFNGXDlssg();
    if (!ctx)
        return (unsigned)NVSDK_NGX_Result_FAIL_PlatformError;
    ctx->device = dev->device;

    if (!ngx_users) {
        const wchar_t *paths[] = { lib_dir };
        NVSDK_NGX_FeatureCommonInfo common = {};
        common.PathListInfo.Path = paths;
        common.PathListInfo.Length = 1;

        ret = NVSDK_NGX_VULKAN_Init_with_ProjectID(project_id, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0",
                                                   data_dir, dev->instance, dev->phys_dev, dev->device,
                                                   dev->get_instance_proc_addr, dev->get_device_proc_addr,
                                                   &common, NVSDK_NGX_Version_API);
        if (NVSDK_NGX_FAILED(ret)) {
            delete ctx;
            return (unsigned)ret;
        }
        ngx_device = dev->device;
    }
    ngx_users++;

    ret = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ctx->params);
    if (NVSDK_NGX_SUCCEED(ret)) {
        int available = 0, init_result = 0;
        unsigned int max_multi = 1;
        ctx->params->Get(NVSDK_NGX_Parameter_FrameGeneration_Available, &available);
        ctx->params->Get(NVSDK_NGX_Parameter_FrameGeneration_FeatureInitResult, &init_result);
        ctx->params->Get(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, &max_multi);
        if (!available)
            ret = init_result && NVSDK_NGX_FAILED((NVSDK_NGX_Result)init_result)
                      ? (NVSDK_NGX_Result)init_result
                      : NVSDK_NGX_Result_FAIL_FeatureNotSupported;
        else
            *max_generated = max_multi > 1 ? max_multi : 1;
    }
    if (NVSDK_NGX_FAILED(ret)) {
        if (ctx->params)
            NVSDK_NGX_VULKAN_DestroyParameters(ctx->params);
        release_ngx(ctx->device);
        delete ctx;
        return (unsigned)ret;
    }

    *out = ctx;
    return 0;
}

unsigned ff_ngx_dlssg_create(FFNGXDlssg *ctx, VkCommandBuffer cmd,
                             unsigned width, unsigned height, VkFormat format)
{
    NVSDK_NGX_DLSSG_Create_Params create = {};
    create.Width = width;
    create.Height = height;
    create.NativeBackbufferFormat = format;
    create.RenderWidth = width;
    create.RenderHeight = height;

    NVSDK_NGX_Result ret = NGX_VK_CREATE_DLSSG(cmd, 1, 1, &ctx->handle, ctx->params, &create);
    return NVSDK_NGX_FAILED(ret) ? (unsigned)ret : 0;
}

static NVSDK_NGX_Resource_VK resource(const FFNGXImage *img, bool write)
{
    const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    return NVSDK_NGX_Create_ImageView_Resource_VK(img->view, img->image, range, img->format,
                                                  img->width, img->height, write);
}

unsigned ff_ngx_dlssg_evaluate(FFNGXDlssg *ctx, VkCommandBuffer cmd,
                               const FFNGXImage *color, const FFNGXImage *depth,
                               const FFNGXImage *mvec, const FFNGXImage *out,
                               unsigned index, unsigned count, int reset)
{
    NVSDK_NGX_Resource_VK r_color = resource(color, false), r_depth = resource(depth, false),
                          r_mvec = resource(mvec, false), r_out = resource(out, true);

    NVSDK_NGX_VK_DLSSG_Eval_Params eval = {};
    eval.pBackbuffer = &r_color;
    eval.pDepth = &r_depth;
    eval.pMVecs = &r_mvec;
    eval.pOutputInterpFrame = &r_out;

    /* Video carries no camera: identity matrices and a fixed view. */
    NVSDK_NGX_DLSSG_Opt_Eval_Params opt = {};
    opt.multiFrameCount = count;
    opt.multiFrameIndex = index;
    for (int i = 0; i < 4; i++)
        opt.cameraViewToClip[i][i] = opt.clipToCameraView[i][i] = opt.clipToLensClip[i][i] =
            opt.clipToPrevClip[i][i] = opt.prevClipToClip[i][i] = 1.0f;
    opt.mvecScale[0] = 1.0f;
    opt.mvecScale[1] = 1.0f;
    opt.cameraUp[1] = 1.0f;
    opt.cameraRight[0] = 1.0f;
    opt.cameraFwd[2] = 1.0f;
    opt.cameraNear = 0.1f;
    opt.cameraFar = 1000.0f;
    opt.cameraFOV = 1.047f;
    opt.cameraAspectRatio = (float)color->width / color->height;
    opt.cameraMotionIncluded = true;
    opt.orthoProjection = true;
    opt.reset = reset != 0;
    opt.motionVectorsInvalidValue = -65500.0f;
    /* Newer snippets read a zero extent as the whole resource, 310.2 does not. */
    opt.backbufferSubrectSize = opt.outputInterpSubrectSize = { color->width, color->height };
    opt.depthSubrectSize = { depth->width, depth->height };
    opt.mvecsSubrectSize = { mvec->width, mvec->height };

    NVSDK_NGX_Result ret = NGX_VK_EVALUATE_DLSSG(cmd, ctx->handle, ctx->params, &eval, &opt);
    return NVSDK_NGX_FAILED(ret) ? (unsigned)ret : 0;
}

void ff_ngx_dlssg_close(FFNGXDlssg **pctx)
{
    FFNGXDlssg *ctx = *pctx;
    if (!ctx)
        return;

    std::lock_guard<std::mutex> guard(ngx_lock);
    if (ctx->handle)
        NVSDK_NGX_VULKAN_ReleaseFeature(ctx->handle);
    if (ctx->params)
        NVSDK_NGX_VULKAN_DestroyParameters(ctx->params);
    release_ngx(ctx->device);
    delete ctx;
    *pctx = nullptr;
}
