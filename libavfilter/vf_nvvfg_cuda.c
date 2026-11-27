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

/**
 * @file
 * Frame rate multiplication with NVIDIA Video Frame Generation (VFX SDK).
 *
 * The SDK libraries are proprietary: they are loaded at run time and nothing is
 * linked, see the libpath option.
 *
 * The declarations of the VFX SDK C API below come from nvCVImage.h and
 * nvVideoEffects.h, Copyright (c) 2020 NVIDIA Corporation, MIT license.
 */

#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

#include "libavutil/avstring.h"
#include "libavutil/common.h"
#include "libavutil/cuda_check.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "video.h"

#include "cuda/load_helper.h"

#define MAX_FACTOR 6
#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

/* ---- VFX SDK C API (see the file comment) ---- */
typedef struct NvCVImage {
    unsigned int  width, height;
    signed int    pitch;
    int           pixelFormat;
    int           componentType;
    unsigned char pixelBytes, componentBytes, numComponents, planar;
    unsigned char gpuMem, colorspace, reserved[2];
    void         *pixels, *deletePtr;
    void        (*deleteProc)(void *p);
    unsigned long long bufferBytes;
} NvCVImage;

#define NVCV_RGBA   6
#define NVCV_U8     1
#define NVCV_CHUNKY 0
#define NVCV_GPU    1
/* packed R10G10B10A2, not in the published headers: what the SDK's own binding
 * allocates for 10 bit input */
#define NVCV_FORMAT_RGB10A2 13
#define NVCV_TYPE_RGB10A2   11

typedef struct NvVFX_Object *NvVFX_Handle;

typedef struct VFXApi {
    int (*ImageInit)(NvCVImage *im, unsigned width, unsigned height, int pitch,
                     void *pixels, int format, int type, unsigned layout,
                     unsigned mem);
    int (*ImageAlloc)(NvCVImage *im, unsigned width, unsigned height,
                      int format, int type, unsigned layout, unsigned mem,
                      unsigned alignment);
    int (*ImageDealloc)(NvCVImage *im);
    int (*CreateEffect)(const char *selector, NvVFX_Handle *effect);
    int (*DestroyEffect)(NvVFX_Handle effect);
    int (*SetImage)(NvVFX_Handle effect, const char *name, NvCVImage *im);
    int (*SetU32)(NvVFX_Handle effect, const char *name, unsigned val);
    int (*SetCudaStream)(NvVFX_Handle effect, const char *name, CUstream stream);
    int (*Load)(NvVFX_Handle effect);
    int (*Run)(NvVFX_Handle effect, int async);
} VFXApi;

typedef struct Surface {
    CUdeviceptr ptr;
    size_t      pitch;
    NvCVImage   image;
} Surface;

typedef struct NVVFGContext {
    const AVClass *class;

    int   factor;
    int   mode;
    char *libpath;

    AVCUDADeviceContext *hwctx;
    AVBufferRef *frames_ref;
    CUmodule     module;
    CUfunction   to_rgba, from_rgba;

    VFXApi       api;
    NvVFX_Handle effect;
    /* [0] and [1] hold the two frames of a pair and take turns, [2] is the output */
    Surface      surf[3];
    int          cur;       /* surface the newest frame is in */

    int          width, height;
    int          deep;      /* 10 bit (P010) video */
    AVFrame     *prev;
} NVVFGContext;

/* ---- loading the SDK ---- */

/* The libraries are loaded for the life of the process, as their own
 * dependencies are, and shared by all filter instances. */
#ifdef _WIN32
static int load_library(AVFilterContext *ctx, const char *dir, const char *name,
                        void **handle)
{
    wchar_t wpath[1024];
    char path[2048];
    HMODULE lib;

    snprintf(path, sizeof(path), "%s\\%s", dir, name);
    if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, FF_ARRAY_ELEMS(wpath)))
        return AVERROR(EINVAL);
    /* its dependencies are searched in its own directory */
    lib = LoadLibraryExW(wpath, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!lib) {
        av_log(ctx, AV_LOG_ERROR, "Cannot load %s (error %lu)\n", path, GetLastError());
        return AVERROR_EXTERNAL;
    }
    *handle = lib;
    return 0;
}

#define LIB_SYMBOL(lib, name) (void *)GetProcAddress((HMODULE)(lib), name)

static int load_sdk(AVFilterContext *ctx, const char *dir, void **cvimage, void **vfx)
{
    void *unused;
    int err = load_library(ctx, dir, "NVCVImage.dll", cvimage);
    if (err >= 0)
        err = load_library(ctx, dir, "NVVideoEffects.dll", vfx);
    /* the SDK only finds the effect if it is loaded already */
    if (err >= 0)
        err = load_library(ctx, dir, "nvVFXVideoFrameGeneration.dll", &unused);
    return err;
}

#define PROBE_LIBRARY "NVVideoEffects.dll"
#else
#define LIB_SYMBOL(lib, name) dlsym(lib, name)

static int load_library(AVFilterContext *ctx, const char *dir, const char *name,
                        void **handle)
{
    char path[2048];

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    *handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!*handle) {
        av_log(ctx, AV_LOG_ERROR, "Cannot load %s: %s\n", path, dlerror());
        return AVERROR_EXTERNAL;
    }
    return 0;
}

static int load_sdk(AVFilterContext *ctx, const char *dir, void **cvimage, void **vfx)
{
    /* dependencies first */
    static const char *const deps[] = {
        "libnppc.so.12", "libnppial.so.12", "libnppicc.so.12",
        "libnppidei.so.12", "libnppig.so.12", "libcudnn.so.9",
    };
    void *unused;
    DIR *d = opendir(dir);
    struct dirent *e;
    int err = 0;

    if (!d)
        return AVERROR(errno);
    /* the CUDA runtime shipped with the SDK has a hash in its name */
    while ((e = readdir(d)))
        if (av_strstart(e->d_name, "libcudart", NULL)) {
            err = load_library(ctx, dir, e->d_name, &unused);
            break;
        }
    closedir(d);
    for (int i = 0; i < FF_ARRAY_ELEMS(deps) && err >= 0; i++)
        err = load_library(ctx, dir, deps[i], &unused);
    if (err >= 0)
        err = load_library(ctx, dir, "libNVCVImage.so", cvimage);
    if (err >= 0)
        err = load_library(ctx, dir, "libVideoFXLocal.so", &unused);
    if (err >= 0)
        err = load_library(ctx, dir, "libVideoFX.so", vfx);
    /* the SDK only finds the effect if it is loaded already */
    if (err >= 0)
        err = load_library(ctx, dir, "libnvVFXVideoFrameGeneration.so", &unused);
    return err;
}

#define PROBE_LIBRARY "libVideoFX.so"
#endif

static int has_sdk(const char *dir)
{
    char path[2048];
    FILE *f;

    snprintf(path, sizeof(path), "%s/%s", dir, PROBE_LIBRARY);
    f = fopen(path, "rb");
    if (f)
        fclose(f);
    return !!f;
}

/* libpath option, else NVVFX_LIB_PATH, else next to the program */
static int find_sdk(AVFilterContext *ctx, char *dir, size_t size)
{
    NVVFGContext *s = ctx->priv;
    const char *given = s->libpath ? s->libpath : getenv("NVVFX_LIB_PATH");
    static const char *const relative[] = { "", "/nvvfx", "/../lib/nvvfx" };
    char exe[1024] = { 0 };
    char *slash;

    if (given) {
        av_strlcpy(dir, given, size);
        if (has_sdk(dir))
            return 0;
        goto missing;
    }

#ifdef _WIN32
    {
        wchar_t wexe[1024];
        DWORD n = GetModuleFileNameW(NULL, wexe, FF_ARRAY_ELEMS(wexe));
        if (!n || n >= FF_ARRAY_ELEMS(wexe) ||
            !WideCharToMultiByte(CP_UTF8, 0, wexe, -1, exe, sizeof(exe), NULL, NULL))
            goto missing;
        slash = strrchr(exe, '\\');
    }
#else
    if (readlink("/proc/self/exe", exe, sizeof(exe) - 1) <= 0)
        goto missing;
    slash = strrchr(exe, '/');
#endif
    if (!slash)
        goto missing;
    *slash = 0;
    for (int i = 0; i < FF_ARRAY_ELEMS(relative); i++) {
        snprintf(dir, size, "%s%s", exe, relative[i]);
        if (has_sdk(dir))
            return 0;
    }
missing:
    av_log(ctx, AV_LOG_ERROR, "NVIDIA VFX SDK libraries not found: set the libpath "
                              "option or NVVFX_LIB_PATH to the directory holding "
                              "%s\n", PROBE_LIBRARY);
    return AVERROR(ENOENT);
}

static int load_api(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;
    void *cvimage = NULL, *vfx = NULL;
    char dir[1024];
    int err = find_sdk(ctx, dir, sizeof(dir));

    if (err < 0)
        return err;
    err = load_sdk(ctx, dir, &cvimage, &vfx);
    if (err < 0)
        return err;

#define LOAD(lib, field, name)                                      \
    do {                                                            \
        s->api.field = LIB_SYMBOL(lib, name);                       \
        if (!s->api.field) {                                        \
            av_log(ctx, AV_LOG_ERROR, "Missing symbol %s\n", name); \
            return AVERROR_EXTERNAL;                                \
        }                                                           \
    } while (0)
    LOAD(cvimage, ImageInit,     "NvCVImage_Init");
    LOAD(cvimage, ImageAlloc,    "NvCVImage_Alloc");
    LOAD(cvimage, ImageDealloc,  "NvCVImage_Dealloc");
    LOAD(vfx,     CreateEffect,  "NvVFX_CreateEffect");
    LOAD(vfx,     DestroyEffect, "NvVFX_DestroyEffect");
    LOAD(vfx,     SetImage,      "NvVFX_SetImage");
    LOAD(vfx,     SetU32,        "NvVFX_SetU32");
    LOAD(vfx,     SetCudaStream, "NvVFX_SetCudaStream");
    LOAD(vfx,     Load,          "NvVFX_Load");
    LOAD(vfx,     Run,           "NvVFX_Run");
#undef LOAD
    return 0;
}

#define VFX(call)                                                         \
    do {                                                                  \
        int status = s->api.call;                                         \
        if (status) {                                                     \
            av_log(ctx, AV_LOG_ERROR, "VFX SDK error %d in %s\n",         \
                   status, #call);                                        \
            return AVERROR_EXTERNAL;                                      \
        }                                                                 \
    } while (0)

/* ---- setup, with the CUDA context current ---- */

static int setup_effect(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    extern const unsigned char ff_vf_nvvfg_cuda_ptx_data[];
    extern const unsigned int ff_vf_nvvfg_cuda_ptx_len;
    int err;

    err = ff_cuda_load_module(ctx, s->hwctx, &s->module,
                              ff_vf_nvvfg_cuda_ptx_data, ff_vf_nvvfg_cuda_ptx_len);
    if (err < 0)
        return err;
    err = CHECK_CU(cu->cuModuleGetFunction(&s->to_rgba, s->module,
                                           s->deep ? "to_rgb10" : "to_rgba"));
    if (err < 0)
        return err;
    err = CHECK_CU(cu->cuModuleGetFunction(&s->from_rgba, s->module,
                                           s->deep ? "from_rgb10" : "from_rgba"));
    if (err < 0)
        return err;

    for (int i = 0; i < 3; i++) {
        Surface *f = &s->surf[i];
        if (s->deep) {
            VFX(ImageAlloc(&f->image, s->width, s->height, NVCV_FORMAT_RGB10A2,
                           NVCV_TYPE_RGB10A2, NVCV_CHUNKY, NVCV_GPU, 32));
            f->ptr   = (CUdeviceptr)(uintptr_t)f->image.pixels;
            f->pitch = f->image.pitch;
            continue;
        }
        err = CHECK_CU(cu->cuMemAllocPitch(&f->ptr, &f->pitch, s->width * 4,
                                           s->height, 16));
        if (err < 0)
            return err;
        VFX(ImageInit(&f->image, s->width, s->height, f->pitch,
                      (void *)(uintptr_t)f->ptr, NVCV_RGBA, NVCV_U8,
                      NVCV_CHUNKY, NVCV_GPU));
    }

    VFX(CreateEffect("VideoFrameGeneration", &s->effect));
    VFX(SetCudaStream(s->effect, "CudaStream", s->hwctx->stream));
    VFX(SetImage(s->effect, "SrcImage0", &s->surf[0].image));
    VFX(SetImage(s->effect, "SrcImage1", &s->surf[1].image));
    VFX(SetU32(s->effect, "InputWidth", s->width));
    VFX(SetU32(s->effect, "InputHeight", s->height));
    VFX(SetU32(s->effect, "Mode", s->mode));
    VFX(SetU32(s->effect, "AutomaticShotChangeDetectionEnabled", 1));
    VFX(Load(s->effect));
    VFX(SetImage(s->effect, "DstImage0", &s->surf[2].image));
    return 0;
}

static void colour_params(const AVFrame *f, int deep, float *kr, float *kb,
                          float *black, float *yscale, float *cscale,
                          int *cosited)
{
    const int full = f->color_range == AVCOL_RANGE_JPEG;

    switch (f->colorspace) {
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M: *kr = 0.299f;  *kb = 0.114f;  break;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL: *kr = 0.2627f; *kb = 0.0593f; break;
    case AVCOL_SPC_BT709:     *kr = 0.2126f; *kb = 0.0722f; break;
    default:
        if (f->height <= 576) {
            *kr = 0.299f;  *kb = 0.114f;
        } else {
            *kr = 0.2126f; *kb = 0.0722f;
        }
    }
    *black   = full ? 0.0f : deep ? 64.0f : 16.0f;
    *yscale  = full ? (deep ? 1023.0f : 255.0f) : deep ? 876.0f : 219.0f;
    *cscale  = full ? (deep ? 1023.0f : 255.0f) : deep ? 896.0f : 224.0f;
    *cosited = f->chroma_location != AVCHROMA_LOC_CENTER &&
               f->chroma_location != AVCHROMA_LOC_TOP &&
               f->chroma_location != AVCHROMA_LOC_BOTTOM;
}

/* Dolby Vision video need not be BT.2020 underneath: keep what the matrix
 * pushes out of range instead of clipping it. */
static float headroom_gain(const AVFrame *f)
{
    return av_frame_get_side_data(f, AV_FRAME_DATA_DOVI_METADATA) ||
           av_frame_get_side_data(f, AV_FRAME_DATA_DOVI_RPU_BUFFER) ? 0.8f : 1.0f;
}

static int launch(AVFilterContext *ctx, CUfunction func, void **args, int w, int h)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    return CHECK_CU(cu->cuLaunchKernel(func, (w + 31) / 32, (h + 15) / 16, 1,
                                       32, 16, 1, 0, s->hwctx->stream, args, NULL));
}

static int upload(AVFilterContext *ctx, const AVFrame *in, Surface *dst)
{
    NVVFGContext *s = ctx->priv;
    CUdeviceptr luma = (CUdeviceptr)in->data[0], chroma = (CUdeviceptr)in->data[1];
    int dst_pitch = dst->pitch, lp = in->linesize[0], cp = in->linesize[1];
    float kr, kb, black, yscale, cscale;
    float gain = headroom_gain(in), offset = 0.5f * (1.0f - gain);
    int cosited;

    colour_params(in, s->deep, &kr, &kb, &black, &yscale, &cscale, &cosited);
    /* the 8 bit kernel does not take the last two */
    void *args[] = { &dst->ptr, &dst_pitch, &luma, &chroma, &lp, &cp,
                     &s->width, &s->height, &kr, &kb, &black, &yscale,
                     &cscale, &cosited, &gain, &offset };
    return launch(ctx, s->to_rgba, args, s->width, s->height);
}

static int download(AVFilterContext *ctx, AVFrame *out, Surface *src)
{
    NVVFGContext *s = ctx->priv;
    CUdeviceptr luma = (CUdeviceptr)out->data[0], chroma = (CUdeviceptr)out->data[1];
    int src_pitch = src->pitch, lp = out->linesize[0], cp = out->linesize[1];
    float kr, kb, black, yscale, cscale;
    float gain = headroom_gain(out), offset = 0.5f * (1.0f - gain);
    int cosited;

    colour_params(out, s->deep, &kr, &kb, &black, &yscale, &cscale, &cosited);
    void *args[] = { &luma, &chroma, &src->ptr, &lp, &cp, &src_pitch,
                     &s->width, &s->height, &kr, &kb, &black, &yscale,
                     &cscale, &cosited, &gain, &offset };
    return launch(ctx, s->from_rgba, args, (s->width + 1) / 2, (s->height + 1) / 2);
}

/* ---- frames ---- */

static AVFrame *new_output(AVFilterContext *ctx, const AVFrame *props,
                           int64_t pts, int64_t duration)
{
    NVVFGContext *s = ctx->priv;
    AVFrame *out = av_frame_alloc();

    if (!out)
        return NULL;
    if (av_hwframe_get_buffer(s->frames_ref, out, 0) < 0 ||
        av_frame_copy_props(out, props) < 0) {
        av_frame_free(&out);
        return NULL;
    }
    out->width    = s->width;
    out->height   = s->height;
    out->pts      = pts;
    out->duration = duration;
    return out;
}

/* The original frames are copied untouched. */
static int send_copy(AVFilterContext *ctx, const AVFrame *src,
                     int64_t pts, int64_t duration)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    AVFrame *out = new_output(ctx, src, pts, duration);
    CUcontext dummy;
    int err;

    if (!out)
        return AVERROR(ENOMEM);
    err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (err < 0)
        goto fail;
    for (int plane = 0; plane < 2 && err >= 0; plane++) {
        CUDA_MEMCPY2D copy = {
            .srcMemoryType = CU_MEMORYTYPE_DEVICE,
            .srcDevice     = (CUdeviceptr)src->data[plane],
            .srcPitch      = src->linesize[plane],
            .dstMemoryType = CU_MEMORYTYPE_DEVICE,
            .dstDevice     = (CUdeviceptr)out->data[plane],
            .dstPitch      = out->linesize[plane],
            .WidthInBytes  = (s->width + 1) / 2 * 2 * (s->deep ? 2 : 1),
            .Height        = plane ? (s->height + 1) / 2 : s->height,
        };
        err = CHECK_CU(cu->cuMemcpy2DAsync(&copy, s->hwctx->stream));
    }
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (err < 0)
        goto fail;
    return ff_filter_frame(ctx->outputs[0], out);
fail:
    av_frame_free(&out);
    return err;
}

static int generate(AVFilterContext *ctx, AVFrame **gen, int64_t start,
                    int64_t step, const AVFrame *props)
{
    NVVFGContext *s = ctx->priv;
    Surface *prev = &s->surf[s->cur ^ 1], *cur = &s->surf[s->cur];

    VFX(SetImage(s->effect, "SrcImage0", &prev->image));
    VFX(SetImage(s->effect, "SrcImage1", &cur->image));
    VFX(SetU32(s->effect, "ShotChange", 0));
    for (int k = 1; k < s->factor; k++) {
        int err;

        gen[k - 1] = new_output(ctx, props, start + k * step, step);
        if (!gen[k - 1])
            return AVERROR(ENOMEM);
        VFX(SetU32(s->effect, "FrameMultiplier", s->factor));
        VFX(SetU32(s->effect, "FrameIndex", k));
        VFX(Run(s->effect, 0));
        err = download(ctx, gen[k - 1], &s->surf[2]);
        if (err < 0)
            return err;
    }
    return 0;
}

/* Output s->prev followed by the frames between it and in. */
static int process_pair(AVFilterContext *ctx, const AVFrame *in)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    /* The output time base is the input one divided by the factor: all exact. */
    const int64_t start = s->prev->pts * s->factor;
    const int64_t step  = in->pts - s->prev->pts;
    AVFrame *gen[MAX_FACTOR - 1] = { 0 };
    CUcontext dummy;
    int err;

    err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (err < 0)
        return err;
    s->cur ^= 1;
    err = upload(ctx, in, &s->surf[s->cur]);
    if (err >= 0)
        err = generate(ctx, gen, start, step, s->prev);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (err < 0)
        goto fail;

    err = send_copy(ctx, s->prev, start, step);
    for (int k = 0; k < s->factor - 1 && err >= 0; k++) {
        AVFrame *out = gen[k];
        gen[k] = NULL;
        err = ff_filter_frame(ctx->outputs[0], out);
    }
fail:
    for (int k = 0; k < MAX_FACTOR - 1; k++)
        av_frame_free(&gen[k]);
    return err;
}

/* The first frame of a sequence: nothing to interpolate yet. */
static int seed(AVFilterContext *ctx, const AVFrame *in)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));

    if (err < 0)
        return err;
    s->cur ^= 1;
    err = upload(ctx, in, &s->surf[s->cur]);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return err;
}

static int activate(AVFilterContext *ctx)
{
    AVFilterLink *inlink = ctx->inputs[0];
    AVFilterLink *outlink = ctx->outputs[0];
    NVVFGContext *s = ctx->priv;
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
            err = seed(ctx, in);
            s->prev = in;
            ff_inlink_request_frame(inlink);
            return err;
        }
        if (in->pts < s->prev->pts) {
            /* timestamp discontinuity: start over */
            err = send_copy(ctx, s->prev, s->prev->pts * s->factor, 0);
            if (err >= 0)
                err = seed(ctx, in);
        } else {
            err = process_pair(ctx, in);
        }
        av_frame_free(&s->prev);
        s->prev = in;
        return err;
    }

    if (ff_inlink_acknowledge_status(inlink, &status, &pts)) {
        if (s->prev) {
            err = send_copy(ctx, s->prev, s->prev->pts * s->factor, 0);
            av_frame_free(&s->prev);
            if (err < 0)
                return err;
        }
        ff_outlink_set_status(outlink, status,
                              pts == AV_NOPTS_VALUE ? pts : pts * s->factor);
        return 0;
    }

    FF_FILTER_FORWARD_WANTED(outlink, inlink);

    return FFERROR_NOT_READY;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *il = ff_filter_link(inlink);
    FilterLink *ol = ff_filter_link(outlink);
    NVVFGContext *s = ctx->priv;
    AVHWFramesContext *in_frames, *frames;
    CudaFunctions *cu;
    CUcontext dummy;
    int err;

    if (!il->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "CUDA frames are required (hardware decoding or hwupload_cuda)\n");
        return AVERROR(EINVAL);
    }
    in_frames = (AVHWFramesContext *)il->hw_frames_ctx->data;
    if (in_frames->sw_format != AV_PIX_FMT_NV12 &&
        in_frames->sw_format != AV_PIX_FMT_P010) {
        av_log(ctx, AV_LOG_ERROR, "Only 4:2:0 video of 8 or 10 bits (nv12, p010) is supported, not %s\n",
               av_get_pix_fmt_name(in_frames->sw_format));
        return AVERROR(ENOSYS);
    }
    s->deep = in_frames->sw_format == AV_PIX_FMT_P010;
    s->hwctx  = in_frames->device_ctx->hwctx;
    s->width  = inlink->w;
    s->height = inlink->h;
    cu = s->hwctx->internal->cuda_dl;

    s->frames_ref = av_hwframe_ctx_alloc(in_frames->device_ref);
    if (!s->frames_ref)
        return AVERROR(ENOMEM);
    frames = (AVHWFramesContext *)s->frames_ref->data;
    frames->format    = AV_PIX_FMT_CUDA;
    frames->sw_format = in_frames->sw_format;
    frames->width     = FFALIGN(s->width, 2);
    frames->height    = FFALIGN(s->height, 2);
    err = av_hwframe_ctx_init(s->frames_ref);
    if (err < 0)
        return err;
    ol->hw_frames_ctx = av_buffer_ref(s->frames_ref);
    if (!ol->hw_frames_ctx)
        return AVERROR(ENOMEM);

    err = load_api(ctx);
    if (err < 0)
        return err;
    err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (err < 0)
        return err;
    err = setup_effect(ctx);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (err < 0)
        return err;

    outlink->time_base = av_mul_q(inlink->time_base, (AVRational) { 1, s->factor });
    ol->frame_rate = av_mul_q(il->frame_rate, (AVRational) { s->factor, 1 });
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;

    av_frame_free(&s->prev);
    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            if (s->effect)
                s->api.DestroyEffect(s->effect);
            for (int i = 0; i < 3; i++)
                if (!s->surf[i].ptr)
                    continue;
                else if (s->deep)
                    s->api.ImageDealloc(&s->surf[i].image);
                else
                    CHECK_CU(cu->cuMemFree(s->surf[i].ptr));
            if (s->module)
                CHECK_CU(cu->cuModuleUnload(s->module));
            CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        }
    }
    av_buffer_unref(&s->frames_ref);
}

#define OFFSET(x) offsetof(NVVFGContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)
static const AVOption nvvfg_cuda_options[] = {
    { "factor", "frame rate multiplier", OFFSET(factor), AV_OPT_TYPE_INT, { .i64 = 2 }, 2, MAX_FACTOR, FLAGS },
    { "mode", "quality of the generation", OFFSET(mode), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 2, FLAGS, .unit = "mode" },
        { "low",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 0 }, 0, 0, FLAGS, .unit = "mode" },
        { "medium", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 1 }, 0, 0, FLAGS, .unit = "mode" },
        { "high",   NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 2 }, 0, 0, FLAGS, .unit = "mode" },
    { "libpath", "directory with the VFX SDK libraries (default: $NVVFX_LIB_PATH, else next to the program)",
      OFFSET(libpath), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { NULL },
};

AVFILTER_DEFINE_CLASS(nvvfg_cuda);

static const AVFilterPad nvvfg_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_output,
    },
};

const FFFilter ff_vf_nvvfg_cuda = {
    .p.name         = "nvvfg_cuda",
    .p.description  = NULL_IF_CONFIG_SMALL("Frame rate multiplication with NVIDIA Video Frame Generation"),
    .p.priv_class   = &nvvfg_cuda_class,
    .priv_size      = sizeof(NVVFGContext),
    .activate       = activate,
    .uninit         = uninit,
    FILTER_INPUTS(ff_video_default_filterpad),
    FILTER_OUTPUTS(nvvfg_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
