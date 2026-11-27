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
 * Filters of the NVIDIA VFX SDK: frame rate multiplication (nvvfg_cuda, Video
 * Frame Generation) and upscaling (nvvsr_cuda, Video Super Resolution).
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
    int (*SetF32)(NvVFX_Handle effect, const char *name, float val);
    int (*SetCudaStream)(NvVFX_Handle effect, const char *name, CUstream stream);
    int (*Load)(NvVFX_Handle effect);
    int (*Run)(NvVFX_Handle effect, int async);
} VFXApi;

typedef struct Surface {
    CUdeviceptr ptr;
    size_t      pitch;
    NvCVImage   image;
    int         w, h;
} Surface;

typedef struct NVVFGContext {
    const AVClass *class;

    /* frame generation */
    int   factor;
    int   mode;
    /* super resolution */
    int   out_w, out_h;
    int   quality;
    float strength;

    char *libpath;
    int   superres;   /* which of the two filters this is */

    AVCUDADeviceContext *hwctx;
    AVBufferRef *frames_ref;
    CUmodule     module;
    CUfunction   to_rgba, from_rgba;

    VFXApi       api;
    NvVFX_Handle effect;
    /* generation: [0] and [1] hold the two frames of a pair and take turns, [2]
     * is the output. Super resolution: [0] is the input, [1] the output. */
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

static int load_sdk(AVFilterContext *ctx, const char *dir, void **cvimage,
                    void **vfx, int superres)
{
    void *unused;
    int err = load_library(ctx, dir, "NVCVImage.dll", cvimage);
    if (err >= 0)
        err = load_library(ctx, dir, "NVVideoEffects.dll", vfx);
    /* the SDK only finds the effect if it is loaded already */
    if (superres) {
        if (err >= 0)
            err = load_library(ctx, dir, "nvngxruntime.dll", &unused);
        if (err >= 0)
            err = load_library(ctx, dir, "nvVFXVideoSuperRes.dll", &unused);
    } else if (err >= 0) {
        err = load_library(ctx, dir, "nvVFXVideoFrameGeneration.dll", &unused);
    }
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

static int load_sdk(AVFilterContext *ctx, const char *dir, void **cvimage,
                    void **vfx, int superres)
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
    if (superres) {
        if (err >= 0)
            err = load_library(ctx, dir, "libnvngxruntime.so", &unused);
        if (err >= 0)
            err = load_library(ctx, dir, "libnvVFXVideoSuperRes.so", &unused);
    } else if (err >= 0) {
        err = load_library(ctx, dir, "libnvVFXVideoFrameGeneration.so", &unused);
    }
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
    err = load_sdk(ctx, dir, &cvimage, &vfx, s->superres);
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
    LOAD(vfx,     SetF32,        "NvVFX_SetF32");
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

static int alloc_surface(AVFilterContext *ctx, Surface *f, int w, int h)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int err;

    f->w = w;
    f->h = h;
    if (s->deep) {
        VFX(ImageAlloc(&f->image, w, h, NVCV_FORMAT_RGB10A2, NVCV_TYPE_RGB10A2,
                       NVCV_CHUNKY, NVCV_GPU, 32));
        f->ptr   = (CUdeviceptr)(uintptr_t)f->image.pixels;
        f->pitch = f->image.pitch;
        return 0;
    }
    err = CHECK_CU(cu->cuMemAllocPitch(&f->ptr, &f->pitch, w * 4, h, 16));
    if (err < 0)
        return err;
    VFX(ImageInit(&f->image, w, h, f->pitch, (void *)(uintptr_t)f->ptr,
                  NVCV_RGBA, NVCV_U8, NVCV_CHUNKY, NVCV_GPU));
    return 0;
}

static int load_kernels(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    extern const unsigned char ff_vf_nvvfx_cuda_ptx_data[];
    extern const unsigned int ff_vf_nvvfx_cuda_ptx_len;
    int err;

    err = ff_cuda_load_module(ctx, s->hwctx, &s->module,
                              ff_vf_nvvfx_cuda_ptx_data, ff_vf_nvvfx_cuda_ptx_len);
    if (err < 0)
        return err;
    err = CHECK_CU(cu->cuModuleGetFunction(&s->to_rgba, s->module,
                                           s->deep ? "to_rgb10" : "to_rgba"));
    if (err < 0)
        return err;
    return CHECK_CU(cu->cuModuleGetFunction(&s->from_rgba, s->module,
                                            s->deep ? "from_rgb10" : "from_rgba"));
}

static int setup_generation(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;
    int err = load_kernels(ctx);

    for (int i = 0; i < 3 && err >= 0; i++)
        err = alloc_surface(ctx, &s->surf[i], s->width, s->height);
    if (err < 0)
        return err;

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

static int setup_superres(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;
    int err = load_kernels(ctx);

    if (err >= 0)
        err = alloc_surface(ctx, &s->surf[0], s->width, s->height);
    if (err >= 0)
        err = alloc_surface(ctx, &s->surf[1], s->out_w, s->out_h);
    if (err < 0)
        return err;

    VFX(CreateEffect("VideoSuperRes", &s->effect));
    VFX(SetCudaStream(s->effect, "CudaStream", s->hwctx->stream));
    VFX(SetU32(s->effect, "ImageEncodingMode", s->deep));
    VFX(SetU32(s->effect, "QualityLevel", s->quality));
    VFX(SetF32(s->effect, "Strength", s->strength));
    VFX(SetImage(s->effect, "DstImage0", &s->surf[1].image));
    VFX(Load(s->effect));
    VFX(SetImage(s->effect, "SrcImage0", &s->surf[0].image));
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
                     &dst->w, &dst->h, &kr, &kb, &black, &yscale,
                     &cscale, &cosited, &gain, &offset };
    return launch(ctx, s->to_rgba, args, dst->w, dst->h);
}

/* ref is the frame the surface was computed from: it decides the matrix, which
 * would otherwise be guessed anew from the size of the output */
static int download(AVFilterContext *ctx, AVFrame *out, Surface *src,
                    const AVFrame *ref)
{
    NVVFGContext *s = ctx->priv;
    CUdeviceptr luma = (CUdeviceptr)out->data[0], chroma = (CUdeviceptr)out->data[1];
    int src_pitch = src->pitch, lp = out->linesize[0], cp = out->linesize[1];
    float kr, kb, black, yscale, cscale;
    float gain = headroom_gain(ref), offset = 0.5f * (1.0f - gain);
    int cosited;

    colour_params(ref, s->deep, &kr, &kb, &black, &yscale, &cscale, &cosited);
    void *args[] = { &luma, &chroma, &src->ptr, &lp, &cp, &src_pitch,
                     &src->w, &src->h, &kr, &kb, &black, &yscale,
                     &cscale, &cosited, &gain, &offset };
    return launch(ctx, s->from_rgba, args, (src->w + 1) / 2, (src->h + 1) / 2);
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
    out->width    = ctx->outputs[0]->w;
    out->height   = ctx->outputs[0]->h;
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
        err = download(ctx, gen[k - 1], &s->surf[2], props);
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

/* Frames pool of the given size and the SDK, for either filter. */
static int config_common(AVFilterLink *outlink, int out_w, int out_h)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *il = ff_filter_link(inlink);
    FilterLink *ol = ff_filter_link(outlink);
    NVVFGContext *s = ctx->priv;
    AVHWFramesContext *in_frames, *frames;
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
    outlink->w = out_w;
    outlink->h = out_h;

    s->frames_ref = av_hwframe_ctx_alloc(in_frames->device_ref);
    if (!s->frames_ref)
        return AVERROR(ENOMEM);
    frames = (AVHWFramesContext *)s->frames_ref->data;
    frames->format    = AV_PIX_FMT_CUDA;
    frames->sw_format = in_frames->sw_format;
    frames->width     = FFALIGN(out_w, 2);
    frames->height    = FFALIGN(out_h, 2);
    err = av_hwframe_ctx_init(s->frames_ref);
    if (err < 0)
        return err;
    ol->hw_frames_ctx = av_buffer_ref(s->frames_ref);
    if (!ol->hw_frames_ctx)
        return AVERROR(ENOMEM);

    return load_api(ctx);
}

static int run_setup(AVFilterContext *ctx, int (*setup)(AVFilterContext *))
{
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));

    if (err < 0)
        return err;
    err = setup(ctx);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return err;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *il = ff_filter_link(inlink);
    FilterLink *ol = ff_filter_link(outlink);
    NVVFGContext *s = ctx->priv;
    int err = config_common(outlink, inlink->w, inlink->h);

    if (err >= 0)
        err = run_setup(ctx, setup_generation);
    if (err < 0)
        return err;

    outlink->time_base = av_mul_q(inlink->time_base, (AVRational) { 1, s->factor });
    ol->frame_rate = av_mul_q(il->frame_rate, (AVRational) { s->factor, 1 });
    return 0;
}

static av_cold int init_superres(AVFilterContext *ctx)
{
    NVVFGContext *s = ctx->priv;

    s->superres = 1;
    return 0;
}

static int config_superres(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    NVVFGContext *s = ctx->priv;
    /* 0 keeps the size of the input, as the denoise and deblur levels need */
    int w = s->out_w ? s->out_w : inlink->w;
    int h = s->out_h ? s->out_h : inlink->h;
    int err;

    s->out_w = w;
    s->out_h = h;
    err = config_common(outlink, w, h);
    if (err >= 0)
        err = run_setup(ctx, setup_superres);
    return err;
}

static int superres_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    NVVFGContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    AVFrame *out = new_output(ctx, in, in->pts, in->duration);
    CUcontext dummy;
    float kr, kb, black, yscale, cscale;
    int cosited, err;

    if (!out) {
        err = AVERROR(ENOMEM);
        goto fail;
    }
    err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (err < 0)
        goto fail;
    err = upload(ctx, in, &s->surf[0]);
    if (err >= 0 && s->api.Run(s->effect, 0)) {
        av_log(ctx, AV_LOG_ERROR, "VFX SDK error running super resolution\n");
        err = AVERROR_EXTERNAL;
    }
    if (err >= 0)
        err = download(ctx, out, &s->surf[1], in);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (err < 0)
        goto fail;

    /* say which matrix was used when the input left it to its size */
    colour_params(in, s->deep, &kr, &kb, &black, &yscale, &cscale, &cosited);
    if (out->colorspace == AVCOL_SPC_UNSPECIFIED)
        out->colorspace = kr > 0.28f ? AVCOL_SPC_SMPTE170M : AVCOL_SPC_BT709;
    av_frame_free(&in);
    return ff_filter_frame(ctx->outputs[0], out);
fail:
    av_frame_free(&in);
    av_frame_free(&out);
    return err;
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

static const AVOption nvvsr_cuda_options[] = {
    { "w", "output width (0: as the input)", OFFSET(out_w), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 16384, FLAGS },
    { "h", "output height (0: as the input)", OFFSET(out_h), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 16384, FLAGS },
    { "quality", "model and level", OFFSET(quality), AV_OPT_TYPE_INT, { .i64 = 4 }, 0, 19, FLAGS, .unit = "quality" },
        { "bicubic",           NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 0 },  0, 0, FLAGS, .unit = "quality" },
        { "low",               NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 1 },  0, 0, FLAGS, .unit = "quality" },
        { "medium",            NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 2 },  0, 0, FLAGS, .unit = "quality" },
        { "high",              NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 3 },  0, 0, FLAGS, .unit = "quality" },
        { "ultra",             NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 4 },  0, 0, FLAGS, .unit = "quality" },
        { "denoise_low",       NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 8 },  0, 0, FLAGS, .unit = "quality" },
        { "denoise_medium",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 9 },  0, 0, FLAGS, .unit = "quality" },
        { "denoise_high",      NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 10 }, 0, 0, FLAGS, .unit = "quality" },
        { "denoise_ultra",     NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 11 }, 0, 0, FLAGS, .unit = "quality" },
        { "deblur_low",        NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 12 }, 0, 0, FLAGS, .unit = "quality" },
        { "deblur_medium",     NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 13 }, 0, 0, FLAGS, .unit = "quality" },
        { "deblur_high",       NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 14 }, 0, 0, FLAGS, .unit = "quality" },
        { "deblur_ultra",      NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 15 }, 0, 0, FLAGS, .unit = "quality" },
        { "highbitrate_low",   NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 16 }, 0, 0, FLAGS, .unit = "quality" },
        { "highbitrate_medium",NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 17 }, 0, 0, FLAGS, .unit = "quality" },
        { "highbitrate_high",  NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 18 }, 0, 0, FLAGS, .unit = "quality" },
        { "highbitrate_ultra", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = 19 }, 0, 0, FLAGS, .unit = "quality" },
    { "strength", "strength of the effect", OFFSET(strength), AV_OPT_TYPE_FLOAT, { .dbl = 1 }, 0, 1, FLAGS },
    { "libpath", "directory with the VFX SDK libraries (default: $NVVFX_LIB_PATH, else next to the program)",
      OFFSET(libpath), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { NULL },
};

AVFILTER_DEFINE_CLASS(nvvsr_cuda);

static const AVFilterPad nvvsr_cuda_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = superres_frame,
    },
};

static const AVFilterPad nvvsr_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_superres,
    },
};

const FFFilter ff_vf_nvvsr_cuda = {
    .p.name         = "nvvsr_cuda",
    .p.description  = NULL_IF_CONFIG_SMALL("Upscaling with NVIDIA Video Super Resolution"),
    .p.priv_class   = &nvvsr_cuda_class,
    .priv_size      = sizeof(NVVFGContext),
    .init           = init_superres,
    .uninit         = uninit,
    FILTER_INPUTS(nvvsr_cuda_inputs),
    FILTER_OUTPUTS(nvvsr_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
