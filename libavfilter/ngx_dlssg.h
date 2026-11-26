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
 * Plain C interface to NVIDIA NGX DLSS Frame Generation on Vulkan.
 * The DLSS-G parameter headers of the NGX SDK are C++ only.
 */

#ifndef AVFILTER_NGX_DLSSG_H
#define AVFILTER_NGX_DLSSG_H

#include <stddef.h>
#include <wchar.h>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

/* The NGX SDK libraries for Windows only link with MSVC: for MinGW builds this
 * wrapper is built with MSVC into a DLL of its own. */
#ifdef FF_NGX_BUILD_DLL
#define FF_NGX_API __declspec(dllexport)
#else
#define FF_NGX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FFNGXDlssg FFNGXDlssg;

typedef struct FFNGXImage {
    VkImage     image;
    VkImageView view;
    VkFormat    format;
    unsigned    width, height;
} FFNGXImage;

typedef struct FFNGXDevice {
    VkInstance                instance;
    VkPhysicalDevice          phys_dev;
    VkDevice                  device;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    PFN_vkGetDeviceProcAddr   get_device_proc_addr;
} FFNGXDevice;

/* All functions return 0 on success, otherwise the NGX result code. */

/**
 * Initialise NGX on a device.
 *
 * @param lib_dir       directory holding libnvidia-ngx-dlssg.so.<version>
 * @param data_dir      writable directory for NGX logs and temporary data
 * @param max_generated receives the largest number of frames that can be
 *                      generated per input frame pair
 */
FF_NGX_API unsigned ff_ngx_dlssg_open(FFNGXDlssg **ctx, const FFNGXDevice *dev,
                           const wchar_t *lib_dir, const wchar_t *data_dir,
                           unsigned *max_generated);

/** Record the creation of the DLSS-G feature into a command buffer. */
FF_NGX_API unsigned ff_ngx_dlssg_create(FFNGXDlssg *ctx, VkCommandBuffer cmd,
                             unsigned width, unsigned height, VkFormat format);

/**
 * Record the generation of frame `index` (1..count) between the previously
 * evaluated colour frame and `color`.
 *
 * Inputs must be in SHADER_READ_ONLY_OPTIMAL layout, the output in GENERAL.
 * Motion vectors are in pixels and point from the current to the previous frame.
 */
FF_NGX_API unsigned ff_ngx_dlssg_evaluate(FFNGXDlssg *ctx, VkCommandBuffer cmd,
                               const FFNGXImage *color, const FFNGXImage *depth,
                               const FFNGXImage *mvec, const FFNGXImage *out,
                               unsigned index, unsigned count, int reset);

/** Release the feature and NGX. All GPU work using it must have completed. */
FF_NGX_API void ff_ngx_dlssg_close(FFNGXDlssg **ctx);

#ifdef __cplusplus
}
#endif

#endif /* AVFILTER_NGX_DLSSG_H */
