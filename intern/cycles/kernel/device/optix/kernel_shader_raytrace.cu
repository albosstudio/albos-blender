/* SPDX-FileCopyrightText: 2021-2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Copy of the regular kernels with additional shader ray-tracing kernel that takes
 * much longer to compiler. This is only loaded when needed by the scene. */

#include "kernel/device/optix/compat.h"
#include "kernel/device/optix/globals.h"

#include "kernel/device/gpu/image.h"

#include "kernel/integrator/photon_trace.h"
#include "kernel/integrator/shade_surface.h"

extern "C" __global__ void __raygen__kernel_optix_integrator_shade_surface_raytrace()
{
  const int global_index = optixGetLaunchIndex().x;
  const int path_index = (kernel_params.path_index_array) ?
                             kernel_params.path_index_array[global_index] :
                             global_index;
  integrator_shade_surface_raytrace(nullptr, path_index, kernel_params.render_buffer);
}

/* Albos build: photon caustics. Launch parameters: num_tiles holds the number of photons, and
 * max_tile_work_size the photon pass index. */
extern "C" __global__ void __raygen__kernel_optix_photon_trace()
{
  const int global_index = optixGetLaunchIndex().x;
  const int work_size = optixGetLaunchDimensions().x;
  const int num_photons = kernel_params.num_tiles;
  const int pass = kernel_params.max_tile_work_size;
  for (int i = global_index; i < num_photons; i += work_size) {
    photon_trace<KERNEL_FEATURE_NODE_MASK_SURFACE>(nullptr, global_index, i, num_photons, pass);
  }
}
