/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Albos build: glass light pass.
 *
 * Volumes inside glass: light reaching a volume from outside goes straight through the glass
 * around it (taking on the glass color and its Fresnel loss), for shadow rays and for the rays
 * scattering on from the volume alike. Without this the glass blocks every shadow ray, and
 * volumes inside glass only get light through refracted paths, which is very noisy. */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* Whether the point is inside the object's bounding box (world space). */
ccl_device_inline bool glass_pass_object_contains(KernelGlobals kg,
                                                  const int object,
                                                  const float3 P)
{
  if (object == OBJECT_NONE) {
    return false;
  }
  const float4 bmin = kernel_data_fetch(object_bounds, object * 2);
  const float4 bmax = kernel_data_fetch(object_bounds, object * 2 + 1);
  return P.x >= bmin.x && P.y >= bmin.y && P.z >= bmin.z && P.x <= bmax.x && P.y <= bmax.y &&
         P.z <= bmax.z;
}

/* A ray that started in a volume at P (scattering or a shadow ray) goes straight through this
 * glass surface: the material allows it, and P is inside the glass object, so the volume is
 * the glass's content and not, say, fog in the room around it. */
ccl_device_inline bool glass_pass_volume_light(KernelGlobals kg,
                                               const int shader,
                                               const int object,
                                               const float3 P)
{
  if (kernel_data.integrator.use_glass_light_volumes != GLASS_LIGHT_VOLUMES_READY) {
    return false;
  }
  const int glass = kernel_data_fetch(shaders, shader & SHADER_MASK).albos_glass;
  if ((glass & (SHADER_ALBOS_GLASS | SHADER_ALBOS_GLASS_LIGHT_VOLUMES)) !=
      (SHADER_ALBOS_GLASS | SHADER_ALBOS_GLASS_LIGHT_VOLUMES))
  {
    return false;
  }
  return glass_pass_object_contains(kg, object, P);
}

CCL_NAMESPACE_END
