/* SPDX-FileCopyrightText: 2019-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "gpu_shader_common_math.glsl"
#include "gpu_shader_material_thin_film_lib.glsl"
#include "gpu_shader_math_vector_safe_lib.glsl"
#include "gpu_shader_utildefines_lib.glsl"

[[node]]
void node_bsdf_glass(float4 color,
                     float roughness,
                     float ior,
                     float dispersion_coefficient,
                     float3 N,
                     float weight,
                     float thin_film_thickness,
                     float thin_film_ior,
                     const float do_multiscatter,
                     sampler1DArray film_lut,
                     float film_layer,
                     Closure &result)
{
  color = max(color, float4(0.0f));
  roughness = saturate(roughness);
  ior = max(ior, 1e-5f);
  N = safe_normalize(N);

  float3 V = coordinate_incoming(g_data.P);
  float NV = dot(N, V);

  float2 bsdf = bsdf_lut(NV, roughness, ior, do_multiscatter != 0.0f);

  /* Albos build: thin film, as in Cycles. */
  float3 reflectance = float3(bsdf.x);
  float3 transmittance = float3(bsdf.y);
  thin_film_dielectric_apply(
      thin_film_thickness, thin_film_ior, NV, film_lut, film_layer, reflectance, transmittance);

  ClosureReflection reflection_data;
  const float reflection_max = math_reduce_max(reflectance);
  reflection_data.weight = weight * reflection_max;
  reflection_data.color = color.rgb * safe_divide(reflectance, reflection_max);
  reflection_data.N = N;
  reflection_data.roughness = roughness;

  ClosureRefraction refraction_data;
  const float transmission_max = math_reduce_max(transmittance);
  refraction_data.weight = weight * transmission_max;
  refraction_data.color = color.rgb * safe_divide(transmittance, transmission_max);
  refraction_data.N = N;
  refraction_data.roughness = roughness;
  refraction_data.ior = ior;

  result = closure_eval(reflection_data, refraction_data);
}
