/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Albos build: thin film for EEVEE, the same model as Cycles (thin_film_tint() in
 * intern/cycles/kernel/closure/bsdf_util.h). The film color only depends on the optical path
 * difference, so the node computes it once into a lookup row in the scene's working color space
 * (node_shader_thin_film_albos.hh) and this reads it. EEVEE evaluates it at the view angle. */

#include "gpu_shader_math_base_lib.glsl"
#include "gpu_shader_math_vector_safe_lib.glsl"
#include "gpu_shader_utildefines_lib.glsl"

/* Octane-equivalent thickness to physical thickness. */
#define THIN_FILM_THICKNESS_SCALE 2.0f
/* Optical path difference (nm) around which the colors fade out. */
#define THIN_FILM_COHERENCE_LENGTH 6600.0f
/* Lower film IORs reflect as strongly as this one. Must match Cycles. */
#define THIN_FILM_STRENGTH_MIN_IOR 1.33f
/* Must match ALBOS_THIN_FILM_LUT_OPD_MAX and the row size (CM_TABLE + 1) of the lookup. */
#define THIN_FILM_LUT_OPD_MAX 10800.0f
#define THIN_FILM_LUT_SIZE 257.0f

/* Color tint of the film for light arriving at cos_theta_i from air. film_reflectance is the
 * film's own reflection, which dielectrics use (see thin_film_dielectric_apply). */
float3 thin_film_tint(float thickness,
                      float film_ior,
                      float cos_theta_i,
                      sampler1DArray lut,
                      float layer,
                      float &film_reflectance)
{
  film_reflectance = 0.0f;
  if (!(thickness > 0.1f) || !(film_ior > 1.0001f)) {
    return float3(1.0f);
  }
  cos_theta_i = saturate(abs(cos_theta_i));

  /* Angle inside the film, and the extra distance travelled in it. */
  const float sin2_film = (1.0f - square(cos_theta_i)) / square(film_ior);
  const float cos_film = sqrt(max(1.0f - sin2_film, 0.0f));
  const float opd = 2.0f * film_ior * THIN_FILM_THICKNESS_SCALE * thickness * cos_film;
  const float coherence = exp(-square(square(opd / THIN_FILM_COHERENCE_LENGTH)));
  if (coherence < 1e-3f) {
    return float3(1.0f);
  }

  /* The film's own reflection: the film over a base of IOR film_ior^2 at zero thickness, both
   * polarizations averaged. Below THIN_FILM_STRENGTH_MIN_IOR it stays as strong as at that IOR;
   * the bands still follow the real film IOR. */
  const float strength_ior = max(film_ior, THIN_FILM_STRENGTH_MIN_IOR);
  const float sin2_strength = (1.0f - square(cos_theta_i)) / square(strength_ior);
  const float base_ior = square(strength_ior);
  const float cos_base = sqrt(max(1.0f - sin2_strength / square(strength_ior), 0.0f));
  const float r_s = (cos_theta_i - base_ior * cos_base) / (cos_theta_i + base_ior * cos_base);
  const float r_p = (base_ior * cos_theta_i - cos_base) / (base_ior * cos_theta_i + cos_base);
  film_reflectance = 0.5f * (square(r_s) + square(r_p)) * coherence;

  const float t = (min(opd / THIN_FILM_LUT_OPD_MAX, 1.0f) * (THIN_FILM_LUT_SIZE - 1.0f) + 0.5f) /
                  THIN_FILM_LUT_SIZE;
  return texture(lut, float2(t, layer)).rgb;
}

/* Metals: the film tints the reflection. */
float3 thin_film_conductor_apply(float3 reflectance,
                                 float thickness,
                                 float film_ior,
                                 float cos_theta_i,
                                 sampler1DArray lut,
                                 float layer)
{
  float unused;
  const float3 tint = thin_film_tint(thickness, film_ior, cos_theta_i, lut, layer, unused);
  return min(reflectance * tint, float3(1.0f));
}

/* Dielectrics: the tint applies to the stronger of the material's reflection and the film's,
 * and what the film reflects is taken from the light that goes through. */
void thin_film_dielectric_apply(float thickness,
                                float film_ior,
                                float cos_theta_i,
                                sampler1DArray lut,
                                float layer,
                                float3 &reflectance,
                                float3 &transmittance)
{
  float film_reflectance;
  const float3 tint = thin_film_tint(
      thickness, film_ior, cos_theta_i, lut, layer, film_reflectance);
  if (film_reflectance == 0.0f) {
    return;
  }
  const float3 film_reflectance3 = min(tint * max(reflectance, float3(film_reflectance)),
                                       float3(1.0f));
  transmittance *= saturate(
      safe_divide(float3(1.0f) - film_reflectance3, float3(1.0f) - reflectance));
  reflectance = film_reflectance3;
}
