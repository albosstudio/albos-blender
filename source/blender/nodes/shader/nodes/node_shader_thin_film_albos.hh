/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** ile
 * \ingroup shdnodes
 *
 * Albos build: thin film colors for EEVEE, the same model as Cycles (see thin_film_tint() in
 * intern/cycles/kernel/closure/bsdf_util.h). The film color depends only on the optical path
 * difference (the extra distance light travels inside the film), so it is computed here once into
 * a lookup row, in the scene's working color space, and the shader reads it
 * (gpu_shader_material_thin_film_lib.glsl).
 *
 * The color conversion is ported from LuxCoreRender (slg/materials/thinfilmcoating.cpp,
 * luxrays/core/color/color.cpp), Copyright 1998-2020 by the LuxCoreRender authors,
 * Apache License 2.0.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_color_types.h"

#include "GPU_material.hh"

#include "IMB_colormanagement.hh"

#include "MEM_guardedalloc.h"

namespace blender::nodes {

/* Must match THIN_FILM_LUT_OPD_MAX in gpu_shader_material_thin_film_lib.glsl. */
inline constexpr float ALBOS_THIN_FILM_LUT_OPD_MAX = 10800.0f;

/* CIE 1931 color matching functions at 64 even wavenumbers from 1/730 to 1/380 nm^-1, times
 * wavelength^2, Y column summing to 1. Same as Cycles' thin_film_cmf (kernel/tables.h). */
inline constexpr float albos_thin_film_cmf[64][3] = {
    {0.000198f, 0.000069f, 0.000000f}, {0.000400f, 0.000146f, 0.000000f}, {0.000763f, 0.000273f, 0.000000f},
    {0.001409f, 0.000508f, 0.000000f}, {0.002747f, 0.000993f, 0.000000f}, {0.004956f, 0.001806f, 0.000000f},
    {0.008545f, 0.003138f, 0.000000f}, {0.014170f, 0.005254f, 0.000000f}, {0.021688f, 0.008179f, 0.000000f},
    {0.031164f, 0.012083f, 0.000000f}, {0.041443f, 0.016691f, 0.000000f}, {0.052268f, 0.022146f, 0.000005f},
    {0.061879f, 0.028011f, 0.000014f}, {0.068005f, 0.033610f, 0.000019f}, {0.070595f, 0.039036f, 0.000043f},
    {0.069582f, 0.044108f, 0.000061f}, {0.065840f, 0.048663f, 0.000071f}, {0.059935f, 0.052465f, 0.000095f},
    {0.053025f, 0.055289f, 0.000109f}, {0.045714f, 0.057055f, 0.000126f}, {0.038485f, 0.057617f, 0.000177f},
    {0.031726f, 0.057196f, 0.000275f}, {0.025585f, 0.055900f, 0.000440f}, {0.020159f, 0.053900f, 0.000709f},
    {0.015400f, 0.051141f, 0.001121f}, {0.011256f, 0.047591f, 0.001695f}, {0.007639f, 0.043319f, 0.002414f},
    {0.004601f, 0.038358f, 0.003311f}, {0.002343f, 0.032760f, 0.004637f}, {0.000919f, 0.026859f, 0.006563f},
    {0.000266f, 0.021446f, 0.008889f}, {0.000175f, 0.016835f, 0.011385f}, {0.000459f, 0.013195f, 0.014365f},
    {0.001039f, 0.010459f, 0.018276f}, {0.001906f, 0.008385f, 0.023334f}, {0.003095f, 0.006810f, 0.029662f},
    {0.004591f, 0.005561f, 0.037067f}, {0.006280f, 0.004513f, 0.044993f}, {0.008075f, 0.003667f, 0.052935f},
    {0.009846f, 0.003011f, 0.060253f}, {0.011039f, 0.002484f, 0.064179f}, {0.011843f, 0.002038f, 0.066034f},
    {0.012334f, 0.001662f, 0.066449f}, {0.012594f, 0.001349f, 0.065975f}, {0.012717f, 0.001089f, 0.065125f},
    {0.012503f, 0.000881f, 0.063013f}, {0.011917f, 0.000695f, 0.059312f}, {0.010960f, 0.000532f, 0.053981f},
    {0.009644f, 0.000393f, 0.047061f}, {0.007808f, 0.000282f, 0.037878f}, {0.005892f, 0.000192f, 0.028436f},
    {0.004086f, 0.000121f, 0.019621f}, {0.002774f, 0.000080f, 0.013286f}, {0.001888f, 0.000053f, 0.009022f},
    {0.001232f, 0.000034f, 0.005874f}, {0.000809f, 0.000021f, 0.003847f}, {0.000567f, 0.000015f, 0.002694f},
    {0.000399f, 0.000011f, 0.001896f}, {0.000272f, 0.000007f, 0.001293f}, {0.000183f, 0.000005f, 0.000873f},
    {0.000122f, 0.000003f, 0.000586f}, {0.000086f, 0.000003f, 0.000410f}, {0.000057f, 0.000002f, 0.000271f},
    {0.000044f, 0.000001f, 0.000205f},
};

inline void albos_thin_film_xyz_to_rgb(const float xyz[3], float rgb[3])
{
  rgb[0] = 2.868707590f * xyz[0] - 1.423544264f * xyz[1] - 0.445163326f * xyz[2];
  rgb[1] = -1.132582322f * xyz[0] + 2.095320624f * xyz[1] + 0.037261698f * xyz[2];
  rgb[2] = 0.061924148f * xyz[0] - 0.216627384f * xyz[1] + 1.154703235f * xyz[2];
}

inline void albos_thin_film_project_edge(
    const float x0, const float y0, const float x1, const float y1, float &x, float &y)
{
  const float a = (y1 - y0) / (x1 - x0);
  const float b = y0 - a * x0;
  const float a_ortho = -1.0f / a;
  const float b_ortho = -a_ortho * x + y;
  float xc = (b_ortho - b) / (a - a_ortho);
  float yc = a * xc + b;
  if (xc < std::min(x0, x1)) {
    xc = std::min(x0, x1);
    yc = (x0 < x1) ? y0 : y1;
  }
  else if (xc > std::max(x0, x1)) {
    xc = std::max(x0, x1);
    yc = (x0 > x1) ? y0 : y1;
  }
  x = xc;
  y = yc;
}

/* XYZ to LuxCore's RGB; colors outside its gamut move to the gamut edge at the same luminance. */
inline void albos_thin_film_xyz_to_rgb_constrained(const float xyz[3], float rgb[3])
{
  albos_thin_film_xyz_to_rgb(xyz, rgb);
  if (rgb[0] >= 0.0f && rgb[1] >= 0.0f && rgb[2] >= 0.0f) {
    return;
  }
  const float Y = xyz[1];
  const float sum = xyz[0] + xyz[1] + xyz[2];
  if (!(Y > 0.0f) || !(sum > 0.0f)) {
    rgb[0] = rgb[1] = rgb[2] = 0.0f;
    return;
  }
  float x = xyz[0] / sum;
  float y = xyz[1] / sum;
  const float xr = 0.63f, yr = 0.34f, xg = 0.31f, yg = 0.595f, xb = 0.155f, yb = 0.07f;
  const float a_br = (yr - yb) / (xr - xb);
  const float a_bg = (yg - yb) / (xg - xb);
  const float a_gr = (yr - yg) / (xr - xg);
  if (y < a_br * x + (yb - a_br * xb)) {
    albos_thin_film_project_edge(xb, yb, xr, yr, x, y);
  }
  else if (y > a_bg * x + (yb - a_bg * xb)) {
    albos_thin_film_project_edge(xb, yb, xg, yg, x, y);
  }
  else if (y > a_gr * x + (yg - a_gr * xg)) {
    albos_thin_film_project_edge(xg, yg, xr, yr, x, y);
  }
  const float projected[3] = {x * Y / y, Y, (1.0f - x - y) * Y / y};
  albos_thin_film_xyz_to_rgb(projected, rgb);
  for (int c = 0; c < 3; c++) {
    rgb[c] = std::max(rgb[c], 0.0f);
  }
}

/* The film tint for optical path differences from 0 to ALBOS_THIN_FILM_LUT_OPD_MAX nm, as a color
 * band row for the shader. */
inline GPUNodeLink *albos_thin_film_lut(GPUMaterial *mat, float *r_layer)
{
  const int size = CM_TABLE + 1;
  float *data = MEM_new_array_uninitialized<float>(size * 4, "thin film lut");
  const double wavenumber_start = 1.379720169e-03;
  const double wavenumber_step = 1.971431146e-05;
  for (int i = 0; i < size; i++) {
    const double opd = double(ALBOS_THIN_FILM_LUT_OPD_MAX) * i / (size - 1);
    const float coherence = float(std::exp(-std::pow(opd / 6600.0, 4.0)));
    float xyz[3] = {0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 64; k++) {
      const double phase = 2.0 * 3.14159265358979323846 * opd * (wavenumber_start + k * wavenumber_step);
      const float intensity = float(0.5 + 0.5 * std::cos(phase));
      for (int c = 0; c < 3; c++) {
        xyz[c] += albos_thin_film_cmf[k][c] * intensity;
      }
    }
    float rgb[3];
    albos_thin_film_xyz_to_rgb_constrained(xyz, rgb);
    float tint_rec709[3];
    for (int c = 0; c < 3; c++) {
      tint_rec709[c] = 1.0f + coherence * (rgb[c] - 1.0f);
    }
    float tint[3];
    IMB_colormanagement_rec709_to_scene_linear(tint, tint_rec709);
    data[i * 4 + 0] = tint[0];
    data[i * 4 + 1] = tint[1];
    data[i * 4 + 2] = tint[2];
    data[i * 4 + 3] = 1.0f;
  }
  return GPU_color_band(mat, size, data, r_layer);
}

}  // namespace blender::nodes
