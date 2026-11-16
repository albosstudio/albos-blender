/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Albos build: photon caustics, shared parts.
 *
 * Materials with "Cast Caustics" enabled (glass, water, metal...) send light on as photons:
 * every sample, photons leave the lights towards those objects, bounce through them (losing
 * light in the volumes they cross), and are stored where they land on the first surface that
 * does not cast caustics. Camera paths then
 * add the light of the photons near each surface they hit (photon gathering), which gives clean
 * caustics where path tracing alone would need a huge number of samples.
 *
 * To count every light path exactly once, the light that photons carry is taken out of path
 * tracing: after a camera path bounces diffusely off a surface where photons were gathered and
 * then goes through caustic-casting surfaces, light from lamps (and the world, when it sends
 * photons) that reaches it is skipped, because the photons gathered at that surface already
 * contain it. */

#pragma once

#include "kernel/globals.h"

#include "kernel/closure/bsdf.h"
#include "kernel/integrator/state.h"

#include "util/atomic.h"
#include "util/hash.h"

CCL_NAMESPACE_BEGIN

/* Camera path flags, stored in the path state (photon_flags). */
enum PhotonPathFlag {
  /* The path bounced diffusely off a surface where photons were gathered. */
  PHOTON_PATH_PENDING = (1 << 0),
  /* After that, the path went through surfaces that cast caustics: light from lamps reaching it
   * is already counted by the photons. */
  PHOTON_PATH_CHAIN = (1 << 1),
};

/* The other bits of photon_flags count the bounces through caustic-casting surfaces since the
 * chain started. Photons stop after Photon Depth such bounces, so longer chains (common in
 * thin-walled glass) are left to path tracing. */
#define PHOTON_PATH_COUNT_SHIFT 2
#define PHOTON_PATH_COUNT_MAX 63

ccl_device_inline uint8_t photon_path_flags_add_bounce(const uint8_t flags)
{
  const uint count = min(uint(flags >> PHOTON_PATH_COUNT_SHIFT) + 1u, uint(PHOTON_PATH_COUNT_MAX));
  return uint8_t((flags & ((1u << PHOTON_PATH_COUNT_SHIFT) - 1u)) |
                 (count << PHOTON_PATH_COUNT_SHIFT));
}

/* Most photons looked at per grid cell when gathering. Denser cells are subsampled, with the
 * result scaled up to match. Keeps gathering fast in the brightest caustics. */
#define PHOTON_GATHER_MAX_PER_CELL 128

ccl_device_inline bool photon_shader_casts_caustics(KernelGlobals kg, const int shader)
{
  return kernel_data_fetch(shaders, (shader & SHADER_MASK)).use_caustic_photons != 0;
}

/* Lamps (point, spot, area, sun) emit photons, and the world unless its Caustic Photons option
 * is off. Emissive meshes send photons too, see photon_mesh_light_emits(). */
ccl_device_inline bool photon_light_type_emits(KernelGlobals kg, const int type)
{
  return type == LIGHT_POINT || type == LIGHT_SPOT || type == LIGHT_AREA || type == LIGHT_SUN ||
         (type == LIGHT_BACKGROUND && kernel_data.integrator.photon_world);
}

/* The light of a light sample is in the photons: a lamp that sends photons (Photon Lights),
 * or the world with its Caustic Photons option on. */
ccl_device_inline bool photon_lamp_emits(KernelGlobals kg, const int lamp)
{
  return lamp >= 0 && kernel_data_fetch(lights, lamp).use_caustic_photons != 0;
}

/* True when light from lamps reaching this path is already in the photons. For direct light at
 * a caustic-casting surface, pending_bounces is 1: that surface's bounce is not counted yet. */
ccl_device_inline bool photon_path_skips_lamps(KernelGlobals kg,
                                               ConstIntegratorState state,
                                               const int pending_bounces = 0)
{
  const uint flags = INTEGRATOR_STATE(state, path, photon_flags);
  return kernel_data.integrator.use_photon_caustics && (flags & PHOTON_PATH_CHAIN) &&
         int(flags >> PHOTON_PATH_COUNT_SHIFT) + pending_bounces <=
             kernel_data.integrator.photon_max_bounce;
}

/* True for an emissive mesh that sends photons. Only its triangles whose material uses Emission
 * Sampling do (shader_flag has SD_MIS_FRONT or SD_MIS_BACK). Only called on caustic chains, so
 * the short search through the emitters is rare. */
ccl_device_inline bool photon_mesh_light_emits(KernelGlobals kg,
                                               const int object,
                                               const int shader_flag)
{
  if (!(shader_flag & (SD_MIS_FRONT | SD_MIS_BACK))) {
    return false;
  }
  for (int e = 0; e < kernel_data.integrator.photon_num_emitters; e++) {
    if (kernel_data_fetch(photon_emitters, e).object == object) {
      return true;
    }
  }
  return false;
}

/* True when light from the world reaching this path is already in the photons. */
ccl_device_inline bool photon_path_skips_world(KernelGlobals kg, ConstIntegratorState state)
{
  return kernel_data.integrator.photon_world && photon_path_skips_lamps(kg, state);
}

ccl_device_inline float photon_shader_caustic_intensity(KernelGlobals kg, const int shader)
{
  return kernel_data_fetch(shaders, (shader & SHADER_MASK)).caustic_intensity;
}

/* The photon grid array: heads of the per-cell lists, photon counts per cell, the number of
 * photons stored, then the blur radius and inverse cell size of the current photon pass. */
#define PHOTON_GRID_COUNTER(grid_size) (2 * (grid_size))
#define PHOTON_GRID_RADIUS(grid_size) (2 * (grid_size) + 1)
#define PHOTON_GRID_INV_CELL(grid_size) (2 * (grid_size) + 2)

/* Blur radius of a photon pass starting at this sample. It shrinks as samples go by, following
 * probabilistic progressive photon mapping (Knaus and Zwicker 2011, alpha = 2/3): radius^2
 * falls like samples^(-1/3), slow enough that noise keeps going down while the blur goes to
 * zero, so caustics converge to the exact result. */
ccl_device_inline float photon_pass_radius(KernelGlobals kg, const int pass)
{
  return kernel_data.integrator.photon_radius * powf(float(max(pass, 0) + 1), -1.0f / 6.0f);
}

ccl_device_inline uint photon_grid_cell(KernelGlobals kg, const int x, const int y, const int z)
{
  return hash_uint3(uint(x), uint(y), uint(z)) & uint(kernel_data.integrator.photon_grid_size - 1);
}

/* Octahedral encoding of a unit vector in 32 bits. */
ccl_device_inline uint photon_pack_direction(const float3 d)
{
  const float l1 = fabsf(d.x) + fabsf(d.y) + fabsf(d.z);
  float x = d.x / l1;
  float y = d.y / l1;
  if (d.z < 0.0f) {
    const float ox = x;
    x = (1.0f - fabsf(y)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
    y = (1.0f - fabsf(ox)) * ((y >= 0.0f) ? 1.0f : -1.0f);
  }
  const uint ux = uint(clamp(x * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f + 0.5f);
  const uint uy = uint(clamp(y * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f + 0.5f);
  return ux | (uy << 16);
}

ccl_device_inline float3 photon_unpack_direction(const uint u)
{
  float x = float(u & 0xFFFF) * (2.0f / 65535.0f) - 1.0f;
  float y = float(u >> 16) * (2.0f / 65535.0f) - 1.0f;
  const float z = 1.0f - fabsf(x) - fabsf(y);
  if (z < 0.0f) {
    const float ox = x;
    x = (1.0f - fabsf(y)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
    y = (1.0f - fabsf(ox)) * ((y >= 0.0f) ? 1.0f : -1.0f);
  }
  return normalize(make_float3(x, y, z));
}

/* Atomically replace *p with value and return what was there before. */
ccl_device_inline uint photon_atomic_exchange(ccl_global uint *p, const uint value)
{
#if defined(__KERNEL_CUDA__) || defined(__KERNEL_HIP__) || defined(__KERNEL_OPTIX__)
  return atomicExch((unsigned int *)p, value);
#elif defined(__KERNEL_ONEAPI__)
  sycl::atomic_ref<unsigned int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      ref(*p);
  return ref.exchange(value);
#elif defined(__KERNEL_METAL__)
  return atomic_exchange_explicit((ccl_global atomic_uint *)p, value, memory_order_relaxed);
#else
  uint expected = *p;
  while (true) {
    const uint previous = atomic_cas_uint32(p, expected, value);
    if (previous == expected) {
      return previous;
    }
    expected = previous;
  }
#endif
}

/* Light the photons near sd->P reflect towards the camera path, through the diffuse closures
 * (the photons only stand in for the diffuse part of the surface). */
ccl_device Spectrum photon_gather(KernelGlobals kg, ccl_private ShaderData *sd)
{
  bool has_diffuse = false;
  for (int i = 0; i < sd->num_closure; i++) {
    if (CLOSURE_IS_BSDF_DIFFUSE(sd->closure[i].type)) {
      has_diffuse = true;
      break;
    }
  }
  if (!has_diffuse) {
    return zero_spectrum();
  }

  const uint grid_size = uint(kernel_data.integrator.photon_grid_size);
  const ccl_global uint *grid = kernel_data_array(photon_grid);
  /* Radius of the photon pass that filled the grid. */
  float radius = __uint_as_float(grid[PHOTON_GRID_RADIUS(grid_size)]);
  float inv_cell_size = __uint_as_float(grid[PHOTON_GRID_INV_CELL(grid_size)]);
  if (!(radius > 0.0f)) {
    radius = kernel_data.integrator.photon_radius;
    inv_cell_size = kernel_data.integrator.photon_inv_cell_size;
  }
  const float radius_sq = sqr(radius);
  const ccl_global KernelPhoton *photons = kernel_data_array(photons);

  /* Cells are twice the radius, so the 2x2x2 cells nearest to P hold every photon in range. */
  const float3 q = sd->P * inv_cell_size - make_float3(0.5f, 0.5f, 0.5f);
  const int base_x = int(floorf(q.x));
  const int base_y = int(floorf(q.y));
  const int base_z = int(floorf(q.z));

  Spectrum sum = zero_spectrum();
  for (int c = 0; c < 8; c++) {
    const uint cell = photon_grid_cell(
        kg, base_x + (c & 1), base_y + ((c >> 1) & 1), base_z + ((c >> 2) & 1));
    uint index = grid[cell];
    const uint count = grid[grid_size + cell];

    uint visited = 0;
    Spectrum cell_sum = zero_spectrum();
    while (index != 0 && visited < PHOTON_GATHER_MAX_PER_CELL) {
      const ccl_global KernelPhoton *photon = &photons[index - 1];
      index = uint(photon->next + 1);
      visited++;

      const float3 P = make_float3(photon->P[0], photon->P[1], photon->P[2]);
      const float dist_sq = len_squared(P - sd->P);
      if (dist_sq >= radius_sq) {
        continue;
      }
      /* Only photons that arrived on the side of the surface this path sees. */
      const float3 wi = photon_unpack_direction(photon->wi);
      const float cos_ng = dot(wi, sd->Ng);
      if (cos_ng <= 0.0f) {
        continue;
      }

      Spectrum f = zero_spectrum();
      for (int i = 0; i < sd->num_closure; i++) {
        const ccl_private ShaderClosure *sc = &sd->closure[i];
        if (CLOSURE_IS_BSDF_DIFFUSE(sc->type)) {
          float pdf;
          f += bsdf_eval(kg, sd, sc, wi, &pdf) * sc->weight;
        }
      }

      /* bsdf_eval includes the cosine with the shading normal, while photon flux is per area of
       * the actual surface, hence the division by the geometric cosine. Epanechnikov kernel
       * weight for smooth falloff at the edge of the radius. */
      const Spectrum flux = rgb_to_spectrum(
          make_float3(photon->flux[0], photon->flux[1], photon->flux[2]));
      cell_sum += f * flux * ((1.0f - dist_sq / radius_sq) / fmaxf(cos_ng, 0.1f));
    }

    if (count > visited && visited > 0) {
      cell_sum *= float(count) / float(visited);
    }
    sum += cell_sum;
  }

  /* Epanechnikov kernel normalization over the disk of the radius. */
  return sum * (2.0f / (M_PI_F * radius_sq));
}

CCL_NAMESPACE_END
