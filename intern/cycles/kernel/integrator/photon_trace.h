/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Albos build: photon caustics, tracing photons from the lights (see photon.h). */

#pragma once

#include "kernel/bvh/bvh.h"

#include "kernel/integrator/nested_dielectric.h"
#include "kernel/integrator/photon.h"
#include "kernel/integrator/shade_surface.h"
#include "kernel/integrator/volume_shader.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/light/background.h"
#include "kernel/light/light.h"
#include "kernel/light/sample.h"

CCL_NAMESPACE_BEGIN

/* A direction towards the world, following its importance map and the sun of a Sky Texture,
 * the same strategies camera paths use (portals aside, they only help inside rooms). Returns
 * the direction pointing away from the scene, with its probability per solid angle. */
ccl_device float3 photon_background_sample(KernelGlobals kg,
                                           float2 rand,
                                           ccl_private float *pdf)
{
  float sun_weight = kernel_data.background.sun_weight;
  float map_weight = (kernel_data.background.map_res_x > 0) ? kernel_data.background.map_weight :
                                                              0.0f;
  const float total = sun_weight + map_weight;
  if (!(total > 0.0f)) {
    *pdf = 1.0f / M_4PI_F;
    return sample_uniform_sphere(rand);
  }
  sun_weight /= total;
  map_weight /= total;

  float3 D;
  if (rand.x < sun_weight) {
    rand.x /= sun_weight;
    D = background_sun_sample(kg, rand, pdf);
    *pdf *= sun_weight;
    if (map_weight > 0.0f) {
      *pdf += map_weight * background_map_pdf(kg, D);
    }
  }
  else {
    rand.x = (map_weight < 1.0f) ? (rand.x - sun_weight) / map_weight : rand.x;
    D = background_map_sample(kg, rand, pdf);
    *pdf *= map_weight;
    if (sun_weight > 0.0f) {
      *pdf += sun_weight * background_sun_pdf(kg, D);
    }
  }
  return D;
}

/* Light the world sends along -D (D points away from the scene), as seen by a ray going
 * through a caustic-casting surface. */
ccl_device Spectrum photon_background_eval(KernelGlobals kg,
                                           IntegratorState state,
                                           const float3 D)
{
  ShaderDataTinyStorage emission_sd_storage;
  ccl_private ShaderData *emission_sd = AS_SHADER_DATA(&emission_sd_storage);
  shader_setup_from_background(kg, emission_sd, zero_float3(), D, 0.0f, 0.5f);
  surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE_BACKGROUND>(
      kg, state, emission_sd, nullptr, PATH_RAY_VISIBILITY_TRANSMIT, PATH_RAY_EMISSION);
  return surface_shader_background(emission_sd);
}

#ifdef __VOLUME__
/* Most steps when marching through volumes whose density varies (textures, smoke). */
#  define PHOTON_VOLUME_MAX_STEPS 64

/* Light left after travelling a distance t along the ray through the volumes the photon is
 * inside (Volume Absorption, Volume Scatter, Principled Volume...): Beer-Lambert with their
 * extinction, so absorption tints the photon and scattering dims it. Light that scatters is not
 * carried on: camera paths find it with path tracing (see integrate_volume_phase_scatter). Even
 * volumes need one look-up, varying ones are marched in jittered steps. */
ccl_device Spectrum photon_volume_transmittance(KernelGlobals kg,
                                                IntegratorState state,
                                                const ccl_private Ray *ray,
                                                const float t0,
                                                const float t1,
                                                const float jitter)
{
  const float t = t1 - t0;
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) ||
      INTEGRATOR_STATE_ARRAY(state, volume_stack, 0, shader) == SHADER_NONE || !(t > 0.0f))
  {
    return one_spectrum();
  }

  int steps = 1;
  if (!volume_is_homogeneous<false>(kg, state)) {
    /* Object step sizes only exist with ray marching (Volume Biased); otherwise a fixed count. */
    float step_size = FLT_MAX;
    for (int i = 0; kernel_data.integrator.volume_ray_marching; i++) {
      const VolumeStack entry = volume_stack_read<false>(state, i);
      if (entry.shader == SHADER_NONE) {
        break;
      }
      if (!volume_is_homogeneous(kg, entry) && entry.object != OBJECT_NONE &&
          entry.object != kernel_data.background.object_index)
      {
        step_size = fminf(step_size, kernel_data_fetch(volume_step_size, entry.object));
      }
    }
    steps = (step_size < FLT_MAX && step_size > 0.0f) ?
                clamp(int(ceilf(t / step_size)), 1, PHOTON_VOLUME_MAX_STEPS) :
                PHOTON_VOLUME_MAX_STEPS / 4;
  }

  ShaderDataTinyStorage volume_sd_storage;
  ccl_private ShaderData *volume_sd = AS_SHADER_DATA(&volume_sd_storage);
  Ray segment = *ray;
  segment.tmin = 0.0f;
  shader_setup_from_volume(volume_sd, &segment, OBJECT_NONE);

  const float dt = t / float(steps);
  Spectrum optical_depth = zero_spectrum();
  for (int i = 0; i < steps; i++) {
    volume_sd->P = ray->P + ray->D * (t0 + (float(i) + ((steps == 1) ? 0.5f : jitter)) * dt);
    /* The emission flag skips storing phase functions: only the extinction is needed. */
    volume_shader_eval<false>(
        kg, state, volume_sd, PATH_RAY_VISIBILITY_TRANSMIT, PATH_RAY_REFLECT | PATH_RAY_EMISSION);
    if (volume_sd->flag & SD_EXTINCTION) {
      optical_depth += volume_sd->closure_transparent_extinction * dt;
    }
  }
  return exp(-optical_depth);
}
#endif

/* Clear the photon grid before a new photon pass. */
ccl_device void photon_reset(KernelGlobals kg, const int index)
{
  if (index <= PHOTON_GRID_COUNTER(kernel_data.integrator.photon_grid_size)) {
    kernel_data_write(photon_grid, index, 0u);
  }
}

/* Store a photon that landed at P, coming from direction wi. */
ccl_device_inline void photon_store(KernelGlobals kg,
                                    const float3 P,
                                    const float3 wi,
                                    const Spectrum flux,
                                    const float inv_cell_size)
{
  ccl_global uint *grid = kernel_data_array(photon_grid);
  const uint grid_size = uint(kernel_data.integrator.photon_grid_size);

  const uint index = atomic_fetch_and_add_uint32(&grid[PHOTON_GRID_COUNTER(grid_size)], 1);
  if (index >= uint(kernel_data.integrator.photon_capacity)) {
    return;
  }

  const float3 q = P * inv_cell_size;
  const uint cell = photon_grid_cell(kg, int(floorf(q.x)), int(floorf(q.y)), int(floorf(q.z)));
  const uint previous = photon_atomic_exchange(&grid[cell], index + 1);
  atomic_fetch_and_add_uint32(&grid[grid_size + cell], 1);

  const float3 rgb = spectrum_to_rgb(flux);
  KernelPhoton photon;
  photon.P[0] = P.x;
  photon.P[1] = P.y;
  photon.P[2] = P.z;
  photon.next = int(previous) - 1;
  photon.flux[0] = rgb.x;
  photon.flux[1] = rgb.y;
  photon.flux[2] = rgb.z;
  photon.wi = photon_pack_direction(wi);
  kernel_data_write(photons, index, photon);
}

/* Overlapping caustic objects have overlapping target spheres around the same light, so one
 * photon direction can be picked through several of that light's emitters. Each would count the
 * light in full, making caustics where objects overlap too bright. The balance heuristic shares
 * it between them instead: this returns the photon's share for emitter e, whose own density for
 * the photon was own_pdf.
 *
 * P and D: the photon's start and direction. For lamps and meshes, the density is over directions
 * from P towards each target (grown by extra_radius); for sun and world light (parallel), over
 * lines in direction D, which hit each target's disk with density 1 / disk area. */
ccl_device float photon_emitter_share(KernelGlobals kg,
                                      const int e,
                                      const float own_pdf,
                                      const float3 P,
                                      const float3 D,
                                      const float extra_radius,
                                      const bool parallel)
{
  const ccl_global KernelPhotonEmitter *emitter = &kernel_data_fetch(photon_emitters, e);
  if (emitter->group_count <= 1) {
    return 1.0f;
  }
  const float own = emitter->pick_pdf * own_pdf;
  float total = own;
  for (int i = emitter->group_start; i < emitter->group_start + emitter->group_count; i++) {
    if (i == e) {
      continue;
    }
    const ccl_global KernelPhotonEmitter *other = &kernel_data_fetch(photon_emitters, i);
    const float3 center = make_float3(other->center[0], other->center[1], other->center[2]);
    float pdf = 0.0f;
    if (parallel) {
      const float3 to_center = center - P;
      const float perp_sq = len_squared(to_center - D * dot(to_center, D));
      if (perp_sq <= sqr(other->radius)) {
        pdf = 1.0f / (M_PI_F * sqr(other->radius));
      }
    }
    else {
      const float radius = other->radius + extra_radius;
      float dist;
      const float3 to_center = safe_normalize_len(center - P, &dist);
      if (dist <= radius) {
        pdf = 1.0f / (4.0f * M_PI_F);
      }
      else {
        const float one_minus_cos = sin_sqr_to_one_minus_cos(sqr(radius / dist));
        if (1.0f - dot(to_center, D) <= one_minus_cos) {
          pdf = 1.0f / (M_2PI_F * one_minus_cos);
        }
      }
    }
    total += other->pick_pdf * pdf;
  }
  return (total > 0.0f) ? own / total : 1.0f;
}

/* Start a photon from an emissive mesh: a triangle picked by area, a point on it and a direction
 * towards the target sphere. The emission is read at that point the same way as for a camera ray
 * hitting the mesh, so textured and two-sided emission work. */
ccl_device_inline bool photon_emit_mesh(KernelGlobals kg,
                                        IntegratorState state,
                                        const ccl_private RNGState *rng_state,
                                        const ccl_global KernelPhotonEmitter *emitter,
                                        const int e,
                                        const float2 rand_point,
                                        const float2 rand_dir,
                                        const float scale,
                                        ccl_private float3 *r_P,
                                        ccl_private float3 *r_D,
                                        ccl_private Spectrum *r_flux,
                                        ccl_private int *r_object,
                                        ccl_private int *r_prim)
{
  if (emitter->tri_count <= 0) {
    return false;
  }

  /* Pick a triangle by its share of the area. */
  const float rand_tri = path_state_rng_2D(kg, rng_state, PRNG_LIGHT_TERMINATE).x;
  int lo = emitter->tri_offset;
  int hi = emitter->tri_offset + emitter->tri_count - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (rand_tri < kernel_data_fetch(photon_triangles, mid).cdf) {
      hi = mid;
    }
    else {
      lo = mid + 1;
    }
  }
  const ccl_global KernelPhotonTriangle *tri = &kernel_data_fetch(photon_triangles, lo);

  /* A uniform point on it (Heitz's low-distortion triangle mapping, as for mesh light
   * sampling). Barycentrics follow Cycles' triangle intersection: P = (1-u-v) V0 + u V1 + v V2. */
  const float time = 0.5f;
  float3 V[3];
  triangle_world_space_vertices(kg, tri->object, tri->prim, time, V);
  float u = rand_point.x;
  float v = rand_point.y;
  if (v > u) {
    u *= 0.5f;
    v -= u;
  }
  else {
    v *= 0.5f;
    u -= v;
  }
  const float3 P = (1.0f - u - v) * V[0] + u * V[1] + v * V[2];
  const float3 Ng = safe_normalize(cross(V[1] - V[0], V[2] - V[0]));

  /* A direction towards the target sphere. */
  const float3 center = make_float3(emitter->center[0], emitter->center[1], emitter->center[2]);
  float dist;
  const float3 to_center = safe_normalize_len(center - P, &dist);
  float3 D;
  float solid_angle;
  if (dist <= emitter->radius) {
    D = sample_uniform_sphere(rand_dir);
    solid_angle = 4.0f * M_PI_F;
  }
  else {
    const float one_minus_cos = sin_sqr_to_one_minus_cos(sqr(emitter->radius / dist));
    float cos_unused;
    float pdf_unused;
    D = sample_uniform_cone(to_center, one_minus_cos, rand_dir, &cos_unused, &pdf_unused);
    solid_angle = M_2PI_F * one_minus_cos;
  }

  /* Emission leaves both sides; the material decides how much (a Backfacing mask, say). */
  const float cos_light = fabsf(dot(Ng, D));
  if (!(cos_light > 0.0f)) {
    return false;
  }

  /* Read the emission like a camera ray arriving from D hitting this point. */
  Intersection isect;
  isect.t = 1.0f;
  isect.u = u;
  isect.v = v;
  isect.prim = tri->prim;
  isect.object = tri->object;
  isect.type = (kernel_data_fetch(object_flag, tri->object) & SD_OBJECT_HAS_VERTEX_MOTION) ?
                   PRIMITIVE_MOTION_TRIANGLE :
                   PRIMITIVE_TRIANGLE;
  Ray emit_ray ccl_optional_struct_init;
  emit_ray.P = P + D;
  emit_ray.D = -D;
  emit_ray.tmin = 0.0f;
  emit_ray.tmax = 2.0f;
  emit_ray.time = time;
  emit_ray.dP = 0.0f;
  emit_ray.dD = differential_zero_compact();
  emit_ray.self.object = OBJECT_NONE;
  emit_ray.self.prim = PRIM_NONE;
  emit_ray.self.light_object = OBJECT_NONE;
  emit_ray.self.light_prim = PRIM_NONE;

  ShaderDataTinyStorage emission_sd_storage;
  ccl_private ShaderData *emission_sd = AS_SHADER_DATA(&emission_sd_storage);
  shader_setup_from_ray(kg, emission_sd, &emit_ray, &isect);
  surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT>(
      kg, state, emission_sd, nullptr, PATH_RAY_VISIBILITY_NONE, PATH_RAY_EMISSION);
  if (emission_sd->flag & SD_CACHE_MISS) {
    return false;
  }
  const Spectrum L = surface_shader_emission(emission_sd);
  if (is_zero(L)) {
    return false;
  }

  /* Radiance times the cosine, over the area and solid angle the photon was picked from. */
  *r_P = P;
  *r_D = D;
  *r_flux = L * (cos_light * emitter->tri_area * solid_angle * scale *
                  photon_emitter_share(kg, e, 1.0f / solid_angle, P, D, 0.0f, false));
  /* The photon starts on this triangle and must not hit it again. */
  *r_object = tri->object;
  *r_prim = tri->prim;
  return true;
}

/* Start a photon: pick a light and a target sphere around caustic casters, then a point on the
 * light and a direction towards the sphere. Returns false if the photon carries no light. */
ccl_device bool photon_emit(KernelGlobals kg,
                            IntegratorState state,
                            const ccl_private RNGState *rng_state,
                            const int num_photons,
                            ccl_private Ray *ray,
                            ccl_private Spectrum *r_flux,
                            ccl_private bool *r_starts_far)
{
  const float3 rand_pick = path_state_rng_3D(kg, rng_state, PRNG_FILTER);
  const float2 rand_dir = path_state_rng_2D(kg, rng_state, PRNG_LENS_TIME);

  const int num_emitters = kernel_data.integrator.photon_num_emitters;
  int e = 0;
  while (e < num_emitters - 1 && rand_pick.x >= kernel_data_fetch(photon_emitters, e).cdf) {
    e++;
  }
  const ccl_global KernelPhotonEmitter *emitter = &kernel_data_fetch(photon_emitters, e);
  const int lamp = emitter->lamp;
  const float3 center = make_float3(emitter->center[0], emitter->center[1], emitter->center[2]);
  const float target_radius = emitter->radius;
  const float scale = 1.0f / (float(num_photons) * emitter->pick_pdf);

  const float2 rand_point = make_float2(rand_pick.y, rand_pick.z);

  float3 P;
  float3 D;
  Spectrum flux;
  LightType type = LIGHT_TRIANGLE;
  int self_object = OBJECT_NONE;
  int self_prim = PRIM_NONE;

  if (lamp < 0) {
    if (!photon_emit_mesh(kg,
                          state,
                          rng_state,
                          emitter,
                          e,
                          rand_point,
                          rand_dir,
                          scale,
                          &P,
                          &D,
                          &flux,
                          &self_object,
                          &self_prim))
    {
      return false;
    }
  }
  else {
    const ccl_global KernelLight *klight = &kernel_data_fetch(lights, lamp);
    type = (LightType)klight->type;

    if (type == LIGHT_BACKGROUND) {
      /* World: a direction from the importance map, and a start point on a disk covering the
       * target, outside the scene like for sun lights. */
      float pdf;
      const float3 to_world = photon_background_sample(kg, rand_dir, &pdf);
      if (!(pdf > 0.0f)) {
        return false;
      }
      D = -to_world;
      float3 axis_a;
      float3 axis_b;
      make_orthonormals(D, &axis_a, &axis_b);
      const float2 disk = sample_uniform_disk(rand_point) * target_radius;
      P = center + axis_a * disk.x + axis_b * disk.y - D * emitter->far_distance;

      /* Radiance times the disk area, per direction probability. */
      flux = photon_background_eval(kg, state, to_world) *
             (M_PI_F * sqr(target_radius) / pdf * scale *
              photon_emitter_share(
                  kg, e, 1.0f / (M_PI_F * sqr(target_radius)), P, D, 0.0f, true));
    }
    else if (type == LIGHT_SUN) {
      /* Parallel light: a direction inside the sun disk, and a start point on a disk covering the
       * target, far enough out to be outside the scene so occluders still cast shadows. */
      float cos_unused;
      float pdf_unused;
      D = sample_uniform_cone(
          klight->co, klight->sun.one_minus_cosangle, rand_dir, &cos_unused, &pdf_unused);
      float3 axis_a;
      float3 axis_b;
      make_orthonormals(D, &axis_a, &axis_b);
      const float2 disk = sample_uniform_disk(rand_point) * target_radius;
      P = center + axis_a * disk.x + axis_b * disk.y - D * emitter->far_distance;

      Spectrum shader_eval;
      if (light_sample_shader_eval_forward(kg, state, lamp, P, -D, FLT_MAX, 0.5f, shader_eval) !=
          SHADER_EVAL_OK)
      {
        return false;
      }
      /* Irradiance on a plane facing the sun, times the disk area. */
      const float sun_solid_angle = (klight->sun.angle > 0.0f) ?
                                        M_PI_F * sqr(sinf(klight->sun.angle)) :
                                        1.0f;
      flux = shader_eval * (klight->sun.eval_fac * sun_solid_angle * M_PI_F * sqr(target_radius) *
                            scale *
                            photon_emitter_share(
                                kg, e, 1.0f / (M_PI_F * sqr(target_radius)), P, D, 0.0f, true));
    }
    else {
      /* A point on the light. */
      float3 light_N = zero_float3();
      float area;
      if (type == LIGHT_AREA) {
        const float3 extent_u = klight->area.axis_u * klight->area.len_u;
        const float3 extent_v = klight->area.axis_v * klight->area.len_v;
        if (klight->area.invarea < 0.0f) {
          P = klight->co + ellipse_sample(extent_u * 0.5f, extent_v * 0.5f, rand_point);
          area = klight->area.len_u * klight->area.len_v * M_PI_4_F;
        }
        else {
          P = klight->co + extent_u * (rand_point.x - 0.5f) + extent_v * (rand_point.y - 0.5f);
          area = klight->area.len_u * klight->area.len_v;
        }
        light_N = klight->area.dir;
      }
      else if (klight->spot.is_sphere) {
        light_N = sample_uniform_sphere(rand_point);
        P = klight->co + light_N * klight->spot.radius;
        area = 4.0f * M_PI_F * sqr(klight->spot.radius);
      }
      else {
        /* Point light without a sphere: a disk facing every direction, or a true point. */
        P = klight->co;
        area = (klight->spot.radius > 0.0f) ? M_PI_F * sqr(klight->spot.radius) : 1.0f;
      }

      /* Soft Falloff point and spot lights: photons leave from a disk of the light's radius (see
       * below), so aim at the target grown by that radius to still reach all of it. */
      const bool is_facing_disk = (type != LIGHT_AREA && !klight->spot.is_sphere &&
                                   klight->spot.radius > 0.0f);
      const float cone_radius = target_radius + (is_facing_disk ? klight->spot.radius : 0.0f);

      /* A direction towards the target sphere. */
      float dist;
      const float3 to_center = safe_normalize_len(center - P, &dist);
      float solid_angle;
      if (dist <= cone_radius) {
        D = sample_uniform_sphere(rand_dir);
        solid_angle = 4.0f * M_PI_F;
      }
      else {
        const float one_minus_cos = sin_sqr_to_one_minus_cos(sqr(cone_radius / dist));
        float cos_unused;
        float pdf_unused;
        D = sample_uniform_cone(to_center, one_minus_cos, rand_dir, &cos_unused, &pdf_unused);
        solid_angle = M_2PI_F * one_minus_cos;
      }
      const float share = photon_emitter_share(
          kg, e, 1.0f / solid_angle, P, D, is_facing_disk ? klight->spot.radius : 0.0f, false);

      /* Point and spot lights with Soft Falloff (Blender's default) shine like a disk of their
       * radius facing whatever they light, so the photon leaves from a point on a disk facing
       * its direction. Leaving from the centre would make caustics too sharp. */
      if (is_facing_disk) {
        float3 axis_a;
        float3 axis_b;
        make_orthonormals(D, &axis_a, &axis_b);
        /* Own random dimension: PRNG_LIGHT is the same number as PRNG_LENS_TIME (the direction). */
        const float2 disk = sample_uniform_disk(
                                path_state_rng_2D(kg, rng_state, PRNG_LIGHT_TERMINATE)) *
                            klight->spot.radius;
        P += axis_a * disk.x + axis_b * disk.y;
      }

      float cos_light = 1.0f;
      if (!is_zero(light_N)) {
        cos_light = dot(light_N, D);
        if (cos_light <= 0.0f) {
          return false;
        }
      }

      /* Radiance leaving the light at P in direction D, evaluated the same way as a camera ray
       * that hits the light (spot cone, area light spread, light nodes and strength). */
      Intersection isect;
      isect.t = 1.0f;
      isect.u = 0.0f;
      isect.v = 0.0f;
      isect.prim = lamp;
      isect.object = klight->object_id;
      isect.type = PRIMITIVE_LAMP;
      const float3 ray_P = P + D;
      const float3 ray_D = -D;
      const LightEval light_eval = light_eval_from_intersection(
          kg, &isect, ray_P, ray_D, ray_D, PATH_RAY_REFLECT);
      if (light_eval.eval_fac == 0.0f) {
        return false;
      }
      Spectrum shader_eval;
      if (light_sample_shader_eval_forward(kg, state, lamp, ray_P, ray_D, 1.0f, 0.5f, shader_eval) !=
          SHADER_EVAL_OK)
      {
        return false;
      }
      flux = shader_eval * (light_eval.eval_fac * cos_light * area * solid_angle * scale * share);
    }
  }

  if (is_zero(flux) || !isfinite_safe(flux)) {
    return false;
  }

  /* Sun and world photons start at a made-up point outside the scene. */
  *r_starts_far = (type == LIGHT_SUN || type == LIGHT_BACKGROUND);
  ray->P = P;
  ray->D = D;
  ray->tmin = 0.0f;
  ray->tmax = FLT_MAX;
  ray->time = 0.5f;
  /* Footprint of the photon, like the pixel footprint of a camera ray: the average spacing of
   * the photons sent to this target, no larger than the blur radius. Bump and displacement
   * (bump) need it to measure the slope of the surface; without it they would be flat. */
  const float photons_to_target = fmaxf(float(num_photons) * emitter->pick_pdf, 1.0f);
  const float spacing = target_radius * sqrtf(M_PI_F / photons_to_target);
  ray->dP = clamp(spacing, 1e-5f, fmaxf(kernel_data.integrator.photon_radius, 1e-5f));
  ray->dD = differential_zero_compact();
  ray->self.object = self_object;
  ray->self.prim = self_prim;
  ray->self.light_object = OBJECT_NONE;
  ray->self.light_prim = PRIM_NONE;
  *r_flux = flux;
  return true;
}

/* Trace one photon. The integrator state is only used as scratch space for shading. */
template<uint node_feature_mask>
ccl_device void photon_trace(KernelGlobals kg,
                             IntegratorState state,
                             const int photon_index,
                             const int num_photons,
                             const int pass)
{
  /* Blur radius of this pass. One photon also writes it next to the grid for gathering. */
  const float radius = photon_pass_radius(kg, pass);
  const float inv_cell_size = 0.5f / radius;
  if (photon_index == 0) {
    const uint grid_size = uint(kernel_data.integrator.photon_grid_size);
    kernel_data_write(photon_grid, PHOTON_GRID_RADIUS(grid_size), __float_as_uint(radius));
    kernel_data_write(photon_grid, PHOTON_GRID_INV_CELL(grid_size), __float_as_uint(inv_cell_size));
  }

  const uint rng_pixel = hash_uint2(uint(photon_index), uint(kernel_data.integrator.seed) ^
                                                             0x5bd1e995u);
  path_state_init_integrator(kg, state, pass, rng_pixel, one_spectrum());
  INTEGRATOR_STATE_WRITE(state, path, rng_offset) = 0;
  INTEGRATOR_STATE_WRITE(state, path, flag) = PATH_RAY_REFLECT;
  INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_TRANSMIT;

  RNGState rng_state;
  path_state_rng_load(state, &rng_state);

  Ray ray ccl_optional_struct_init;
  Spectrum flux;
  bool starts_far = false;
  if (!photon_emit(kg, state, &rng_state, num_photons, &ray, &flux, &starts_far)) {
    return;
  }
  float flux_start = reduce_max(flux);

  /* Photon Depth: most bounces through caustic-casting surfaces. */
  const int max_bounce = kernel_data.integrator.photon_max_bounce;
  int transparent_bounce = 0;
  int caustic_bounces = 0;
  bool intensity_applied = false;

  for (int bounce = 0; bounce <= max_bounce + kernel_data.integrator.transparent_max_bounce;
       bounce++)
  {
    Intersection isect ccl_optional_struct_init;
    if (!scene_intersect(kg, &ray, PATH_RAY_VISIBILITY_TRANSMIT, &isect)) {
      return;
    }

#ifdef __VOLUME__
    /* Volumes along the way. Sun and world photons start far outside the scene, so for them the
     * world volume (if any) only counts from where they first hit something. */
    if (!(bounce == 0 && starts_far)) {
      flux *= photon_volume_transmittance(kg,
                                          state,
                                          &ray,
                                          ray.tmin,
                                          isect.t,
                                          path_state_rng_1D(kg, &rng_state, PRNG_VOLUME_SHADE_OFFSET));
      if (is_zero(flux)) {
        return;
      }
    }
#endif

    /* Nested dielectrics: absorption inside the object around the photon on the way here. */
    if (kernel_data.integrator.use_nested_dielectrics) {
      flux *= nested_transmittance(kg, state, isect.t - ray.tmin);
      if (is_zero(flux)) {
        return;
      }
    }

    ShaderData sd;
    shader_setup_from_ray(kg, &sd, &ray, &isect);

#ifdef __VOLUME__
    /* Boundary of an object with only a volume (fog, smoke): go straight through it. */
    if (sd.flag & SD_HAS_ONLY_VOLUME) {
      volume_stack_enter_exit<false>(kg, state, &sd);
      if (++transparent_bounce >= kernel_data.integrator.transparent_max_bounce) {
        return;
      }
      ray.tmin = intersection_t_offset(isect.t);
      ray.tmax = FLT_MAX;
      ray.self.object = sd.object;
      ray.self.prim = sd.prim;
      continue;
    }
#endif

    /* Nested dielectrics, the same way as camera paths (see integrate_surface()). */
    const int nest_priority = nested_priority(kg, &sd);
    if (nest_priority > 0) {
      float ior_outside;
      if (nested_surface_is_skipped(kg, state, &sd, nest_priority, &ior_outside)) {
        surface_shader_eval<node_feature_mask>(
            kg, state, &sd, nullptr, PATH_RAY_VISIBILITY_TRANSMIT, PATH_RAY_REFLECT);
        flux *= sd.nested_tint;
        nested_enter_exit(kg, state, &sd, nest_priority);
#ifdef __VOLUME__
        volume_stack_enter_exit<false>(kg, state, &sd);
#endif
        if (++transparent_bounce >= kernel_data.integrator.transparent_max_bounce) {
          return;
        }
        ray.tmin = intersection_t_offset(isect.t);
        ray.tmax = FLT_MAX;
        ray.self.object = sd.object;
        ray.self.prim = sd.prim;
        continue;
      }
      sd.nested_ior_outside = ior_outside;
    }

    if (!photon_shader_casts_caustics(kg, sd.shader)) {
      /* Landed on a receiver. Photons that came straight from the light are direct light, which
       * path tracing already handles. */
      if (caustic_bounces > 0) {
        photon_store(kg, sd.P, sd.wi, flux, inv_cell_size);
      }
      return;
    }

    /* Caustic Intensity of the first caustic-casting material the photon meets. */
    if (!intensity_applied) {
      intensity_applied = true;
      const float intensity = photon_shader_caustic_intensity(kg, sd.shader);
      if (!(intensity > 0.0f)) {
        return;
      }
      flux *= intensity;
      flux_start *= intensity;
    }

    /* New random numbers for this bounce. */
    rng_state.rng_offset += PRNG_BOUNCE_NUM;
    INTEGRATOR_STATE_WRITE(state, path, rng_offset) = rng_state.rng_offset;
    INTEGRATOR_STATE_WRITE(state, path, bounce) = caustic_bounces;

    /* Dispersion: same as camera paths, see integrate_surface(). */
    sd.wavelength = INTEGRATOR_STATE(state, path, wavelength);
    if (sd.wavelength == 0.0f && kernel_data_fetch(shaders, (sd.shader & SHADER_MASK)).use_dispersion)
    {
      sd.wavelength_candidate = ALBOS_WAVELENGTH_MIN +
                                (ALBOS_WAVELENGTH_MAX - ALBOS_WAVELENGTH_MIN) *
                                    path_state_rng_1D(kg, &rng_state, PRNG_SURFACE_WAVELENGTH);
    }

    surface_shader_eval<node_feature_mask>(
        kg, state, &sd, nullptr, PATH_RAY_VISIBILITY_TRANSMIT, PATH_RAY_REFLECT);
    if (!(sd.flag & SD_BSDF)) {
      return;
    }

    float3 rand_bsdf = path_state_rng_3D(kg, &rng_state, PRNG_SURFACE_BSDF);
    const ccl_private ShaderClosure *sc = surface_shader_bsdf_bssrdf_pick(&sd, &rand_bsdf);
    if (!CLOSURE_IS_BSDF(sc->type)) {
      return;
    }

    BsdfEval bsdf_eval ccl_optional_struct_init;
    float3 wo;
    float pdf = 0.0f;
    float2 sampled_roughness;
    float eta;
    float avg_roughness_squared = 0.0f;
    const int label = surface_shader_bsdf_sample_closure(kg,
                                                         &sd,
                                                         sc,
                                                         rand_bsdf,
                                                         &bsdf_eval,
                                                         &wo,
                                                         &pdf,
                                                         &sampled_roughness,
                                                         &eta,
                                                         avg_roughness_squared);
    if (pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
      return;
    }

    if ((label & LABEL_TRANSMIT) && !(label & LABEL_TRANSPARENT) &&
        sd.wavelength_pending > 0.0f && CLOSURE_IS_GLASS(sc->type))
    {
      INTEGRATOR_STATE_WRITE(state, path, wavelength) = sd.wavelength_pending;
    }

    flux *= bsdf_eval_sum(&bsdf_eval) / pdf;

    /* Smooth shading, bump and normal maps bend the normal away from the real surface, and
     * light going the photons' way then needs this correction to match camera paths (Veach
     * 1997, section 5.3). Without it, caustics through thin smooth-shaded glass came out a few
     * percent off. */
    if (!(label & LABEL_TRANSPARENT)) {
      const float3 wo_dir = normalize(wo);
      const float denom = fabsf(dot(sd.wi, sd.Ng)) * fabsf(dot(wo_dir, sc->N));
      if (!(denom > 1e-7f)) {
        return;
      }
      flux *= fabsf(dot(sd.wi, sc->N)) * fabsf(dot(wo_dir, sd.Ng)) / denom;
      if (is_zero(flux)) {
        return;
      }
    }

    /* Going through the surface: into or out of a nested dielectric. */
    if (nest_priority > 0 && (label & LABEL_TRANSMIT) && !(label & LABEL_TRANSPARENT)) {
      nested_enter_exit(kg, state, &sd, nest_priority);
    }

#ifdef __VOLUME__
    /* Going through the surface: into or out of its object's volume. */
    if (label & LABEL_TRANSMIT) {
      volume_stack_enter_exit<false>(kg, state, &sd);
    }
#endif

    /* Bounce limits, from the Light Paths settings. */
    if (label & LABEL_TRANSPARENT) {
      if (++transparent_bounce >= kernel_data.integrator.transparent_max_bounce) {
        return;
      }
      ray.tmin = intersection_t_offset(sd.ray_length);
    }
    else {
      if (++caustic_bounces > max_bounce) {
        return;
      }

      /* Russian roulette once the photon carries much less light than it started with. */
      if (caustic_bounces >= 3) {
        const float continue_probability = fminf(reduce_max(flux) / flux_start, 1.0f);
        if (continue_probability < 1.0f) {
          if (path_state_rng_1D(kg, &rng_state, PRNG_TERMINATE) >= continue_probability) {
            return;
          }
          flux /= continue_probability;
        }
      }

      const float3 D = normalize(wo);

      /* Going through a surface that touches another one, like the base of a vase standing on
       * a table: the next ray can start just past the table and miss it. Camera paths going the
       * other way always find it, so those lost photons made contact areas too dark. A tiny
       * probe across the exit point catches a receiver there. */
      if (label & LABEL_TRANSMIT) {
        const float probe_eps = 1e-5f * (reduce_max(fabs(sd.P)) + 1.0f);
        Ray probe ccl_optional_struct_init;
        probe.P = sd.P - D * probe_eps;
        probe.D = D;
        probe.tmin = 0.0f;
        probe.tmax = 2.0f * probe_eps;
        probe.time = ray.time;
        probe.dP = ray.dP;
        probe.dD = ray.dD;
        probe.self.object = sd.object;
        probe.self.prim = sd.prim;
        probe.self.light_object = OBJECT_NONE;
        probe.self.light_prim = PRIM_NONE;
        Intersection probe_isect ccl_optional_struct_init;
        if (scene_intersect(kg, &probe, PATH_RAY_VISIBILITY_TRANSMIT, &probe_isect)) {
          const int probe_shader = intersection_get_shader(kg, &probe_isect);
          if (!(kernel_data_fetch(shaders, probe_shader).flags & SD_HAS_ONLY_VOLUME) &&
              !photon_shader_casts_caustics(kg, probe_shader))
          {
            photon_store(kg, probe.P + D * probe_isect.t, -D, flux, inv_cell_size);
            return;
          }
        }
      }

      ray.P = integrate_surface_ray_offset(kg, &sd, sd.P, D);
      ray.D = D;
      ray.tmin = 0.0f;
    }
    ray.tmax = FLT_MAX;
    ray.self.object = sd.object;
    ray.self.prim = sd.prim;
  }
}

CCL_NAMESPACE_END
