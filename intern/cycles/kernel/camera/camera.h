/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/camera/projection.h"
#include "kernel/sample/mapping.h"
#include "kernel/util/colorspace.h"
#include "kernel/util/differential.h"
#include "kernel/util/lookup_table.h"

#ifdef WITH_OSL
#  include "kernel/osl/camera.h"
#endif

CCL_NAMESPACE_BEGIN

/* --------------------------------------------------------------------------
 * Albos bokeh
 *
 * The aperture sample is built in a fixed order, in units where the aperture's
 * circumradius is 1:
 *
 *   shape (blades, roundness) + spherical aberration  -> where the sample lands
 *   bokeh swirl -> ratio -> optical vignetting        -> reshaping, then the crop
 *
 * Optical vignetting is deliberately last: it crops the finished bokeh, so the
 * cut sides carry no rim brightening. All per-camera constants come
 * precomputed from Camera::update().
 * -------------------------------------------------------------------------- */

/* Spherical aberration, applied by moving the sample rather than weighting it.
 *
 * q is the normalized distance to the aperture outline (0 centre, 1 edge). A
 * uniform-area sample has u = q^2 uniformly distributed. Remapping q so its
 * distribution follows the SA brightness profile keeps every ray's weight at
 * exactly 1, so the effect adds no render noise (the OSL camera weighted the
 * sample instead, which is what made it noisy). The remap is monotonic, so the
 * stratification of the input sample is preserved.
 *
 *   Bright rim (power p > 1): profile q^(p-1)(p+1)/2. CDF in q is q^(p+1),
 *     so q' = u^(1/(p+1)) = q^(2/(p+1)) = q^sa_exponent.
 *   Dark rim (p < 1): profile (k+1)(1-q^2)^k. CDF in u is 1-(1-u)^(k+1),
 *     so u' = 1-(1-u)^(1/(k+1)) = 1-(1-u)^sa_soft.
 *
 * Strength mixes this profile with a flat disc. The uniform u is split in two:
 * samples with u below Strength are rescaled to [0, 1) and follow the SA
 * profile, the others are rescaled and stay flat. Each part is exactly
 * distributed, so the mix is too: no noise and no exposure change.
 *
 * Updates *q to the remapped value and returns the factor to scale the sample
 * by, q'/q. */
ccl_device_inline float camera_bokeh_sa_scale(ccl_constant KernelCamera *cam,
                                              ccl_private float *q)
{
  const float q0 = *q;
  if (q0 <= 0.0f || (cam->bokeh_sa_exponent >= 1.0f && cam->bokeh_sa_soft >= 1.0f)) {
    return 1.0f;
  }

  float u = q0 * q0;
  const float strength = cam->bokeh_sa_strength;
  if (strength < 1.0f) {
    if (u >= strength) {
      /* Flat disc part. */
      const float q1 = sqrtf((u - strength) / (1.0f - strength));
      *q = q1;
      return q1 / q0;
    }
    u /= strength;
  }

  float q1;
  if (cam->bokeh_sa_exponent < 1.0f) {
    q1 = powf(u, 0.5f * cam->bokeh_sa_exponent);
  }
  else {
    q1 = safe_sqrtf(1.0f - powf(1.0f - u, cam->bokeh_sa_soft));
  }

  *q = q1;
  return q1 / q0;
}

/* A point in the aperture shape (circumradius 1) with spherical aberration
 * applied. *q is the point's normalized distance to the outline and *w its
 * sample weight, which is 1 except for the rounded polygon. */
ccl_device float2 camera_bokeh_sample_shape(ccl_constant KernelCamera *cam,
                                            const float2 rand,
                                            ccl_private float *q,
                                            ccl_private float *w)
{
  const float blades = cam->blades;
  *w = 1.0f;

  if (blades == 0.0f) {
    /* Circle. */
    const float2 p = sample_uniform_disk(rand);
    *q = len(p);
    return p * camera_bokeh_sa_scale(cam, q);
  }

  if (cam->bokeh_rounded != 0.0f) {
    /* Reuleaux-rounded polygon: each flat side becomes an arc bulging outward.
     *
     * A uniform disc sample is pushed out to the rounded outline along its own
     * direction, so no sample is ever rejected (the OSL camera masked a circle,
     * wasting the corners). The density that produces is proportional to
     * 1/Rs^2, which the weight Rs^2 * pi / area undoes. Since the rounded shape
     * is close to a circle that weight only varies by a few percent, and its
     * mean is exactly 1, so exposure is unchanged by the shape. */
    const float2 p = sample_uniform_disk(rand);
    const float half_sector = M_PI_F / blades;
    const float phi = atan2f(p.y, p.x) - cam->bladesrotation;
    const float k = floorf(phi / (2.0f * half_sector) + 0.5f);
    const float phil = phi - k * 2.0f * half_sector;
    const float cl = cosf(phil);
    const float sl = sinf(phil);
    const float cc = cam->bokeh_cc;
    const float rho = cam->bokeh_rho;
    const float rs = cc * cl + safe_sqrtf(rho * rho - cc * cc * sl * sl);

    *w = rs * rs * cam->bokeh_inv_mean_rs2;
    *q = len(p);
    return p * (rs * camera_bokeh_sa_scale(cam, q));
  }

  /* Straight-sided polygon: same distribution as regular_polygon_sample().
   * In the local triangle frame the polygon edge is the line x = cos(pi/N),
   * so the normalized distance to it is simply p.x / cos(pi/N). */
  float u = rand.x;
  float v = rand.y;

  const float corner = floorf(u * blades);
  u = u * blades - corner;

  u = sqrtf(u);
  v = v * u;
  u = 1.0f - u;

  const float angle = M_PI_F / blades;
  const float cos_angle = cosf(angle);
  float2 p = make_float2((u + v) * cos_angle, (u - v) * sinf(angle));

  *q = p.x / cos_angle;
  p *= camera_bokeh_sa_scale(cam, q);

  const float rotation = cam->bladesrotation + corner * 2.0f * angle;
  const float cr = cosf(rotation);
  const float sr = sinf(rotation);

  return make_float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y);
}

/* Index i in [0, n) with cdf[i] <= u < cdf[i + 1], for a CDF of n + 1 entries
 * starting at offset in the bokeh_image array. */
ccl_device_inline int camera_bokeh_cdf_find(KernelGlobals kg,
                                            const int offset,
                                            const int n,
                                            const float u)
{
  int lo = 0;
  int hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (kernel_data_fetch(bokeh_image, offset + mid) <= u) {
      lo = mid;
    }
    else {
      hi = mid - 1;
    }
  }
  return lo;
}

/* Continuous position inside bin i of a CDF, so the input's stratification is
 * kept. */
ccl_device_inline float camera_bokeh_cdf_invert(KernelGlobals kg,
                                                const int offset,
                                                const int i,
                                                const float u)
{
  const float c0 = kernel_data_fetch(bokeh_image, offset + i);
  const float c1 = kernel_data_fetch(bokeh_image, offset + i + 1);
  const float t = (c1 > c0) ? (u - c0) / (c1 - c0) : 0.5f;
  return float(i) + clamp(t, 0.0f, 1.0f);
}

/* Bokeh image: a point on the aperture distributed like the image's
 * luminance, so dark areas cost no rays and the weight never varies in
 * brightness, only in tint. Tables built in Camera::update(). */
ccl_device float2 camera_bokeh_sample_image(KernelGlobals kg,
                                            ccl_constant KernelCamera *cam,
                                            const float2 rand,
                                            ccl_private Spectrum *weight)
{
  const int w = cam->bokeh_image_width;
  const int h = cam->bokeh_image_height;
  const float ux = min(rand.x, 1.0f - 1e-7f);
  const float uy = min(rand.y, 1.0f - 1e-7f);

  const int y = camera_bokeh_cdf_find(kg, 0, h, uy);
  const float fy = camera_bokeh_cdf_invert(kg, 0, y, uy);

  const int cond_offset = h + 1 + y * (w + 1);
  const int x = camera_bokeh_cdf_find(kg, cond_offset, w, ux);
  const float fx = camera_bokeh_cdf_invert(kg, cond_offset, x, ux);

  const int weight_offset = (h + 1) + h * (w + 1) + (y * w + x) * 3;
  *weight = rgb_to_spectrum(make_float3(kernel_data_fetch(bokeh_image, weight_offset + 0),
                                        kernel_data_fetch(bokeh_image, weight_offset + 1),
                                        kernel_data_fetch(bokeh_image, weight_offset + 2)));

  /* Image space [0, 1]^2, rows from the bottom, to aperture space, then the
   * aperture rotation. */
  const float2 p = make_float2((fx / float(w) * 2.0f - 1.0f) * cam->bokeh_image_half_x,
                               (fy / float(h) * 2.0f - 1.0f) * cam->bokeh_image_half_y);
  const float cr = cosf(cam->bladesrotation);
  const float sr = sinf(cam->bladesrotation);
  return make_float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y);
}

/* Full lens sample for the perspective camera: shape, weight, swirl, ratio and
 * finally optical vignetting. Pcamera is the pixel's camera-space direction,
 * which gives the position in the frame for the off-axis effects. Returns the
 * point on the aperture (circumradius 1) and writes the sample weight. */
ccl_device float2 camera_bokeh_sample_lens(KernelGlobals kg,
                                           ccl_constant KernelCamera *cam,
                                           const float2 rand,
                                           const float3 Pcamera,
                                           ccl_private Spectrum *weight)
{
  float2 p;
  Spectrum w;
  if (cam->bokeh_image_width > 0) {
    /* The image replaces the shape and spherical aberration. */
    p = camera_bokeh_sample_image(kg, cam, rand, &w);
  }
  else {
    float q;
    float w_shape;
    p = camera_bokeh_sample_shape(cam, rand, &q, &w_shape);
    w = make_spectrum(w_shape);
  }

  /* Off-axis geometry: direction away from the optical axis, and distance from
   * it normalized so the frame corner is 1. Measured from the axis rather than
   * the frame centre, so lens shift behaves like a real shift lens. */
  const bool use_vignetting = cam->bokeh_vig_strength > 0.0f || cam->bokeh_vig_radius < 0.999f;
  float2 outward = zero_float2();
  float off_axis = 0.0f;
  if (use_vignetting || cam->bokeh_swirl > 0.0f) {
    const float2 t = make_float2(Pcamera.x, Pcamera.y) / Pcamera.z;
    const float rt = len(t);
    if (rt > 1e-9f) {
      outward = t / rt;
      off_axis = rt * cam->bokeh_inv_half_diag;
    }
  }

  /* Bokeh Swirl: the pupil foreshortens along the radial direction, so the
   * bokeh stretches tangentially and deforms instead of being cut. */
  if (cam->bokeh_swirl > 0.0f && off_axis > 0.0f) {
    const float fore = clamp(cam->bokeh_swirl * off_axis * 0.5f, 0.0f, 0.9f);
    p = p - outward * (fore * dot(p, outward));
  }

  /* Ratio, split across both axes. */
  p.x *= cam->bokeh_ratio_x;
  p.y *= cam->bokeh_ratio_y;

  /* Optical vignetting: one barrel opening sliding inward off-axis, cropping
   * the outward side of the finished bokeh. Applied last on purpose. */
  if (use_vignetting) {
    const float radius = cam->bokeh_vig_radius;
    const float d = min(cam->bokeh_vig_strength * off_axis, radius + 1.0f);
    if (len(p + outward * d) > radius) {
      w = zero_spectrum();
    }
    else {
      w *= cam->bokeh_vig_gain;
    }
  }

  *weight = w;
  return p;
}

/* Perspective Camera */

/* Lens sample without the per-pixel effects or weights, for cameras that have
 * no meaningful frame position (orthographic, panorama) and for the OSL
 * cam:aperture_position attribute. Shape, spherical aberration and ratio. */
ccl_device float2 camera_sample_aperture(ccl_constant KernelCamera *cam, const float2 rand)
{
  float q;
  float w;
  float2 bokeh = camera_bokeh_sample_shape(cam, rand, &q, &w);

  bokeh.x *= cam->bokeh_ratio_x;
  bokeh.y *= cam->bokeh_ratio_y;

  return bokeh;
}

ccl_device Spectrum camera_sample_perspective(KernelGlobals kg,
                                              const float2 raster_xy,
                                              const float2 rand_lens,
                                              ccl_private Ray *ray)
{
  /* create ray form raster position */
  const ProjectionTransform rastertocamera = kernel_data.cam.rastertocamera;
  const float3 raster = make_float3(raster_xy);
  float3 Pcamera = transform_perspective(&rastertocamera, raster);

  if (kernel_data.cam.have_perspective_motion) {
    /* TODO(sergey): Currently we interpolate projected coordinate which
     * gives nice looking result and which is simple, but is in fact a bit
     * different comparing to constructing projective matrix from an
     * interpolated field of view.
     */
    if (ray->time < 0.5f) {
      const ProjectionTransform rastertocamera_pre = kernel_data.cam.perspective_pre;
      const float3 Pcamera_pre = transform_perspective(&rastertocamera_pre, raster);
      Pcamera = interp(Pcamera_pre, Pcamera, ray->time * 2.0f);
    }
    else {
      const ProjectionTransform rastertocamera_post = kernel_data.cam.perspective_post;
      const float3 Pcamera_post = transform_perspective(&rastertocamera_post, raster);
      Pcamera = interp(Pcamera, Pcamera_post, (ray->time - 0.5f) * 2.0f);
    }
  }

  float3 P = zero_float3();
  float3 D = Pcamera;
  Spectrum weight = one_spectrum();

  /* modify ray for depth of field */
  const float aperturesize = kernel_data.cam.aperturesize;

  if (aperturesize > 0.0f) {
    /* sample point on aperture, with the Albos bokeh weight */
    const float2 lens_uv = camera_bokeh_sample_lens(
                               kg, &kernel_data.cam, rand_lens, Pcamera, &weight) *
                           aperturesize;

    /* compute point on plane of focus */
    const float ft = kernel_data.cam.focaldistance / D.z;
    const float3 Pfocus = D * ft;

    /* update ray for effect of lens */
    P = make_float3(lens_uv);
    D = normalize(Pfocus - P);
  }

  /* transform ray from camera to world */
  Transform cameratoworld = kernel_data.cam.cameratoworld;

  if (kernel_data.cam.num_motion_steps) {
    transform_motion_array_interpolate(&cameratoworld,
                                       kernel_data_array(camera_motion),
                                       kernel_data.cam.num_motion_steps,
                                       ray->time);
  }

  P = transform_point(&cameratoworld, P);
  D = normalize(transform_direction(&cameratoworld, D));

  const bool use_stereo = kernel_data.cam.interocular_offset != 0.0f;
  if (!use_stereo) {
    /* No stereo */
    ray->P = P;
    ray->D = D;

#ifdef __RAY_DIFFERENTIALS__
    const float3 Dcenter = transform_direction(&cameratoworld, Pcamera);
    const float3 Dcenter_normalized = normalize(Dcenter);

    /* TODO: can this be optimized to give compact differentials directly? */
    ray->dP = differential_zero_compact();
    differential3 dD;
    dD.dx = normalize(Dcenter + make_float3(kernel_data.cam.dx)) - Dcenter_normalized;
    dD.dy = normalize(Dcenter + make_float3(kernel_data.cam.dy)) - Dcenter_normalized;
    ray->dD = differential_make_compact(dD) * kernel_data.cam.differential_scale;
#endif
  }
  else {
    /* Spherical stereo */
    spherical_stereo_transform(&kernel_data.cam, &P, &D);
    ray->P = P;
    ray->D = D;

#ifdef __RAY_DIFFERENTIALS__
    /* Ray differentials, computed from scratch using the raster coordinates
     * because we don't want to be affected by depth of field. We compute
     * ray origin and direction for the center and two neighboring pixels
     * and simply take their differences. */
    const float3 Pnostereo = transform_point(&cameratoworld, zero_float3());

    float3 Pcenter = Pnostereo;
    float3 Dcenter = Pcamera;
    Dcenter = normalize(transform_direction(&cameratoworld, Dcenter));
    spherical_stereo_transform(&kernel_data.cam, &Pcenter, &Dcenter);

    float3 Px = Pnostereo;
    float3 Dx = transform_perspective(&rastertocamera,
                                      make_float3(raster.x + 1.0f, raster.y, 0.0f));
    Dx = normalize(transform_direction(&cameratoworld, Dx));
    spherical_stereo_transform(&kernel_data.cam, &Px, &Dx);

    differential3 dP;
    differential3 dD;

    dP.dx = Px - Pcenter;
    dD.dx = Dx - Dcenter;

    float3 Py = Pnostereo;
    float3 Dy = transform_perspective(&rastertocamera,
                                      make_float3(raster.x, raster.y + 1.0f, 0.0f));
    Dy = normalize(transform_direction(&cameratoworld, Dy));
    spherical_stereo_transform(&kernel_data.cam, &Py, &Dy);

    dP.dy = Py - Pcenter;
    dD.dy = Dy - Dcenter;
    ray->dD = differential_make_compact(dD) * kernel_data.cam.differential_scale;
    ray->dP = differential_make_compact(dP) * kernel_data.cam.differential_scale;
#endif
  }

  /* clipping */
  const float z_inv = 1.0f / normalize(Pcamera).z;
  const float nearclip = kernel_data.cam.nearclip * z_inv;
  ray->P += nearclip * ray->D;
  ray->dP += nearclip * ray->dD;
  ray->tmin = 0.0f;
  ray->tmax = kernel_data.cam.cliplength * z_inv;

  return weight;
}

/* Orthographic Camera */
ccl_device Spectrum camera_sample_orthographic(KernelGlobals kg,
                                               const float2 raster_xy,
                                               const float2 rand_lens,
                                               ccl_private Ray *ray)
{
  /* create ray form raster position */
  const ProjectionTransform rastertocamera = kernel_data.cam.rastertocamera;
  const float3 Pcamera = transform_perspective(&rastertocamera, make_float3(raster_xy));

  float3 P;
  float3 D = make_float3(0.0f, 0.0f, 1.0f);
  Spectrum weight = one_spectrum();

  /* modify ray for depth of field */
  const float aperturesize = kernel_data.cam.aperturesize;

  if (aperturesize > 0.0f) {
    /* sample point on aperture */
    float2 aperture_uv;
    if (kernel_data.cam.bokeh_image_width > 0) {
      aperture_uv = camera_bokeh_sample_image(kg, &kernel_data.cam, rand_lens, &weight);
      aperture_uv.x *= kernel_data.cam.bokeh_ratio_x;
      aperture_uv.y *= kernel_data.cam.bokeh_ratio_y;
    }
    else {
      aperture_uv = camera_sample_aperture(&kernel_data.cam, rand_lens);
    }
    const float2 lens_uv = aperture_uv * aperturesize;

    /* compute point on plane of focus */
    const float3 Pfocus = D * kernel_data.cam.focaldistance;

    /* Update ray for effect of lens */
    const float3 lens_uvw = make_float3(lens_uv);

    D = normalize(Pfocus - lens_uvw);
    /* Compute position the ray will be if it traveled until it intersected the near clip plane.
     * This allows for correct DOF while allowing near clipping. */
    P = Pcamera + lens_uvw + (D * (kernel_data.cam.nearclip / D.z));
  }
  else {
    P = Pcamera + make_float3(0.0f, 0.0f, kernel_data.cam.nearclip);
  }
  /* transform ray from camera to world */
  Transform cameratoworld = kernel_data.cam.cameratoworld;

  if (kernel_data.cam.num_motion_steps) {
    transform_motion_array_interpolate(&cameratoworld,
                                       kernel_data_array(camera_motion),
                                       kernel_data.cam.num_motion_steps,
                                       ray->time);
  }

  ray->P = transform_point(&cameratoworld, P);
  ray->D = normalize(transform_direction(&cameratoworld, D));

#ifdef __RAY_DIFFERENTIALS__
  /* ray differential */
  differential3 dP;
  dP.dx = make_float3(kernel_data.cam.dx);
  dP.dy = make_float3(kernel_data.cam.dy);

  ray->dP = differential_make_compact(dP) * kernel_data.cam.differential_scale;
  ray->dD = differential_zero_compact();
#endif

  /* clipping */
  ray->tmin = 0.0f;
  ray->tmax = kernel_data.cam.cliplength;

  return weight;
}

/* Custom Camera */

ccl_device_inline void camera_sample_to_ray(ccl_constant KernelCamera *cam,
                                            const ccl_global DecomposedTransform *cam_motion,
                                            float3 P,
                                            float3 D,
#ifdef __RAY_DIFFERENTIALS__
                                            float3 Pcenter,
                                            float3 Dcenter,
                                            float3 Px,
                                            float3 Dx,
                                            float3 Py,
                                            float3 Dy,
#endif
                                            ccl_private Ray *ray)
{
  /* Transform the ray from camera to world. */
  Transform cameratoworld = cam->cameratoworld;

  if (cam->num_motion_steps) {
    transform_motion_array_interpolate(
        &cameratoworld, cam_motion, cam->num_motion_steps, ray->time);
  }

  /* Stereo transform */
  const bool use_stereo = cam->interocular_offset != 0.0f;
  if (use_stereo) {
    spherical_stereo_transform(cam, &P, &D);
  }

  P = transform_point(&cameratoworld, P);
  D = normalize(transform_direction(&cameratoworld, D));

  ray->P = P;
  ray->D = D;

#ifdef __RAY_DIFFERENTIALS__
  if (use_stereo) {
    spherical_stereo_transform(cam, &Pcenter, &Dcenter);
    spherical_stereo_transform(cam, &Px, &Dx);
    spherical_stereo_transform(cam, &Py, &Dy);

    differential3 dP;
    Pcenter = transform_point(&cameratoworld, Pcenter);
    dP.dx = transform_point(&cameratoworld, Px) - Pcenter;
    dP.dy = transform_point(&cameratoworld, Py) - Pcenter;
    ray->dP = differential_make_compact(dP) * cam->differential_scale;
  }
  else {
    ray->dP = differential_zero_compact();
  }

  differential3 dD;
  Dcenter = normalize(transform_direction(&cameratoworld, Dcenter));
  dD.dx = normalize(transform_direction(&cameratoworld, Dx)) - Dcenter;
  dD.dy = normalize(transform_direction(&cameratoworld, Dy)) - Dcenter;
  ray->dD = differential_make_compact(dD) * cam->differential_scale;
#endif

  /* clipping */
  const float nearclip = cam->nearclip;
  ray->P += nearclip * ray->D;
  ray->dP += nearclip * ray->dD;
  ray->tmin = 0.0f;
  ray->tmax = cam->cliplength;
}

ccl_device_inline Spectrum camera_sample_custom(KernelGlobals kg,
                                                ccl_constant KernelCamera *cam,
                                                const ccl_global DecomposedTransform *cam_motion,
                                                const float2 raster,
                                                const float2 rand_lens,
                                                ccl_private Ray *ray,
                                                ccl_private int &r_cache_miss)
{
#ifdef WITH_OSL
  /* Transform raster position to camera space. */
  const ProjectionTransform rastertocamera = cam->rastertocamera;
  float3 sensor = transform_perspective(&rastertocamera, make_float3(raster.x, raster.y, 0.0f));
  float3 dSdx = transform_perspective_direction(&rastertocamera, make_float3(1.0f, 0.0f, 0.0f));
  float3 dSdy = transform_perspective_direction(&rastertocamera, make_float3(0.0f, 1.0f, 0.0f));

  ShaderDataTinyStorage sd_storage = {};
  ccl_private ShaderData *sd = AS_SHADER_DATA(&sd_storage);
  sd->object = OBJECT_NONE;
  sd->prim = PRIM_NONE;
  sd->shader = SHADER_NONE;
  sd->type = PRIMITIVE_NONE;
  sd->flag = 0;

  /* Execute OSL shader to sample position, direction and transmission. */
  packed_float3 P, dPdx, dPdy, D, dDdx, dDdy, throughput;
  r_cache_miss = false;
  throughput = osl_eval_camera(
      kg, sd, sensor, dSdx, dSdy, rand_lens, P, dPdx, dPdy, D, dDdx, dDdy);
  if (sd->flag & SD_CACHE_MISS) {
    r_cache_miss = true;
    return zero_spectrum();
  }
  /* Zero throughput indicates failed sampling. */
  if (is_zero(throughput)) {
    return zero_spectrum();
  }

  camera_sample_to_ray(cam,
                       cam_motion,
                       P,
                       D,
#  ifdef __RAY_DIFFERENTIALS__
                       P,
                       D,
                       P + dPdx,
                       D + dDdx,
                       P + dPdy,
                       D + dDdy,
#  endif
                       ray);

  return throughput;
#else
  (void)kg;
  (void)cam;
  (void)cam_motion;
  (void)raster;
  (void)rand_lens;
  (void)ray;
  (void)r_cache_miss;
  return zero_spectrum();
#endif
}

/* Panorama Camera */

ccl_device_inline float3 camera_panorama_direction(ccl_constant KernelCamera *cam,
                                                   const float x,
                                                   const float y)
{
  const ProjectionTransform rastertocamera = cam->rastertocamera;
  const float3 Pcamera = transform_perspective(&rastertocamera, make_float3(x, y, 0.0f));
  return panorama_to_direction(cam, Pcamera.x, Pcamera.y);
}

ccl_device_inline Spectrum camera_sample_panorama(ccl_constant KernelCamera *cam,
                                                  const ccl_global DecomposedTransform *cam_motion,
                                                  const float2 raster,
                                                  const float2 rand_lens,
                                                  ccl_private Ray *ray)
{
  /* Create ray from raster position. */
  float3 P = zero_float3();
  float3 D = camera_panorama_direction(cam, raster.x, raster.y);

#ifdef __RAY_DIFFERENTIALS__
  /* Ray differentials, computed from scratch using the raster coordinates
   * because we don't want to be affected by depth of field. We compute
   * ray origin and direction for the center and two neighboring pixels
   * and simply take their differences. */
  float3 Dcenter = D;
  float3 Dx = camera_panorama_direction(cam, raster.x + 1.0f, raster.y);
  float3 Dy = camera_panorama_direction(cam, raster.x, raster.y + 1.0f);
#endif

  /* Here, zero indicates failed sampling, e.g. when the raster position is outside
   * the fisheye lens. */
  if (is_zero(D)) {
    return zero_spectrum();
  }

  /* Perform depth-of-field sampling. */
  const float aperturesize = cam->aperturesize;

  if (aperturesize > 0.0f) {
    /* Sample a point on the aperture. */
    const float2 lens_uv = camera_sample_aperture(cam, rand_lens) * aperturesize;

    /* Compute the intersection of the original ray with the focal plane. */
    const float3 Dfocus = normalize(D);
    const float3 Pfocus = Dfocus * cam->focaldistance;

    /* Calculate orthonormal coordinate system perpendicular to Dfocus. */
    const float3 U = normalize(make_float3(1.0f, 0.0f, 0.0f) - Dfocus.x * Dfocus);
    const float3 V = normalize(cross(Dfocus, U));

    /* Compute new ray by shifting its origin (to account for aperture position) and
     * setting its direction to meet the original ray at the focal plane. */
    P = U * lens_uv.x + V * lens_uv.y;
    D = normalize(Pfocus - P);
  }

  camera_sample_to_ray(cam,
                       cam_motion,
                       P,
                       D,
#ifdef __RAY_DIFFERENTIALS__
                       zero_float3(),
                       Dcenter,
                       zero_float3(),
                       Dx,
                       zero_float3(),
                       Dy,
#endif
                       ray);

  return one_spectrum();
}

/* Common */

/* Generates an outgoing camera ray for the given raster position and random inputs.
 * Returns camera sensitivity (used to initialize path throughput). */
ccl_device_inline Spectrum camera_sample(KernelGlobals kg,
                                         const int x,
                                         const int y,
                                         const float2 filter_uv,
                                         const float time,
                                         const float2 lens_uv,
                                         ccl_private Ray *ray,
                                         ccl_private int &r_cache_miss)
{
  float2 raster = make_float2(x, y);

  /* pixel filter */
  if (kernel_data.integrator.pixel_jitter.x == FLT_MAX) {
    const int filter_table_offset = kernel_data.tables.filter_table_offset;
    raster.x += lookup_table_read(kg, filter_uv.x, filter_table_offset, FILTER_TABLE_SIZE);
    raster.y += lookup_table_read(kg, filter_uv.y, filter_table_offset, FILTER_TABLE_SIZE);
  }
  else {
    raster += -kernel_data.integrator.pixel_jitter;
  }

  /* motion blur */
  if (kernel_data.cam.shuttertime == -1.0f) {
    ray->time = 0.5f;
  }
  else {
    /* TODO(sergey): Such lookup is unneeded when there's rolling shutter
     * effect in use but rolling shutter duration is set to 0.0.
     */
    const int shutter_table_offset = kernel_data.cam.shutter_table_offset;
    ray->time = lookup_table_read(kg, time, shutter_table_offset, SHUTTER_TABLE_SIZE);
    /* TODO(sergey): Currently single rolling shutter effect type only
     * where scan-lines are acquired from top to bottom and whole scan-line
     * is acquired at once (no delay in acquisition happens between pixels
     * of single scan-line).
     *
     * Might want to support more models in the future.
     */
    if (kernel_data.cam.rolling_shutter_type) {
      /* Time corresponding to a fully rolling shutter only effect:
       * top of the frame is time 0.0, bottom of the frame is time 1.0.
       */
      const float time = 1.0f - (float)y / kernel_data.cam.height;
      const float duration = kernel_data.cam.rolling_shutter_duration;
      if (duration != 0.0f) {
        /* This isn't fully physical correct, but lets us to have simple
         * controls in the interface. The idea here is basically sort of
         * linear interpolation between how much rolling shutter effect
         * exist on the frame and how much of it is a motion blur effect.
         */
        ray->time = (ray->time - 0.5f) * duration;
        ray->time += (time - 0.5f) * (1.0f - duration) + 0.5f;
      }
      else {
        ray->time = time;
      }
    }
  }

  /* sample */
  r_cache_miss = false;
  if (kernel_data.cam.type == CAMERA_PERSPECTIVE) {
    return camera_sample_perspective(kg, raster, lens_uv, ray);
  }
  if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    return camera_sample_orthographic(kg, raster, lens_uv, ray);
  }
  if (kernel_data.cam.type == CAMERA_PANORAMA) {
    const ccl_global DecomposedTransform *cam_motion = kernel_data_array(camera_motion);
    return camera_sample_panorama(&kernel_data.cam, cam_motion, raster, lens_uv, ray);
  }
  if (kernel_data.cam.type == CAMERA_CUSTOM) {
    const ccl_global DecomposedTransform *cam_motion = kernel_data_array(camera_motion);
    return camera_sample_custom(
        kg, &kernel_data.cam, cam_motion, raster, lens_uv, ray, r_cache_miss);
  }
  kernel_assert(false);
  return zero_spectrum();
}

/* Utilities */

ccl_device_inline float3 camera_position(KernelGlobals kg)
{
  const Transform cameratoworld = kernel_data.cam.cameratoworld;
  return make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);
}

ccl_device_inline float camera_distance(KernelGlobals kg, const float3 P)
{
  const Transform cameratoworld = kernel_data.cam.cameratoworld;
  const float3 camP = make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);

  if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    const float3 camD = make_float3(cameratoworld.x.z, cameratoworld.y.z, cameratoworld.z.z);
    return fabsf(dot((P - camP), camD));
  }
  return len(P - camP);
}

ccl_device_inline float camera_z_depth(KernelGlobals kg, const float3 P)
{
  if (kernel_data.cam.type == CAMERA_PERSPECTIVE || kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    const Transform worldtocamera = kernel_data.cam.worldtocamera;
    return transform_point(&worldtocamera, P).z;
  }
  const Transform cameratoworld = kernel_data.cam.cameratoworld;
  const float3 camP = make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);
  return len(P - camP);
}

ccl_device_inline float3 camera_direction_from_point(KernelGlobals kg, const float3 P)
{
  const Transform cameratoworld = kernel_data.cam.cameratoworld;

  if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    const float3 camD = make_float3(cameratoworld.x.z, cameratoworld.y.z, cameratoworld.z.z);
    return -camD;
  }
  const float3 camP = make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);
  return normalize(camP - P);
}

ccl_device_inline float3 camera_world_to_ndc(KernelGlobals kg,
                                             ccl_private ShaderData *sd,
                                             float3 P)
{
  if (kernel_data.cam.type == CAMERA_PERSPECTIVE || kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    /* perspective / ortho */
    if (sd->object == PRIM_NONE && kernel_data.cam.type == CAMERA_PERSPECTIVE) {
      P += camera_position(kg);
    }

    const ProjectionTransform tfm = kernel_data.cam.worldtondc;
    return transform_perspective(&tfm, P);
  }
  /* panorama or custom */
  const Transform tfm = kernel_data.cam.worldtocamera;

  if (sd->object != OBJECT_NONE) {
    P = normalize(transform_point(&tfm, P));
  }
  else {
    P = normalize(transform_direction(&tfm, P));
  }

  if (kernel_data.cam.type == CAMERA_PANORAMA) {
    return make_float3(direction_to_panorama(&kernel_data.cam, P));
  }
  /* TODO: Fall back to camera coordinates until we have inverse mappings for custom cameras. */
  return P;
}

/* Motion vector for motion pass */

ccl_device_forceinline float4 camera_motion_vector_direction(KernelGlobals kg, const float3 D)
{
  Transform tfm;
  float3 motion_center;
  float3 motion_pre;
  float3 motion_post;

  /* Camera motion, for perspective/orthographic motion.pre/post will be a
   * world-to-raster matrix, for panorama it's world-to-camera, for custom
   * we fall back to the world position until we have inverse mapping for it */
  if (kernel_data.cam.type == CAMERA_CUSTOM) {
    /* TODO: Custom cameras don't have inverse mappings yet, so we fall back to
     * camera-space vectors here for now. */
    tfm = kernel_data.cam.worldtocamera;
    motion_center = normalize(transform_direction(&tfm, D));

    tfm = kernel_data.cam.motion_pass_pre;
    motion_pre = normalize(transform_direction(&tfm, D));

    tfm = kernel_data.cam.motion_pass_post;
    motion_post = normalize(transform_direction(&tfm, D));
  }
  else if (kernel_data.cam.type != CAMERA_PANORAMA) {
    /* Perspective and orthographics camera use the world-to-raster matrix. */
    ProjectionTransform projection = kernel_data.cam.worldtoraster;
    motion_center = transform_perspective_direction(&projection, D);

    projection = kernel_data.cam.perspective_pre;
    motion_pre = transform_perspective_direction(&projection, D);

    projection = kernel_data.cam.perspective_post;
    motion_post = transform_perspective_direction(&projection, D);
  }
  else {
    /* Panorama cameras have their own inverse mappings. */
    tfm = kernel_data.cam.worldtocamera;
    motion_center = normalize(transform_direction(&tfm, D));
    motion_center = make_float3(direction_to_panorama(&kernel_data.cam, motion_center));
    motion_center.x *= kernel_data.cam.width;
    motion_center.y *= kernel_data.cam.height;

    tfm = kernel_data.cam.motion_pass_pre;
    motion_pre = normalize(transform_direction(&tfm, D));
    motion_pre = make_float3(direction_to_panorama(&kernel_data.cam, motion_pre));
    motion_pre.x *= kernel_data.cam.width;
    motion_pre.y *= kernel_data.cam.height;

    tfm = kernel_data.cam.motion_pass_post;
    motion_post = normalize(transform_direction(&tfm, D));
    motion_post = make_float3(direction_to_panorama(&kernel_data.cam, motion_post));
    motion_post.x *= kernel_data.cam.width;
    motion_post.y *= kernel_data.cam.height;
  }

  motion_pre = motion_pre - motion_center;
  motion_post = motion_center - motion_post;

  return make_float4(motion_pre.x, motion_pre.y, motion_post.x, motion_post.y);
}

CCL_NAMESPACE_END
