/* SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Adapted code from Open Shading Language. */

#pragma once

#include "kernel/tables.h"
#include "kernel/types.h"

#include "kernel/util/colorspace.h"
#include "kernel/util/lookup_table.h"

#include "util/color.h"
#include "util/math_fast.h"
#include "util/types_spectrum.h"

CCL_NAMESPACE_BEGIN

struct FresnelThinFilm {
  float thickness;
  float ior;
};

template<typename T> struct complex {
  T re;
  T im;

  ccl_device_inline_method complex<T> operator*=(ccl_private const complex<T> &other)
  {
    const T im = this->re * other.im + this->im * other.re;
    this->re = this->re * other.re - this->im * other.im;
    this->im = im;
    return *this;
  }

  ccl_device_inline_method complex<T> operator*(ccl_private const float &other)
  {
    return complex<T>{this->re * other, this->im * other};
  }
};

/* Compute fresnel reflectance for perpendicular (aka S-) and parallel (aka P-) polarized light.
 * If requested by the caller, r_cos_phi is set to the cosine of the phase shift on reflection.
 * Also returns the dot product of the refracted ray and the normal as `cos_theta_t`, as it is
 * used when computing the direction of the refracted ray. */
ccl_device float2 fresnel_dielectric_polarized(float cos_theta_i,
                                               const float eta,
                                               ccl_private float *r_cos_theta_t,
                                               ccl_private float2 *r_cos_phi)
{
  kernel_assert(!isnan_safe(cos_theta_i));

  /* Using Snell's law, calculate the squared cosine of the angle between the surface normal and
   * the transmitted ray. */
  const float eta_cos_theta_t_sq = sqr(eta) - (1.0f - sqr(cos_theta_i));
  if (eta_cos_theta_t_sq <= 0) {
    /* Total internal reflection. */
    if (r_cos_phi) {
      /* The following code would compute the proper phase shift on TIR.
       * However, for the current users of this computation,
       * this doesn't actually affect the result, so don't bother with the computation for now.
       *
       * `const float fac = sqrtf(1.0f - sqr(cosThetaI) - sqr(eta));`
       * `r_phi->x = -2.0f * atanf(fac / cosThetaI);`
       * `r_phi->y = -2.0f * atanf(fac / (cosThetaI * sqr(eta)));`
       */
      *r_cos_phi = one_float2();
    }
    return one_float2();
  }

  cos_theta_i = fabsf(cos_theta_i);
  /* Relative to the surface normal. */
  const float cos_theta_t = -safe_sqrtf(eta_cos_theta_t_sq) / eta;

  if (r_cos_theta_t) {
    *r_cos_theta_t = cos_theta_t;
  }

  /* Amplitudes of reflected waves. */
  const float r_s = (cos_theta_i + eta * cos_theta_t) / (cos_theta_i - eta * cos_theta_t);
  const float r_p = (cos_theta_t + eta * cos_theta_i) / (eta * cos_theta_i - cos_theta_t);

  if (r_cos_phi) {
    *r_cos_phi = make_float2(2 * (r_s >= 0.0f) - 1, 2 * (r_p >= 0.0f) - 1);
  }

  /* Return squared amplitude to get the fraction of reflected energy. */
  return make_float2(sqr(r_s), sqr(r_p));
}

/* Compute fresnel reflectance for unpolarized light. */
ccl_device_forceinline float fresnel_dielectric(const float cos_theta_i,
                                                const float eta,
                                                ccl_private float *r_cos_theta_t)
{
  return average(fresnel_dielectric_polarized(cos_theta_i, eta, r_cos_theta_t, nullptr));
}

/* Refract the incident ray, given the cosine of the refraction angle and the relative refractive
 * index of the incoming medium w.r.t. the outgoing medium. */
ccl_device_inline float3 refract_angle(const float3 incident,
                                       const float3 normal,
                                       const float cos_theta_t,
                                       const float inv_eta)
{
  return (inv_eta * dot(normal, incident) + cos_theta_t) * normal - inv_eta * incident;
}

ccl_device float fresnel_dielectric_cos(const float cosi, const float eta)
{
  // compute fresnel reflectance without explicitly computing
  // the refracted direction
  const float c = fabsf(cosi);
  float g = eta * eta - 1 + c * c;
  if (g > 0) {
    g = sqrtf(g);
    const float A = (g - c) / (g + c);
    const float B = (c * (g + c) - 1) / (c * (g - c) + 1);
    return 0.5f * A * A * (1 + B * B);
  }
  return 1.0f;  // TIR(no refracted component)
}

/* Approximates the average single-scattering Fresnel for a given IOR.
 * This is defined as the integral over 0...1 of 2*cosI * F(cosI, eta) d_cosI, with F being
 * the real dielectric Fresnel.
 * The implementation here uses a numerical fit from "Revisiting Physically Based Shading
 * at Imageworks" by Christopher Kulla and Alejandro Conty. */
ccl_device_inline float fresnel_dielectric_Fss(const float eta)
{
  if (eta < 1.0f) {
    return 0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
  }
  return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}

/* Computes the average single-scattering Fresnel for the F82 metallic model. */
ccl_device_inline Spectrum fresnel_f82_Fss(const Spectrum F0, const Spectrum B)
{
  return mix(F0, one_spectrum(), 1.0f / 21.0f) - B * (1.0f / 126.0f);
}

/* Precompute the B term for the F82 metallic model, given a tint factor. */
ccl_device_inline Spectrum fresnel_f82tint_B(const Spectrum F0, const Spectrum tint)
{
  /* In the classic F82 model, the F82 input directly determines the value of the Fresnel
   * model at ~82°, similar to F0 and F90.
   * With F82-Tint, on the other hand, the value at 82° is the value of the classic Schlick
   * model multiplied by the tint input.
   * Therefore, the factor follows by setting F82Tint(cosI) = FSchlick(cosI) - b*cosI*(1-cosI)^6
   * and F82Tint(acos(1/7)) = FSchlick(acos(1/7)) * f82_tint and solving for b. */
  const float f = 6.0f / 7.0f;
  const float f5 = sqr(sqr(f)) * f;
  const Spectrum F_schlick = mix(F0, one_spectrum(), f5);
  return F_schlick * (7.0f / (f5 * f)) * (one_spectrum() - tint);
}

/* Precompute the B term for the F82 metallic model, given the F82 value. */
ccl_device_inline Spectrum fresnel_f82_B(const Spectrum F0, const Spectrum F82)
{
  const float f = 6.0f / 7.0f;
  const float f5 = sqr(sqr(f)) * f;
  const Spectrum F_schlick = mix(F0, one_spectrum(), f5);
  return (7.0f / (f5 * f)) * (F_schlick - F82);
}

ccl_device_inline float fresnel_f82_B(const float F0, const float F82)
{
  const float f = 6.0f / 7.0f;
  const float f5 = sqr(sqr(f)) * f;
  const float F_schlick = mix(F0, 1.0f, f5);
  return (7.0f / (f5 * f)) * (F_schlick - F82);
}

/* Evaluate the F82 metallic model for the given parameters. */
ccl_device_inline Spectrum fresnel_f82(const float cosi, const Spectrum F0, const Spectrum B)
{
  const float s = saturatef(1.0f - cosi);
  const float s5 = sqr(sqr(s)) * s;
  const Spectrum F_schlick = mix(F0, one_spectrum(), s5);
  return saturate(F_schlick - B * cosi * s5 * s);
}

ccl_device_inline float fresnel_f82(const float cosi, const float F0, const float B)
{
  const float s = saturatef(1.0f - cosi);
  const float s5 = sqr(sqr(s)) * s;
  const float F_schlick = mix(F0, 1.0f, s5);
  return clamp(F_schlick - B * cosi * s5 * s, 0.0f, 1.0f);
}

/* Evaluates the Fresnel equations at a dielectric-conductor interface, calculating reflectances
 * and phase shifts due to reflection if requested. The phase shifts phi_s and phi_p are returned
 * as phasor_s = exp(i * phi_s) and phasor_p = exp(i * phi_p).
 * This code is based on equations from section 14.4.1 of Principles of Optics 7th ed. by Born and
 * Wolf, but uses `n + ik` instead of `n(1 + ik)` for IOR. The phase shifts are calculated so that
 * phi_p = phi_s at 90 degree incidence to match fresnel_dielectric_polarized. */
ccl_device_forceinline void fresnel_conductor_polarized(
    const float cosi,
    const float ambient_ior,
    const complex<float> conductor_ior,
    const float F82,
    ccl_private float &r_R_s,
    ccl_private float &r_R_p,
    ccl_private complex<float> *r_phasor_s = nullptr,
    ccl_private complex<float> *r_phasor_p = nullptr)
{
  const float eta1 = ambient_ior;
  const float eta2 = conductor_ior.re;
  const float k2 = conductor_ior.im;

  const float eta1_sq = sqr(eta1);
  const float eta2_sq = sqr(eta2);
  const float k2_sq = sqr(k2);
  const float two_eta2_k2 = 2.0f * eta2 * k2;

  const float t1 = eta2_sq - k2_sq - eta1_sq * (1.0f - sqr(cosi));
  const float t2 = sqrt(sqr(t1) + sqr(two_eta2_k2));

  const float u_sq = max(0.5f * (t2 + t1), 0.0f);
  const float v_sq = max(0.5f * (t2 - t1), 0.0f);
  const float u = sqrt(u_sq);
  const float v = sqrt(v_sq);

  if (F82 >= 0.0f) {
    /* Calculate reflectance using the F82 model if the caller requested it. */
    /* Scale n and k by the film ior, and recompute F0. */
    const float n = eta2 / eta1;
    const float k_sq = sqr(k2 / eta1);
    const float F0 = (sqr(n - 1.0f) + k_sq) / (sqr(n + 1.0f) + k_sq);
    r_R_s = fresnel_f82(cosi, F0, fresnel_f82_B(F0, F82));
    r_R_p = r_R_s;
  }
  else {
    r_R_s = safe_divide(sqr(eta1 * cosi - u) + v_sq, sqr(eta1 * cosi + u) + v_sq);

    const float t3 = (eta2_sq - k2_sq) * cosi;
    const float t4 = two_eta2_k2 * cosi;
    r_R_p = safe_divide(sqr(t3 - eta1 * u) + sqr(t4 - eta1 * v),
                        sqr(t3 + eta1 * u) + sqr(t4 + eta1 * v));
  }

  if (r_phasor_s && r_phasor_p) {
    const float re_s = -u_sq - v_sq + sqr(eta1 * cosi);
    const float im_s = -2.0f * eta1 * cosi * v;
    const float mag_s = sqrt(sqr(re_s) + sqr(im_s));
    r_phasor_s->re = (mag_s == 0.0f) ? 1.0f : re_s / mag_s;
    r_phasor_s->im = (mag_s == 0.0f) ? 0.0f : im_s / mag_s;

    const float re_p = sqr((eta2_sq + k2_sq) * cosi) - eta1_sq * (u_sq + v_sq);
    const float im_p = 2.0f * eta1 * cosi * (two_eta2_k2 * u - (eta2_sq - k2_sq) * v);
    const float mag_p = sqrt(sqr(re_p) + sqr(im_p));
    r_phasor_p->re = mag_p == 0.0f ? 1.0f : re_p / mag_p;
    r_phasor_p->im = mag_p == 0.0f ? 0.0f : im_p / mag_p;
  }
}

/* Calculates Fresnel reflectance at a dielectric-conductor interface given the relative IOR.
 */
ccl_device Spectrum fresnel_conductor(const float cosi, const complex<Spectrum> ior)
{
  float R_s_x, R_s_y, R_s_z, R_p_x, R_p_y, R_p_z;
  fresnel_conductor_polarized(
      cosi, 1.0f, {ior.re.x, ior.im.x}, -1.0f, R_s_x, R_p_x, nullptr, nullptr);
  fresnel_conductor_polarized(
      cosi, 1.0f, {ior.re.y, ior.im.y}, -1.0f, R_s_y, R_p_y, nullptr, nullptr);
  fresnel_conductor_polarized(
      cosi, 1.0f, {ior.re.z, ior.im.z}, -1.0f, R_s_z, R_p_z, nullptr, nullptr);
  return (make_float3(R_s_x, R_s_y, R_s_z) + make_float3(R_p_x, R_p_y, R_p_z)) * 0.5f;
}

/* Approximates the average single-scattering Fresnel for a physical conductor. */
ccl_device_inline Spectrum fresnel_conductor_Fss(const complex<Spectrum> ior)
{
  /* In order to estimate Fss of the conductor, we fit the F82 model to it based on the
   * value at 0° and ~82° and then use the analytic expression for its Fss. */
  const Spectrum F0 = fresnel_conductor(1.0f, ior);
  const Spectrum F82 = fresnel_conductor(1.0f / 7.0f, ior);
  return saturate(fresnel_f82_Fss(F0, fresnel_f82_B(F0, F82)));
}

ccl_device float ior_from_F0(const float f0)
{
  const float sqrt_f0 = sqrtf(clamp(f0, 0.0f, 0.99f));
  return (1.0f + sqrt_f0) / (1.0f - sqrt_f0);
}

ccl_device float F0_from_ior(const float ior)
{
  return sqr((ior - 1.0f) / (ior + 1.0f));
}

ccl_device float schlick_fresnel(const float u)
{
  const float m = clamp(1.0f - u, 0.0f, 1.0f);
  const float m2 = m * m;
  return m2 * m2 * m;  // pow(m, 5)
}

/* Calculate the fresnel color, which is a blend between white and the F0 color */
ccl_device_forceinline Spectrum interpolate_fresnel_color(const float3 L,
                                                          const float3 H,
                                                          const float ior,
                                                          Spectrum F0)
{
  /* Compute the real Fresnel term and remap it from real_F0..1 to F0..1.
   * The reason why we use this remapping instead of directly doing the
   * Schlick approximation mix(F0, 1.0, (1.0-cosLH)^5) is that for cases
   * with similar IORs (e.g. ice in water), the relative IOR can be close
   * enough to 1.0 that the Schlick approximation becomes inaccurate. */
  const float real_F = fresnel_dielectric_cos(dot(L, H), ior);
  const float real_F0 = fresnel_dielectric_cos(1.0f, ior);

  return mix(F0, one_spectrum(), inverse_lerp(real_F0, 1.0f, real_F));
}

/* If the shading normal results in specular reflection in the lower hemisphere, raise the shading
 * normal towards the geometry normal so that the specular reflection is just above the surface.
 * Only used for glossy materials. */
ccl_device float3 ensure_valid_specular_reflection(const float3 Ng, const float3 I, float3 N)
{
  const float3 R = 2 * dot(N, I) * N - I;

  const float Iz = dot(I, Ng);
  kernel_assert(Iz >= 0);

  /* Reflection rays may always be at least as shallow as the incoming ray. */
  const float threshold = min(0.9f * Iz, 0.01f);
  if (dot(Ng, R) >= threshold) {
    return N;
  }

  /* Form coordinate system with Ng as the Z axis and N inside the X-Z-plane.
   * The X axis is found by normalizing the component of N that's orthogonal to Ng.
   * The Y axis isn't actually needed.
   */
  const float3 X = safe_normalize_fallback(N - dot(N, Ng) * Ng, N);

  /* Calculate N.z and N.x in the local coordinate system.
   *
   * The goal of this computation is to find a N' that is rotated towards Ng just enough
   * to lift R' above the threshold (here called t), therefore dot(R', Ng) = t.
   *
   * According to the standard reflection equation,
   * this means that we want dot(2*dot(N', I)*N' - I, Ng) = t.
   *
   * Since the Z axis of our local coordinate system is Ng, dot(x, Ng) is just x.z, so we get
   * 2*dot(N', I)*N'.z - I.z = t.
   *
   * The rotation is simple to express in the coordinate system we formed -
   * since N lies in the X-Z-plane, we know that N' will also lie in the X-Z-plane,
   * so N'.y = 0 and therefore dot(N', I) = N'.x*I.x + N'.z*I.z .
   *
   * Furthermore, we want N' to be normalized, so N'.x = sqrt(1 - N'.z^2).
   *
   * With these simplifications, we get the equation
   * 2*(sqrt(1 - N'.z^2)*I.x + N'.z*I.z)*N'.z - I.z = t,
   * or
   * 2*sqrt(1 - N'.z^2)*I.x*N'.z = t + I.z * (1 - 2*N'.z^2),
   * after rearranging terms.
   * Raise both sides to the power of two and substitute terms with
   * a = I.x^2 + I.z^2,
   * b = 2*(a + Iz*t),
   * c = (Iz + t)^2,
   * we obtain
   * 4*a*N'.z^4 - 2*b*N'.z^2 + c = 0.
   *
   * The only unknown here is N'.z, so we can solve for that.
   *
   * The equation has four solutions in general, two can immediately be discarded because they're
   * negative so N' would lie in the lower hemisphere; one solves
   * 2*sqrt(1 - N'.z^2)*I.x*N'.z = -(t + I.z * (1 - 2*N'.z^2))
   * instead of the original equation (before squaring both sides).
   * Therefore only one root is valid.
   */

  const float Ix = dot(I, X);

  const float a = sqr(Ix) + sqr(Iz);
  const float b = 2.0f * (a + Iz * threshold);
  const float c = sqr(threshold + Iz);

  /* In order that the root formula solves 2*sqrt(1 - N'.z^2)*I.x*N'.z = t + I.z - 2*I.z*N'.z^2,
   * Ix and (t + I.z * (1 - 2*N'.z^2)) must have the same sign (the rest terms are non-negative by
   * definition). */
  const float Nz2 = (Ix < 0) ? 0.25f * (b + safe_sqrtf(sqr(b) - 4.0f * a * c)) / a :
                               0.25f * (b - safe_sqrtf(sqr(b) - 4.0f * a * c)) / a;

  const float Nx = safe_sqrtf(1.0f - Nz2);
  const float Nz = safe_sqrtf(Nz2);

  return Nx * X + Nz * Ng;
}

/* Do not call #ensure_valid_specular_reflection if the primitive type is curve or if the geometry
 * normal and the shading normal is the same. */
ccl_device float3 maybe_ensure_valid_specular_reflection(ccl_private ShaderData *sd,
                                                         const float3 N)
{
  if ((sd->flag & SD_USE_BUMP_MAP_CORRECTION) == 0) {
    return N;
  }
  if ((sd->type & PRIMITIVE_CURVE) || isequal(sd->Ng, N)) {
    return N;
  }
  return ensure_valid_specular_reflection(sd->Ng, sd->wi, N);
}

/* Principled Hair albedo and absorption coefficients. */
ccl_device_inline float bsdf_principled_hair_albedo_roughness_scale(
    const float azimuthal_roughness)
{
  const float x = azimuthal_roughness;
  return (((((0.245f * x) + 5.574f) * x - 10.73f) * x + 2.532f) * x - 0.215f) * x + 5.969f;
}

ccl_device_inline Spectrum
bsdf_principled_hair_sigma_from_reflectance(const Spectrum color, const float azimuthal_roughness)
{
  const Spectrum sigma = log(max(color, zero_spectrum())) /
                         bsdf_principled_hair_albedo_roughness_scale(azimuthal_roughness);
  return sigma * sigma;
}

ccl_device_inline Spectrum bsdf_principled_hair_sigma_from_concentration(const float eumelanin,
                                                                         const float pheomelanin)
{
  const float3 eumelanin_color = make_float3(0.506f, 0.841f, 1.653f);
  const float3 pheomelanin_color = make_float3(0.343f, 0.733f, 1.924f);

  return eumelanin * rgb_to_spectrum(eumelanin_color) +
         pheomelanin * rgb_to_spectrum(pheomelanin_color);
}

/* Computes the weight for base closure(s) which are layered under another closure.
 * layer_albedo is an estimate of the top layer's reflectivity, while weight is the closure weight
 * of the entire base+top combination. */
ccl_device_inline Spectrum closure_layering_weight(const Spectrum layer_albedo,
                                                   const Spectrum weight)
{
  return weight * saturatef(1.0f - reduce_max(safe_divide_color(layer_albedo, weight)));
}

/* ******** Thin film ********
 *
 * Written for the Albos build; Cycles' original thin film (Belcour and Barla's three-channel
 * Fourier approximation) is removed.
 *
 * A thin transparent coating reflects light at its top and at its bottom. The two reflections
 * interfere: per wavelength they reinforce or cancel, depending on the extra distance the
 * light travels inside the film. The interference is computed per wavelength and the
 * resulting spectrum turned into a color, following LuxCoreRender's thin film coating, whose
 * colors match OctaneRender:
 * - two equally strong reflections, so each wavelength reflects cos^2(phase / 2) of the light,
 * - the spectrum is turned into a color with the CIE 1931 color matching functions and
 *   LuxCore's color system, which moves colors outside its gamut onto the gamut's edge instead
 *   of clipping them. That keeps every band a clean, saturated hue,
 * - the result is a tint: 0 nm changes nothing, thin films go through bronze, deep blue, sky
 *   blue, gold, magenta, blue, green, then paler pinks and greens; very thick films fade back
 *   to the plain material.
 *
 * Metals already reflect strongly, so the tint alone gives vivid colors. A dielectric (glass,
 * plastic, the specular layer of any non-metal) reflects only about 4%, which would leave the
 * colors almost invisible. There the film also brings its own reflection, as a real coating
 * does: the tint is applied to whichever is stronger, the material's reflection or the film's
 * (computed with the Fresnel equations for a film over an index-matched base). A higher film
 * IOR reflects more, so it gives stronger colors: about 15% at 1.5, 36% at 2.0, 50% at 2.4.
 * Lower IORs than 1.33 keep its strength (about 8%), so the film never disappears.
 * The light the film reflects is taken from the light that goes through, so glass shows the
 * complementary colors in transmission.
 *
 * Thickness follows OctaneRender's Film Width (and LuxCore's thickness), which behaves like
 * twice the physical thickness, so the same values give the same colors in all three.
 *
 * The color conversion (LUX_FILM_* below and thin_film_constrain) is ported from LuxCoreRender,
 * slg/materials/thinfilmcoating.cpp and luxrays/core/color/color.cpp,
 * Copyright 1998-2020 by the LuxCoreRender authors, Apache License 2.0. */

/* Octane-equivalent thickness to physical thickness. */
#define THIN_FILM_THICKNESS_SCALE 2.0f
/* Optical path difference (nm) around which the colors fade out: almost untouched below
 * 500 nm thickness, faint at 1000 nm, gone by 2000 nm (at film IOR 1.5). */
#define THIN_FILM_COHERENCE_LENGTH 6600.0f
/* Lower film IORs reflect as strongly as this one (see thin_film_tint). */
#define THIN_FILM_STRENGTH_MIN_IOR 1.33f

/* The spectrum is sampled at 64 evenly spaced wavenumbers (1 / wavelength) from 1/730 to
 * 1/380 nm^-1, so the interference phase grows by the same step every sample and can be
 * advanced with a rotation instead of a cosine per wavelength. Each entry is the CIE 1931 color
 * matching functions at that sample, times wavelength^2 (the change of variable from
 * wavelength to wavenumber), normalized so the Y column sums to 1. */
#define THIN_FILM_WAVELENGTHS 64
#define THIN_FILM_WAVENUMBER_START 1.379720169e-03f /* nm^-1, first sample (about 725 nm) */
#define THIN_FILM_WAVENUMBER_STEP 1.971431146e-05f  /* nm^-1 */
/* The table itself, thin_film_cmf, is in kernel/tables.h. */

/* LuxCore's color system: these primaries with an equal-energy white, XYZ to RGB. */
#define LUX_FILM_XR 0.63f
#define LUX_FILM_YR 0.34f
#define LUX_FILM_XG 0.31f
#define LUX_FILM_YG 0.595f
#define LUX_FILM_XB 0.155f
#define LUX_FILM_YB 0.07f
ccl_device_inline float3 thin_film_xyz_to_rgb(const float3 xyz)
{
  return make_float3(2.868707590f * xyz.x - 1.423544264f * xyz.y - 0.445163326f * xyz.z,
                     -1.132582322f * xyz.x + 2.095320624f * xyz.y + 0.037261698f * xyz.z,
                     0.061924148f * xyz.x - 0.216627384f * xyz.y + 1.154703235f * xyz.z);
}

/* Closest point on the gamut edge from (x0, y0) to (x1, y1), to chromaticity (x, y). */
ccl_device_inline void thin_film_project_edge(const float x0,
                                              const float y0,
                                              const float x1,
                                              const float y1,
                                              ccl_private float *x,
                                              ccl_private float *y)
{
  const float a = (y1 - y0) / (x1 - x0);
  const float b = y0 - a * x0;
  const float a_ortho = -1.0f / a;
  const float b_ortho = -a_ortho * (*x) + (*y);
  float xc = (b_ortho - b) / (a - a_ortho);
  float yc = a * xc + b;
  const float x_lo = fminf(x0, x1);
  if (xc < x_lo) {
    xc = x_lo;
    yc = (x0 < x1) ? y0 : y1;
  }
  else if (xc > fmaxf(x0, x1)) {
    xc = fmaxf(x0, x1);
    yc = (x0 > x1) ? y0 : y1;
  }
  *x = xc;
  *y = yc;
}

/* XYZ to LuxCore RGB. A color outside the gamut is moved to the nearest point on the gamut's
 * edge at the same luminance, keeping it as saturated as the gamut allows. */
ccl_device float3 thin_film_xyz_to_rgb_constrained(const float3 xyz)
{
  const float3 rgb = thin_film_xyz_to_rgb(xyz);
  if (rgb.x >= 0.0f && rgb.y >= 0.0f && rgb.z >= 0.0f) {
    return rgb;
  }
  const float Y = xyz.y;
  const float sum = xyz.x + xyz.y + xyz.z;
  if (!(Y > 0.0f) || !(sum > 0.0f)) {
    return zero_float3();
  }
  float x = xyz.x / sum;
  float y = xyz.y / sum;

  const float a_br = (LUX_FILM_YR - LUX_FILM_YB) / (LUX_FILM_XR - LUX_FILM_XB);
  const float a_bg = (LUX_FILM_YG - LUX_FILM_YB) / (LUX_FILM_XG - LUX_FILM_XB);
  const float a_gr = (LUX_FILM_YR - LUX_FILM_YG) / (LUX_FILM_XR - LUX_FILM_XG);
  if (y < a_br * x + (LUX_FILM_YB - a_br * LUX_FILM_XB)) {
    thin_film_project_edge(LUX_FILM_XB, LUX_FILM_YB, LUX_FILM_XR, LUX_FILM_YR, &x, &y);
  }
  else if (y > a_bg * x + (LUX_FILM_YB - a_bg * LUX_FILM_XB)) {
    thin_film_project_edge(LUX_FILM_XB, LUX_FILM_YB, LUX_FILM_XG, LUX_FILM_YG, &x, &y);
  }
  else if (y > a_gr * x + (LUX_FILM_YG - a_gr * LUX_FILM_XG)) {
    thin_film_project_edge(LUX_FILM_XG, LUX_FILM_YG, LUX_FILM_XR, LUX_FILM_YR, &x, &y);
  }
  const float3 projected = make_float3(x * Y / y, Y, (1.0f - x - y) * Y / y);
  return max(thin_film_xyz_to_rgb(projected), zero_float3());
}

/* Color tint of a thin film for light arriving at cos_theta_i, from a medium with relative IOR
 * eta to the surface below (eta < 1 when the light comes from inside a glass object). */
ccl_device Spectrum thin_film_tint(KernelGlobals kg,
                                   const FresnelThinFilm thin_film,
                                   const float eta,
                                   const float cos_theta_i,
                                   ccl_private float *r_film_reflectance = nullptr)
{
  if (r_film_reflectance) {
    *r_film_reflectance = 0.0f;
  }
  const float film_ior = thin_film.ior;
  if (!(thin_film.thickness > THINFILM_THICKNESS_CUTOFF) || !(film_ior > 1.0001f)) {
    return one_spectrum();
  }

  /* Angle inside the film. */
  const float ambient_ior = (eta < 1.0f) ? 1.0f / eta : 1.0f;
  const float sin2_film = sqr(ambient_ior / film_ior) * (1.0f - sqr(cos_theta_i));
  if (sin2_film >= 1.0f) {
    /* Total internal reflection: the light never enters the film. */
    return one_spectrum();
  }
  const float cos_film = sqrtf(1.0f - sin2_film);

  /* Extra distance travelled inside the film, and how much of the interference survives. */
  const float opd = 2.0f * film_ior * THIN_FILM_THICKNESS_SCALE * thin_film.thickness * cos_film;
  const float coherence = expf(-sqr(sqr(opd / THIN_FILM_COHERENCE_LENGTH)));
  if (coherence < 1e-3f) {
    return one_spectrum();
  }

  if (r_film_reflectance) {
    /* The film's own reflection, for dielectrics: the film over a base of IOR film_ior^2 at
     * zero thickness, both polarizations averaged. Below THIN_FILM_STRENGTH_MIN_IOR it stays as
     * strong as at that IOR (like OctaneRender, where low film IORs don't fade the colors); the
     * bands still follow the real film IOR. */
    const float strength_ior = fmaxf(film_ior, THIN_FILM_STRENGTH_MIN_IOR);
    const float sin2_strength = sqr(ambient_ior / strength_ior) * (1.0f - sqr(cos_theta_i));
    const float base_ior = sqr(strength_ior);
    const float cos_air = safe_sqrtf(1.0f - sqr(strength_ior) * sin2_strength);
    const float cos_base = safe_sqrtf(1.0f - sin2_strength / sqr(strength_ior));
    const float r_s = (cos_air - base_ior * cos_base) / (cos_air + base_ior * cos_base);
    const float r_p = (base_ior * cos_air - cos_base) / (base_ior * cos_air + cos_base);
    *r_film_reflectance = 0.5f * (sqr(r_s) + sqr(r_p)) * coherence;
  }

  /* Phase of the first sample, and the phase step between samples, as unit complex numbers. */
  float sin_phase;
  float cos_phase;
  fast_sincosf(M_2PI_F * opd * THIN_FILM_WAVENUMBER_START, &sin_phase, &cos_phase);
  float sin_step;
  float cos_step;
  fast_sincosf(M_2PI_F * opd * THIN_FILM_WAVENUMBER_STEP, &sin_step, &cos_step);

  /* Two equally strong reflections: each wavelength reflects cos^2(phase / 2). */
  float3 xyz = zero_float3();
  for (int i = 0; i < THIN_FILM_WAVELENGTHS; i++) {
    const float intensity = 0.5f + 0.5f * cos_phase;
    xyz += make_float3(thin_film_cmf[i][0], thin_film_cmf[i][1], thin_film_cmf[i][2]) * intensity;

    const float next_cos = cos_phase * cos_step - sin_phase * sin_step;
    sin_phase = sin_phase * cos_step + cos_phase * sin_step;
    cos_phase = next_cos;
  }

  /* LuxCore's colors are Rec.709 (sRGB) values; convert them to the scene's working space. */
  const float3 rgb = thin_film_xyz_to_rgb_constrained(xyz);
  return rgb_to_spectrum(rec709_to_rgb(kg, one_float3() + coherence * (rgb - one_float3())));
}

/* Dielectric reflectance F with a thin film on top: the film's color applied to the stronger
 * of the material's own reflection and the film's. */
ccl_device_inline Spectrum thin_film_dielectric(KernelGlobals kg,
                                                const FresnelThinFilm thin_film,
                                                const float eta,
                                                const float cos_theta_i,
                                                const Spectrum F)
{
  float film_reflectance;
  const Spectrum tint = thin_film_tint(kg, thin_film, eta, cos_theta_i, &film_reflectance);
  return min(tint * max(F, make_spectrum(film_reflectance)), one_spectrum());
}

/* Albos build. */
/* Dispersion.
 *
 * A path that refracts through a dispersive surface picks one wavelength and keeps it (see
 * PRNG_SURFACE_WAVELENGTH and ShaderData::wavelength), so every later refraction bends it
 * consistently. Its throughput gets the RGB color of that wavelength once, normalized so that
 * the average over all wavelengths is exactly white. */

#define ALBOS_WAVELENGTH_MIN 380.0f
#define ALBOS_WAVELENGTH_MAX 730.0f

/* RGB weight of a wavelength sampled uniformly in [ALBOS_WAVELENGTH_MIN, ALBOS_WAVELENGTH_MAX]:
 * the CIE 1931 color of that wavelength in the scene's working color space (so ACEScg keeps
 * the wider gamut of spectral colors), negative values clipped, each channel normalized so the
 * average over all wavelengths is exactly white. */
ccl_device_inline float3 albos_cie_xyz(const int i)
{
  return make_float3(cie_color_match[i][0], cie_color_match[i][1], cie_color_match[i][2]);
}

ccl_device Spectrum albos_wavelength_weight(KernelGlobals kg, const float lambda)
{
  /* The CIE table is in 5 nm steps from 380 nm; 380 to 730 nm is entries 0 to 70. */
  const float x = clamp((lambda - ALBOS_WAVELENGTH_MIN) * 0.2f, 0.0f, 70.0f);
  const int i = min(float_to_int(x), 69);
  const float3 xyz = mix(albos_cie_xyz(i), albos_cie_xyz(i + 1), x - float(i));
  const float3 rgb = max(xyz_to_rgb(kg, xyz), zero_float3());

  /* Mean of each clipped channel over the range. Only runs when a path picks its wavelength. */
  float3 mean = zero_float3();
  for (int j = 0; j <= 70; j++) {
    const float w = (j == 0 || j == 70) ? 0.5f : 1.0f;
    mean += w * max(xyz_to_rgb(kg, albos_cie_xyz(j)), zero_float3());
  }
  mean *= 1.0f / 70.0f;
  return rgb_to_spectrum(safe_divide(rgb, mean));
}

/* Cauchy's B coefficient (square micrometers) of a glass with the given IOR at the helium d line
 * (587.6 nm) and Abbe number. */
ccl_device_inline float albos_abbe_to_cauchy_b(const float ior, const float abbe)
{
  /* 1/lambda_F^2 - 1/lambda_C^2 for the F (486.1 nm) and C (656.3 nm) lines. */
  return (ior - 1.0f) / (abbe * 1.91037f);
}

/* Index of refraction at a wavelength (nm), from Cauchy's equation n = A + B / lambda^2, with A
 * chosen so the IOR at the d line (587.6 nm) stays the given one. */
ccl_device_inline float albos_dispersion_ior(const float ior, const float B, const float lambda)
{
  const float l = lambda * 1e-3f; /* micrometers */
  const float A = ior - B * 2.89630f; /* 1 / 0.5876^2 */
  return fmaxf(A + B / (l * l), 1.0f + 1e-4f);
}

CCL_NAMESPACE_END
