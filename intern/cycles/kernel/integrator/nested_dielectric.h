/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Albos build: nested dielectrics.
 *
 * Glass, liquids and other refractive materials with a Nested Priority above 0 can overlap, like
 * the liquid in a bottle modeled slightly into the glass. Every path keeps a short list (the
 * nested stack) of those objects it is inside, with their priority and IOR. At a surface:
 *
 * - Inside an object with a higher priority, the surface isn't there: the path goes straight
 *   through it (the overlap belongs to the higher priority), only updating the list.
 * - Otherwise it is a real boundary, and light bends by the ratio of the IORs on both sides:
 *   the material's own IOR against the IOR of the highest priority object on the other side
 *   (air, 1.0, if none). The closures divide their IOR by ShaderData::nested_ior_outside.
 *
 * Priority 0 (the default) leaves a material out of all this: it behaves as without nesting.
 * Based on "Simple Nested Dielectrics in Ray Traced Images", Schmidt and Budge, 2002. */

#pragma once

#include "kernel/globals.h"
#include "kernel/integrator/state.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* The material's Nested Priority, 0 when nesting is off for it (or in the whole scene). */
ccl_device_inline int nested_priority(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  if (!kernel_data.integrator.use_nested_dielectrics) {
    return 0;
  }
  return kernel_data_fetch(shaders, (sd->shader & SHADER_MASK)).nested_priority;
}

/* Looks at the objects the path is inside, other than this surface's object (which it is
 * entering or leaving). Returns true when one of them has a higher priority than the surface,
 * so the surface is skipped. Otherwise *r_ior_outside is the IOR on the other side. */
ccl_device_inline bool nested_surface_is_skipped(KernelGlobals kg,
                                                 ConstIntegratorState state,
                                                 const ccl_private ShaderData *sd,
                                                 const int priority,
                                                 ccl_private float *r_ior_outside)
{
  int top_priority = 0;
  float top_ior = 1.0f;
  for (int i = 0; i < NESTED_STACK_SIZE; i++) {
    const int object = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, object);
    if (object == OBJECT_NONE) {
      break;
    }
    if (object == sd->object) {
      continue;
    }
    /* Equal priorities: the one entered last (innermost) counts. */
    const int p = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, priority);
    if (p >= top_priority) {
      top_priority = p;
      top_ior = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, ior);
    }
  }
  *r_ior_outside = top_ior;
  return top_priority > priority;
}

/* Light left after travelling `distance` inside the object around the path (the highest
 * priority one), from its Transmission Depth. */
ccl_device_inline Spectrum nested_transmittance(KernelGlobals kg,
                                                ConstIntegratorState state,
                                                const float distance)
{
  int top_priority = 0;
  float3 absorption = zero_float3();
  for (int i = 0; i < NESTED_STACK_SIZE; i++) {
    const int object = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, object);
    if (object == OBJECT_NONE) {
      break;
    }
    const int p = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, priority);
    if (p >= top_priority) {
      top_priority = p;
      const packed_float3 a = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, absorption);
      absorption = a;
    }
  }
  if (is_zero(absorption) || !(distance > 0.0f)) {
    return one_spectrum();
  }
  return rgb_to_spectrum(exp(-absorption * distance));
}

/* The path goes through the surface: into its object (front side) or out of it (back side).
 * Entering stores the object's IOR and absorption from its evaluated shader. */
ccl_device_inline void nested_enter_exit(KernelGlobals kg,
                                         IntegratorState state,
                                         const ccl_private ShaderData *sd,
                                         const int priority)
{
  if (sd->flag & SD_BACKFACING) {
    /* Leaving: remove the object, moving the ones after it down. */
    int i = 0;
    for (; i < NESTED_STACK_SIZE; i++) {
      const int object = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, object);
      if (object == OBJECT_NONE) {
        return;
      }
      if (object == sd->object) {
        break;
      }
    }
    for (; i < NESTED_STACK_SIZE; i++) {
      const int next = (i + 1 < NESTED_STACK_SIZE) ?
                           INTEGRATOR_STATE_ARRAY(state, nested_stack, i + 1, object) :
                           OBJECT_NONE;
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, object) = next;
      if (next == OBJECT_NONE) {
        return;
      }
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, priority) = INTEGRATOR_STATE_ARRAY(
          state, nested_stack, i + 1, priority);
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, ior) = INTEGRATOR_STATE_ARRAY(
          state, nested_stack, i + 1, ior);
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, absorption) = INTEGRATOR_STATE_ARRAY(
          state, nested_stack, i + 1, absorption);
    }
    return;
  }

  /* Entering: add the object, unless it's already there (a missed exit) or the list is full. */
  for (int i = 0; i < NESTED_STACK_SIZE; i++) {
    const int object = INTEGRATOR_STATE_ARRAY(state, nested_stack, i, object);
    if (object == sd->object) {
      return;
    }
    if (object == OBJECT_NONE) {
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, object) = sd->object;
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, priority) = uint8_t(min(priority, 255));
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, ior) = sd->nested_ior_self;
      INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i, absorption) = spectrum_to_rgb(
          sd->nested_absorption);
      if (i + 1 < NESTED_STACK_SIZE) {
        INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, i + 1, object) = OBJECT_NONE;
      }
      return;
    }
  }
}

ccl_device_inline void nested_stack_init(KernelGlobals kg, IntegratorState state)
{
  if (kernel_data.integrator.use_nested_dielectrics) {
    INTEGRATOR_STATE_ARRAY_WRITE(state, nested_stack, 0, object) = OBJECT_NONE;
  }
}

CCL_NAMESPACE_END
