/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Albos build: a position based particle solver. Particles are spheres (position, velocity,
 * radius) that collide with each other, with grain-like friction, and with a collider mesh.
 * Called once per frame from the Particle Solver node inside a Simulation Zone.
 */

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

struct Mesh;

namespace blender::geometry {

struct ParticleSolverSettings {
  float delta_time = 1.0f / 24.0f;
  int substeps = 8;
  int iterations = 4;
  /** Fraction of the speed the air takes away per second. */
  float air_drag = 0.0f;
  /** No particle goes faster than this (0: no limit). Keeps a bad frame from exploding. */
  float max_speed = 0.0f;
  /** 0 to 1: how much particles take on the speed of the ones around them, per frame (thick,
   * syrupy flow). Needs neighbours: works with or without Self Collision. */
  float viscosity = 0.0f;
  bool self_collision = true;
  /** Sliding friction between particles (and its threshold for sticking, static friction). */
  float friction = 0.5f;
  float static_friction = 0.6f;
  float collider_friction = 0.5f;
  float collider_bounce = 0.0f;
};

struct ParticleSolverStats {
  /** How often the neighbour grid was rebuilt, and the number of neighbour pairs found. */
  int grid_builds = 0;
  int64_t neighbour_pairs = 0;
};

/**
 * Advances the particles by one time step (`settings.delta_time`), in place.
 * \param accelerations: per particle (gravity and other forces; empty for none). Their
 * direction is also "down" for piles: lower particles carry the ones above.
 * \param collider: optional mesh the particles collide with (its triangles), where it is at the
 * end of the step.
 * \param collider_velocities: per collider vertex, how fast it moves (empty when it doesn't).
 * Moving surfaces carry particles along (friction) and push them, moving smoothly through the
 * substeps from where they were at the start of the step.
 * \param surface: optional mesh the particles are kept on (each step ends with them moved to
 * the closest point of its surface).
 * \param active: per particle (empty for all): inactive particles don't move, and others bump
 * into them as into a wall.
 */
ParticleSolverStats solve_particles(MutableSpan<float3> positions,
                                    MutableSpan<float3> velocities,
                                    Span<float> radii,
                                    Span<float3> accelerations,
                                    const Mesh *collider,
                                    Span<float3> collider_velocities,
                                    const Mesh *surface,
                                    Span<bool> active,
                                    const ParticleSolverSettings &settings);

}  // namespace blender::geometry
