/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <string>

#include "BLI_span.hh"

namespace blender {

struct Mesh;

namespace geometry {

struct TriangleRemeshParams {
  /** Target edge length in object space. With #adaptivity, the length on flat parts. */
  float edge_length = 0.1f;
  /** 0: even triangles everywhere. Up to 1: smaller triangles where the surface curves. */
  float adaptivity = 0.0f;
  int iterations = 10;
  /** Tangential relaxation strength, 0 to 1. */
  float smoothing = 1.0f;
  /** Keep boundaries' corners, edges marked sharp, and edges sharper than #sharp_angle. */
  bool keep_sharp = true;
  /** Radians. */
  float sharp_angle = 0.5235988f;
  /** Optional, one per mesh edge: edges to keep as lines whatever the other settings. */
  Span<bool> hard_edges;
};

/**
 * Rebuild the surface of \a mesh with evenly sized, near-equilateral triangles (isotropic
 * remeshing, like Houdini's Remesh). Boundaries are always kept. Attributes are sampled from the
 * closest point on the original surface; kept creases are marked as sharp edges.
 *
 * \return The new mesh, or null with \a r_error set.
 */
Mesh *mesh_remesh_triangle(const Mesh &mesh,
                           const TriangleRemeshParams &params,
                           std::string &r_error);

}  // namespace geometry
}  // namespace blender
