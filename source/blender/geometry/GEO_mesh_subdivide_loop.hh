/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <string>

/** \file
 * \ingroup geo
 *
 * Loop subdivision (Charles Loop, 1987): the smooth subdivision scheme made for triangles. Every
 * triangle splits into four per level. Faces that are not triangles are triangulated first.
 */

namespace blender {

struct Mesh;

namespace geometry {

struct LoopSubdivideParams {
  int levels = 1;
  /** Use the edge and vertex crease attributes. */
  bool use_creases = true;
  /** Move the final vertices onto the limit surface, like the modifier's Use Limit Surface. */
  bool use_limit_surface = true;
  /** Boundary vertices with only one face stay sharp ("Keep Corners"). */
  bool preserve_corners = false;
  /** Only show the original edges in the viewport wireframe. */
  bool use_optimal_display = false;
};

/**
 * \return the subdivided mesh, or null if nothing changed (no levels, no faces) or on error, in
 * which case \a r_error is set.
 */
Mesh *mesh_subdivide_loop(const Mesh &mesh,
                          const LoopSubdivideParams &params,
                          std::string &r_error);

}  // namespace geometry
}  // namespace blender
