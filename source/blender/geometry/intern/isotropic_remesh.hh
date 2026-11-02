/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Isotropic triangle remeshing: turns any triangle mesh into evenly sized, near-equilateral
 * triangles that follow the original surface. The algorithm is the one from Botsch & Kobbelt,
 * "A Remeshing Approach to Multiresolution Modeling" (2004), which is also what Houdini's Remesh
 * SOP does. Each iteration:
 *
 *   1. split edges longer than 4/3 of the target length,
 *   2. collapse edges shorter than 4/5 of the target length,
 *   3. flip edges so vertices get closer to 6 neighbors (4 on boundaries),
 *   4. relax vertices tangentially and project them back onto the original surface.
 *
 * Boundaries and sharp edges are kept: their vertices only slide along the feature lines, and
 * corners where feature lines meet never move.
 *
 * This file has no Blender dependencies on purpose, so the algorithm can be compiled and tested
 * on its own (define ISOREMESH_STANDALONE). The Blender-facing wrapper is
 * `GEO_mesh_remesh_triangle.hh`.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace blender::geometry::isotropic_remesh {

struct Params {
  /** Target edge length, in the same units as the positions. With #adaptivity, the length on
   * flat parts; curved parts get shorter edges. */
  float edge_length = 0.1f;
  /** 0: the same edge length everywhere. Up to 1: edges get shorter where the surface curves,
   * down to 1/20 of #edge_length. */
  float adaptivity = 0.0f;
  int iterations = 10;
  /** Strength of the tangential relaxation, 0 to 1. */
  float smoothing = 1.0f;
  /** Keep edges whose faces meet at more than #sharp_angle, and edges marked sharp. */
  bool keep_sharp = true;
  /** In radians. */
  float sharp_angle = 0.5235988f;
  /** Refuse to run when the estimated result has more triangles than this. */
  int64_t max_triangles = 20000000;
};

struct Input {
  const float (*positions)[3] = nullptr;
  int verts_num = 0;
  const int (*tris)[3] = nullptr;
  int tris_num = 0;
  /** Vertex index pairs of edges marked sharp. Only used when #Params::keep_sharp is set. */
  const int (*sharp_edges)[2] = nullptr;
  int sharp_edges_num = 0;
  /** Vertex index pairs of edges to keep as feature lines no matter what (Hard Edges). */
  const int (*hard_edges)[2] = nullptr;
  int hard_edges_num = 0;
};

struct Output {
  /** XYZ triples. */
  std::vector<float> positions;
  /** Vertex index triples, same winding as the input. */
  std::vector<int> tris;
  /** Vertex index pairs of the kept sharp edges (not including boundary edges). */
  std::vector<int> sharp_edges;
  /** Set when no result could be produced. */
  std::string error;
};

Output remesh(const Input &input, const Params &params);

#ifdef ISOREMESH_STANDALONE
/** Test hook: when set, the half-edge structure is validated after every step and the first
 * problem found is written here. */
extern std::string *debug_validation_error;
#endif

}  // namespace blender::geometry::isotropic_remesh
