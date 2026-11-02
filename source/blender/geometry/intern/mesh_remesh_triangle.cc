/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Blender side of the triangle remesher: converts a #Mesh to the triangle soup the algorithm in
 * `isotropic_remesh.cc` works on, and builds the result mesh.
 */

#include "BLI_array.hh"
#include "BLI_listbase_iterator.hh"
#include "BLI_map.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_mesh_remesh_voxel.hh"

#include "GEO_mesh_remesh_triangle.hh"

#include "isotropic_remesh.hh"

namespace blender::geometry {

static uint64_t edge_key(int a, int b)
{
  if (a > b) {
    std::swap(a, b);
  }
  return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

Mesh *mesh_remesh_triangle(const Mesh &mesh,
                           const TriangleRemeshParams &params,
                           std::string &r_error)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();
  if (corner_tris.is_empty()) {
    r_error = "Mesh has no faces";
    return nullptr;
  }

  Array<int3> tris(corner_tris.size());
  threading::parallel_for(tris.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const int3 &tri = corner_tris[i];
      tris[i] = int3(corner_verts[tri[0]], corner_verts[tri[1]], corner_verts[tri[2]]);
    }
  });

  Vector<int2> sharp_pairs;
  if (params.keep_sharp) {
    const bke::AttributeAccessor attributes = mesh.attributes();
    const VArray<bool> sharp_edges = *attributes.lookup_or_default<bool>(
        "sharp_edge", bke::AttrDomain::Edge, false);
    const Span<int2> edges = mesh.edges();
    if (const std::optional<bool> single = sharp_edges.get_if_single()) {
      if (*single) {
        sharp_pairs.extend(edges);
      }
    }
    else {
      for (const int i : edges.index_range()) {
        if (sharp_edges[i]) {
          sharp_pairs.append(edges[i]);
        }
      }
    }
  }

  Vector<int2> hard_pairs;
  if (!params.hard_edges.is_empty()) {
    const Span<int2> edges = mesh.edges();
    BLI_assert(params.hard_edges.size() == edges.size());
    for (const int i : edges.index_range()) {
      if (params.hard_edges[i]) {
        hard_pairs.append(edges[i]);
      }
    }
  }

  isotropic_remesh::Input input;
  input.positions = reinterpret_cast<const float(*)[3]>(positions.data());
  input.verts_num = int(positions.size());
  input.tris = reinterpret_cast<const int(*)[3]>(tris.data());
  input.tris_num = int(tris.size());
  input.sharp_edges = reinterpret_cast<const int(*)[2]>(sharp_pairs.data());
  input.sharp_edges_num = int(sharp_pairs.size());
  input.hard_edges = reinterpret_cast<const int(*)[2]>(hard_pairs.data());
  input.hard_edges_num = int(hard_pairs.size());

  isotropic_remesh::Params remesh_params;
  remesh_params.edge_length = params.edge_length;
  remesh_params.adaptivity = params.adaptivity;
  remesh_params.iterations = params.iterations;
  remesh_params.smoothing = params.smoothing;
  remesh_params.keep_sharp = params.keep_sharp;
  remesh_params.sharp_angle = params.sharp_angle;

  const isotropic_remesh::Output output = isotropic_remesh::remesh(input, remesh_params);
  if (!output.error.empty()) {
    r_error = output.error;
    return nullptr;
  }

  const int verts_num = int(output.positions.size() / 3);
  const int faces_num = int(output.tris.size() / 3);
  Mesh *result = BKE_mesh_new_nomain(verts_num, 0, faces_num, faces_num * 3);

  MutableSpan<float3> dst_positions = result->vert_positions_for_write();
  threading::parallel_for(dst_positions.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      dst_positions[i] = float3(output.positions[size_t(i) * 3],
                                output.positions[size_t(i) * 3 + 1],
                                output.positions[size_t(i) * 3 + 2]);
    }
  });
  offset_indices::fill_constant_group_size(3, 0, result->face_offsets_for_write());
  MutableSpan<int> dst_corner_verts = result->corner_verts_for_write();
  threading::parallel_for(dst_corner_verts.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      dst_corner_verts[i] = output.tris[size_t(i)];
    }
  });
  bke::mesh_calc_edges(*result, false, false);

  /* Vertex groups, colors, UVs, materials and other attributes are sampled from the closest point
   * on the original surface, the same way the voxel remesher in sculpt mode does it. */
  bke::mesh_remesh_reproject_attributes(mesh, *result);
  /* The reprojection copies the vertex group names when it transfers weights; the parameter copy
   * below copies them too and expects an empty list. */
  result->vertex_group_names.free_no_destruct();
  BKE_mesh_copy_parameters_for_eval(result, &mesh);

  /* Old edge flags do not line up with the new edges. Mark the kept creases as sharp instead, so
   * smooth shading still shows them. */
  bke::MutableAttributeAccessor attributes = result->attributes_for_write();
  attributes.remove("sharp_edge");
  attributes.remove("uv_seam");
  if (!output.sharp_edges.empty()) {
    const Span<int2> edges = result->edges();
    Map<uint64_t, int> edge_by_key;
    edge_by_key.reserve(edges.size());
    for (const int i : edges.index_range()) {
      edge_by_key.add(edge_key(edges[i][0], edges[i][1]), i);
    }
    bke::SpanAttributeWriter<bool> sharp = attributes.lookup_or_add_for_write_span<bool>(
        "sharp_edge", bke::AttrDomain::Edge);
    for (size_t i = 0; i + 1 < output.sharp_edges.size(); i += 2) {
      if (const int *edge = edge_by_key.lookup_ptr(
              edge_key(output.sharp_edges[i], output.sharp_edges[i + 1])))
      {
        sharp.span[*edge] = true;
      }
    }
    sharp.finish();
  }

  return result;
}

}  // namespace blender::geometry
