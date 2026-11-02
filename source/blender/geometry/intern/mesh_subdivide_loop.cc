/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Loop subdivision for triangle meshes (Charles Loop, "Smooth Subdivision Surfaces Based on
 * Triangles", 1987), with the crease, boundary and limit rules used by OpenSubdiv's Loop scheme
 * (Hoppe et al. 1994, semi-sharp creases after DeRose et al. 1998).
 *
 * Each level splits every triangle into four:
 * - every edge gets a new vertex: 3/8 of each end plus 1/8 of each opposite vertex, or the
 *   midpoint on sharp edges and borders;
 * - every old vertex moves towards its neighbors with Loop's weight beta(n), or along its crease
 *   (3/4 itself, 1/8 each crease neighbor), or stays put at corners.
 *
 * Attributes: vertex attributes (including vertex groups) are averaged at the new edge
 * vertices, face corner attributes such as UVs are averaged along each face's own edges (so seams
 * stay), face attributes are copied to the four new faces, edge attributes are copied to both
 * halves of an edge and left at their default on the new inner edges.
 */

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_bit_vector.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"

#include "BKE_attribute.hh"
#include "BKE_attribute_filters.hh"
#include "BKE_attribute_math.hh"
#include "BKE_customdata.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_types.hh"

#include "GEO_mesh_subdivide_loop.hh"
#include "GEO_mesh_triangulate.hh"

namespace blender::geometry {

/** Sharpness of borders and non-manifold edges: always sharp. */
static constexpr float SHARPNESS_INFINITE = 1e30f;

/** Same mapping as Blender's Catmull-Clark subdivision (`crease_to_sharpness`). */
static float crease_to_sharpness(const float crease)
{
  return crease * crease * 10.0f;
}

static float sharpness_to_crease(const float sharpness)
{
  return (sharpness > 0.0f) ? std::min(std::sqrt(sharpness / 10.0f), 1.0f) : 0.0f;
}

static uint64_t edge_key(int a, int b)
{
  if (a > b) {
    std::swap(a, b);
  }
  return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

/** Loop's original vertex weight for a smooth vertex with n neighbors. */
static float loop_beta(const int n)
{
  const float c = 3.0f / 8.0f + 0.25f * std::cos(2.0f * float(M_PI) / float(n));
  return (5.0f / 8.0f - c * c) / float(n);
}

/** Connectivity of a triangle mesh, plus how sharp every edge and vertex is. */
struct Topology {
  /** Number of triangles using each edge, and the vertex opposite the edge in the first two. */
  Array<int> edge_face_count;
  Array<int2> edge_opposite;
  /** Number of triangles using each vertex. */
  Array<int> vert_face_count;
  /** Edges around each vertex. */
  Array<int> vert_edge_offsets;
  Array<int> vert_edges;
  /** 0 = smooth, SHARPNESS_INFINITE for borders and non-manifold edges. */
  Array<float> edge_sharpness;
  Array<float> vert_sharpness;
};

static void build_topology(const Mesh &mesh, const bool use_creases, Topology &topo)
{
  const Span<int2> edges = mesh.edges();
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();
  const int verts_num = mesh.verts_num;

  topo.edge_face_count.reinitialize(edges.size());
  topo.edge_face_count.fill(0);
  topo.edge_opposite.reinitialize(edges.size());
  topo.edge_opposite.fill(int2(-1));
  topo.vert_face_count.reinitialize(verts_num);
  topo.vert_face_count.fill(0);
  for (const int face : faces.index_range()) {
    const IndexRange range = faces[face];
    for (int k = 0; k < 3; k++) {
      const int corner = range[k];
      const int edge = corner_edges[corner];
      const int opposite = corner_verts[range[(k + 2) % 3]];
      int &count = topo.edge_face_count[edge];
      if (count < 2) {
        topo.edge_opposite[edge][count] = opposite;
      }
      count++;
      topo.vert_face_count[corner_verts[corner]]++;
    }
  }

  topo.vert_edge_offsets.reinitialize(verts_num + 1);
  topo.vert_edge_offsets.fill(0);
  for (const int2 &edge : edges) {
    topo.vert_edge_offsets[edge[0]]++;
    topo.vert_edge_offsets[edge[1]]++;
  }
  offset_indices::accumulate_counts_to_offsets(topo.vert_edge_offsets);
  topo.vert_edges.reinitialize(topo.vert_edge_offsets.last());
  {
    Array<int> fill(verts_num, 0);
    for (const int edge : edges.index_range()) {
      for (const int v : {edges[edge][0], edges[edge][1]}) {
        topo.vert_edges[topo.vert_edge_offsets[v] + fill[v]++] = edge;
      }
    }
  }

  const bke::AttributeAccessor attributes = mesh.attributes();
  topo.edge_sharpness.reinitialize(edges.size());
  topo.vert_sharpness.reinitialize(verts_num);
  if (use_creases) {
    const VArraySpan<float> edge_crease = *attributes.lookup_or_default<float>(
        "crease_edge", bke::AttrDomain::Edge, 0.0f);
    const VArraySpan<float> vert_crease = *attributes.lookup_or_default<float>(
        "crease_vert", bke::AttrDomain::Point, 0.0f);
    threading::parallel_for(edges.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        topo.edge_sharpness[i] = crease_to_sharpness(edge_crease[i]);
      }
    });
    threading::parallel_for(IndexRange(verts_num), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        topo.vert_sharpness[i] = crease_to_sharpness(vert_crease[i]);
      }
    });
  }
  else {
    topo.edge_sharpness.fill(0.0f);
    topo.vert_sharpness.fill(0.0f);
  }
  for (const int i : edges.index_range()) {
    if (topo.edge_face_count[i] != 2) {
      topo.edge_sharpness[i] = SHARPNESS_INFINITE;
    }
  }
}

/** How a vertex moves: by the smooth rule, along a crease, or not at all (corner), and how much
 * of that sharp rule applies (semi-sharp creases blend with the smooth rule). */
struct VertexRule {
  int sharp_count = 0;
  float3 sharp_neighbor_sum = float3(0.0f);
  /** 0 = smooth rule only, 1 = sharp rule only. */
  float sharp_blend = 0.0f;
  bool is_corner = false;
};

static VertexRule vertex_rule(const Topology &topo,
                              const Span<int2> edges,
                              const Span<float3> positions,
                              const int v,
                              const Span<bool> keep_corners)
{
  VertexRule rule;
  float sharpness_sum = 0.0f;
  bool any_infinite = false;
  for (const int edge : topo.vert_edges.as_span().slice(
           topo.vert_edge_offsets[v], topo.vert_edge_offsets[v + 1] - topo.vert_edge_offsets[v]))
  {
    const float sharpness = topo.edge_sharpness[edge];
    if (sharpness <= 0.0f) {
      continue;
    }
    const int other = (edges[edge][0] == v) ? edges[edge][1] : edges[edge][0];
    rule.sharp_count++;
    rule.sharp_neighbor_sum += positions[other];
    if (sharpness >= SHARPNESS_INFINITE) {
      any_infinite = true;
    }
    else {
      sharpness_sum += sharpness;
    }
  }
  if (rule.sharp_count >= 2) {
    rule.sharp_blend = any_infinite ? 1.0f :
                                      std::clamp(sharpness_sum / rule.sharp_count, 0.0f, 1.0f);
    rule.is_corner = (rule.sharp_count > 2);
    /* Keep Corners: a border vertex that had a single face on the original mesh (before
     * quads and n-gons were triangulated). */
    if (v < keep_corners.size() && keep_corners[v] && any_infinite) {
      rule.is_corner = true;
      rule.sharp_blend = 1.0f;
    }
  }
  return rule;
}

static float3 smooth_neighbor_sum(const Topology &topo,
                                  const Span<int2> edges,
                                  const Span<float3> positions,
                                  const int v,
                                  int &r_count)
{
  float3 sum(0.0f);
  const int start = topo.vert_edge_offsets[v];
  const int end = topo.vert_edge_offsets[v + 1];
  for (int i = start; i < end; i++) {
    const int edge = topo.vert_edges[i];
    sum += positions[(edges[edge][0] == v) ? edges[edge][1] : edges[edge][0]];
  }
  r_count = end - start;
  return sum;
}

/** New position of an old vertex after one level. */
static float3 even_vertex_position(const Topology &topo,
                                   const Span<int2> edges,
                                   const Span<float3> positions,
                                   const int v,
                                   const Span<bool> keep_corners)
{
  const float3 &p = positions[v];
  int n;
  const float3 sum = smooth_neighbor_sum(topo, edges, positions, v, n);
  if (n == 0) {
    return p;
  }
  const float beta = (n >= 3) ? loop_beta(n) : 1.0f / 8.0f;
  const float3 smooth = (1.0f - n * beta) * p + beta * sum;

  const VertexRule rule = vertex_rule(topo, edges, positions, v, keep_corners);
  float3 result = smooth;
  if (rule.sharp_count >= 2) {
    const float3 sharp = rule.is_corner ? p : 0.75f * p + 0.125f * rule.sharp_neighbor_sum;
    result = math::interpolate(smooth, sharp, rule.sharp_blend);
  }
  return math::interpolate(result, p, std::clamp(topo.vert_sharpness[v], 0.0f, 1.0f));
}

/** Position on the limit surface of a vertex (used after the last level). */
static float3 limit_vertex_position(const Topology &topo,
                                    const Span<int2> edges,
                                    const Span<float3> positions,
                                    const int v,
                                    const Span<bool> keep_corners)
{
  const float3 &p = positions[v];
  int n;
  const float3 sum = smooth_neighbor_sum(topo, edges, positions, v, n);
  if (n == 0) {
    return p;
  }
  const float beta = (n >= 3) ? loop_beta(n) : 1.0f / 8.0f;
  const float chi = 1.0f / (3.0f / (8.0f * beta) + float(n));
  const float3 smooth = (1.0f - n * chi) * p + chi * sum;

  const VertexRule rule = vertex_rule(topo, edges, positions, v, keep_corners);
  float3 result = smooth;
  if (rule.sharp_count >= 2) {
    const float3 sharp = rule.is_corner ? p : (4.0f * p + rule.sharp_neighbor_sum) / 6.0f;
    result = math::interpolate(smooth, sharp, rule.sharp_blend);
  }
  return math::interpolate(result, p, std::clamp(topo.vert_sharpness[v], 0.0f, 1.0f));
}

/** Position of the new vertex on an edge. */
static float3 odd_vertex_position(const Topology &topo,
                                  const Span<int2> edges,
                                  const Span<float3> positions,
                                  const int edge)
{
  const float3 &a = positions[edges[edge][0]];
  const float3 &b = positions[edges[edge][1]];
  const float3 mid = 0.5f * (a + b);
  const float sharpness = topo.edge_sharpness[edge];
  if (sharpness >= 1.0f) {
    return mid;
  }
  const int2 opposite = topo.edge_opposite[edge];
  const float3 smooth = 0.375f * (a + b) +
                        0.125f * (positions[opposite[0]] + positions[opposite[1]]);
  return math::interpolate(smooth, mid, sharpness);
}

/** Copy or average generic attribute values, see #transfer_attributes. */
template<typename T>
static void transfer_values(const Span<T> src,
                            const Span<int2> sources,
                            MutableSpan<T> dst,
                            const bool default_when_missing)
{
  threading::parallel_for(dst.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const int2 s = sources[i];
      if (s[0] < 0) {
        if (default_when_missing) {
          dst[i] = T{};
        }
      }
      else if (s[1] < 0) {
        dst[i] = src[s[0]];
      }
      else {
        dst[i] = bke::attribute_math::mix2<T>(0.5f, src[s[0]], src[s[1]]);
      }
    }
  });
}

/**
 * One level of subdivision of a triangle mesh with valid edges.
 * \param r_display_edges: per edge, whether it lies on an edge of the original mesh (in/out).
 */
static Mesh *subdivide_level(const Mesh &src,
                             const LoopSubdivideParams &params,
                             const Span<bool> keep_corners,
                             const bool is_last_level,
                             BitVector<> &r_display_edges)
{
  const Span<float3> positions = src.vert_positions();
  const Span<int2> edges = src.edges();
  const OffsetIndices<int> faces = src.faces();
  const Span<int> corner_verts = src.corner_verts();
  const Span<int> corner_edges = src.corner_edges();
  const int verts_num = src.verts_num;
  const int edges_num = int(edges.size());
  const int faces_num = faces.size();

  Topology topo;
  build_topology(src, params.use_creases, topo);

  const int dst_verts_num = verts_num + edges_num;
  const int dst_edges_num = 2 * edges_num + 3 * faces_num;
  const int dst_faces_num = 4 * faces_num;
  Mesh *dst = BKE_mesh_new_nomain(dst_verts_num, dst_edges_num, dst_faces_num, dst_faces_num * 3);
  BKE_mesh_copy_parameters_for_eval(dst, &src);

  /* Positions. */
  MutableSpan<float3> dst_positions = dst->vert_positions_for_write();
  threading::parallel_for(IndexRange(verts_num), 2048, [&](const IndexRange range) {
    for (const int v : range) {
      dst_positions[v] = even_vertex_position(topo, edges, positions, v, keep_corners);
    }
  });
  threading::parallel_for(IndexRange(edges_num), 2048, [&](const IndexRange range) {
    for (const int e : range) {
      dst_positions[verts_num + e] = odd_vertex_position(topo, edges, positions, e);
    }
  });

  /* Edges: both halves of every old edge, then three inner edges per triangle. */
  MutableSpan<int2> dst_edges = dst->edges_for_write();
  threading::parallel_for(IndexRange(edges_num), 4096, [&](const IndexRange range) {
    for (const int e : range) {
      dst_edges[2 * e] = int2(edges[e][0], verts_num + e);
      dst_edges[2 * e + 1] = int2(verts_num + e, edges[e][1]);
    }
  });

  offset_indices::fill_constant_group_size(3, 0, dst->face_offsets_for_write());
  MutableSpan<int> dst_corner_verts = dst->corner_verts_for_write();
  MutableSpan<int> dst_corner_edges = dst->corner_edges_for_write();
  /* For corner attributes: the source corners each new corner copies or averages. */
  Array<int2> corner_sources(dst_faces_num * 3);

  threading::parallel_for(IndexRange(faces_num), 2048, [&](const IndexRange range) {
    for (const int t : range) {
      const IndexRange tri = faces[t];
      const int c0 = tri[0], c1 = tri[1], c2 = tri[2];
      const int a = corner_verts[c0], b = corner_verts[c1], c = corner_verts[c2];
      const int e_ab = corner_edges[c0], e_bc = corner_edges[c1], e_ca = corner_edges[c2];
      const int m_ab = verts_num + e_ab, m_bc = verts_num + e_bc, m_ca = verts_num + e_ca;
      auto half = [&](const int edge, const int v) {
        return 2 * edge + ((edges[edge][0] == v) ? 0 : 1);
      };
      const int inner = 2 * edges_num + 3 * t;
      const int i0 = inner, i1 = inner + 1, i2 = inner + 2;
      dst_edges[i0] = int2(m_ab, m_ca);
      dst_edges[i1] = int2(m_ab, m_bc);
      dst_edges[i2] = int2(m_bc, m_ca);

      const int3 child_verts[4] = {
          {a, m_ab, m_ca}, {m_ab, b, m_bc}, {m_ca, m_bc, c}, {m_ab, m_bc, m_ca}};
      const int3 child_edges[4] = {{half(e_ab, a), i0, half(e_ca, a)},
                                   {half(e_ab, b), half(e_bc, b), i1},
                                   {i2, half(e_bc, c), half(e_ca, c)},
                                   {i1, i2, i0}};
      const int2 at_a(c0, -1), at_b(c1, -1), at_c(c2, -1);
      const int2 at_ab(c0, c1), at_bc(c1, c2), at_ca(c2, c0);
      const int2 child_sources[4][3] = {{at_a, at_ab, at_ca},
                                        {at_ab, at_b, at_bc},
                                        {at_ca, at_bc, at_c},
                                        {at_ab, at_bc, at_ca}};
      for (int k = 0; k < 4; k++) {
        const int base = 12 * t + 3 * k;
        for (int j = 0; j < 3; j++) {
          dst_corner_verts[base + j] = child_verts[k][j];
          dst_corner_edges[base + j] = child_edges[k][j];
          corner_sources[base + j] = child_sources[k][j];
        }
      }
    }
  });

  /* Sources for the other domains. */
  Array<int2> vert_sources(dst_verts_num);
  Array<int2> edge_sources(dst_edges_num);
  Array<int2> face_sources(dst_faces_num);
  threading::parallel_for(IndexRange(dst_verts_num), 4096, [&](const IndexRange range) {
    for (const int v : range) {
      vert_sources[v] = (v < verts_num) ? int2(v, -1) : edges[v - verts_num];
    }
  });
  threading::parallel_for(IndexRange(dst_edges_num), 4096, [&](const IndexRange range) {
    for (const int e : range) {
      edge_sources[e] = (e < 2 * edges_num) ? int2(e / 2, -1) : int2(-1);
    }
  });
  threading::parallel_for(IndexRange(dst_faces_num), 4096, [&](const IndexRange range) {
    for (const int f : range) {
      face_sources[f] = int2(f / 4, -1);
    }
  });

  /* Generic attributes. Creases are written below since they get less sharp every level. */
  const bke::AttributeAccessor src_attributes = src.attributes();
  bke::MutableAttributeAccessor dst_attributes = dst->attributes_for_write();
  Vector<StringRef> skip = {"position", ".edge_verts", ".corner_vert", ".corner_edge",
                            "custom_normal"};
  if (params.use_creases) {
    skip.append("crease_edge");
    skip.append("crease_vert");
  }
  for (bke::AttributeTransferData &attribute : bke::retrieve_attributes_for_transfer(
           src_attributes,
           dst_attributes,
           {bke::AttrDomain::Point,
            bke::AttrDomain::Edge,
            bke::AttrDomain::Face,
            bke::AttrDomain::Corner},
           bke::attribute_filter_from_skip_ref(skip)))
  {
    const Span<int2> sources = [&]() -> Span<int2> {
      switch (attribute.meta_data.domain) {
        case bke::AttrDomain::Point:
          return vert_sources;
        case bke::AttrDomain::Edge:
          return edge_sources;
        case bke::AttrDomain::Face:
          return face_sources;
        default:
          return corner_sources;
      }
    }();
    bke::attribute_math::to_static_type(attribute.dst.span.type(), [&]<typename T>() {
      if constexpr (!std::is_same_v<T, std::string>) {
        transfer_values<T>(
            attribute.src.typed<T>(), sources, attribute.dst.span.typed<T>(), true);
      }
    });
    attribute.dst.finish();
  }

  if (params.use_creases) {
    /* Creases lose one unit of sharpness per level (semi-sharp creases). */
    if (src_attributes.contains("crease_edge")) {
      bke::SpanAttributeWriter<float> crease = dst_attributes.lookup_or_add_for_write_span<float>(
          "crease_edge", bke::AttrDomain::Edge);
      threading::parallel_for(IndexRange(dst_edges_num), 4096, [&](const IndexRange range) {
        for (const int e : range) {
          if (e < 2 * edges_num) {
            const float sharpness = topo.edge_sharpness[e / 2];
            crease.span[e] = (sharpness >= SHARPNESS_INFINITE) ?
                                 0.0f :
                                 sharpness_to_crease(sharpness - 1.0f);
          }
          else {
            crease.span[e] = 0.0f;
          }
        }
      });
      /* Borders: keep the user's value, they are sharp anyway. */
      const VArraySpan<float> src_crease = *src_attributes.lookup_or_default<float>(
          "crease_edge", bke::AttrDomain::Edge, 0.0f);
      for (const int e : IndexRange(edges_num)) {
        if (topo.edge_sharpness[e] >= SHARPNESS_INFINITE) {
          crease.span[2 * e] = crease.span[2 * e + 1] = src_crease[e];
        }
      }
      crease.finish();
    }
    if (src_attributes.contains("crease_vert")) {
      bke::SpanAttributeWriter<float> crease = dst_attributes.lookup_or_add_for_write_span<float>(
          "crease_vert", bke::AttrDomain::Point);
      threading::parallel_for(IndexRange(dst_verts_num), 4096, [&](const IndexRange range) {
        for (const int v : range) {
          crease.span[v] = (v < verts_num) ?
                               sharpness_to_crease(topo.vert_sharpness[v] - 1.0f) :
                               0.0f;
        }
      });
      crease.finish();
    }
  }

  /* Original indices, so edit mode can map the result back to the cage. */
  if (const int *src_index = static_cast<const int *>(
          CustomData_get_layer(&src.vert_data, CD_ORIGINDEX)))
  {
    int *dst_index = static_cast<int *>(
        CustomData_add_layer(&dst->vert_data, CD_ORIGINDEX, CD_CONSTRUCT, dst_verts_num));
    for (const int v : IndexRange(dst_verts_num)) {
      dst_index[v] = (v < verts_num) ? src_index[v] : ORIGINDEX_NONE;
    }
  }
  if (const int *src_index = static_cast<const int *>(
          CustomData_get_layer(&src.edge_data, CD_ORIGINDEX)))
  {
    int *dst_index = static_cast<int *>(
        CustomData_add_layer(&dst->edge_data, CD_ORIGINDEX, CD_CONSTRUCT, dst_edges_num));
    for (const int e : IndexRange(dst_edges_num)) {
      dst_index[e] = (e < 2 * edges_num) ? src_index[e / 2] : ORIGINDEX_NONE;
    }
  }
  if (const int *src_index = static_cast<const int *>(
          CustomData_get_layer(&src.face_data, CD_ORIGINDEX)))
  {
    int *dst_index = static_cast<int *>(
        CustomData_add_layer(&dst->face_data, CD_ORIGINDEX, CD_CONSTRUCT, dst_faces_num));
    for (const int f : IndexRange(dst_faces_num)) {
      dst_index[f] = src_index[f / 4];
    }
  }

  /* Edges on the original mesh: both halves of such an edge are too. */
  if (params.use_optimal_display) {
    BitVector<> display(dst_edges_num, false);
    for (const int e : IndexRange(edges_num)) {
      if (r_display_edges[e]) {
        display[2 * e].set();
        display[2 * e + 1].set();
      }
    }
    r_display_edges = std::move(display);
  }

  if (is_last_level && params.use_limit_surface) {
    /* Move the final vertices onto the limit surface. Needs the topology of the new mesh. */
    Topology dst_topo;
    build_topology(*dst, params.use_creases, dst_topo);
    const Array<float3> level_positions(dst_positions.as_span());
    const Span<int2> new_edges = dst->edges();
    threading::parallel_for(IndexRange(dst_verts_num), 2048, [&](const IndexRange range) {
      for (const int v : range) {
        dst_positions[v] = limit_vertex_position(
            dst_topo, new_edges, level_positions, v, keep_corners);
      }
    });
  }

  return dst;
}

Mesh *mesh_subdivide_loop(const Mesh &mesh,
                          const LoopSubdivideParams &params,
                          std::string &r_error)
{
  if (params.levels <= 0 || mesh.faces_num == 0) {
    return nullptr;
  }

  /* Loop subdivision works on triangles: triangulate other faces first. */
  const Mesh *current = &mesh;
  Mesh *owned = nullptr;
  bool has_non_triangles = false;
  const OffsetIndices<int> faces = mesh.faces();
  for (const int face : faces.index_range()) {
    if (faces[face].size() != 3) {
      has_non_triangles = true;
      break;
    }
  }
  if (has_non_triangles) {
    if (std::optional<Mesh *> triangulated = mesh_triangulate(mesh,
                                                              IndexMask(mesh.faces_num),
                                                              TriangulateNGonMode::Beauty,
                                                              TriangulateQuadMode::Beauty,
                                                              {}))
    {
      owned = *triangulated;
      current = owned;
    }
  }

  const int64_t final_faces = int64_t(current->faces_num) << (2 * params.levels);
  if (final_faces > 20000000) {
    r_error = "Too many faces: Loop subdivision would make more than 20 million triangles";
    if (owned) {
      BKE_id_free(nullptr, owned);
    }
    return nullptr;
  }

  /* Edges that lie on edges of the original mesh, for Optimal Display. */
  BitVector<> display_edges;
  if (params.use_optimal_display) {
    Map<uint64_t, int> original;
    for (const int2 &edge : mesh.edges()) {
      original.add(edge_key(edge[0], edge[1]), 0);
    }
    const Span<int2> edges = current->edges();
    display_edges.resize(edges.size(), false);
    for (const int e : edges.index_range()) {
      if (original.contains(edge_key(edges[e][0], edges[e][1]))) {
        display_edges[e].set();
      }
    }
  }

  /* Keep Corners: border vertices with a single face on the original mesh. Vertex indices stay
   * the same through triangulation and every level (new vertices are added after them). */
  Array<bool> keep_corners;
  if (params.preserve_corners) {
    keep_corners.reinitialize(mesh.verts_num);
    Array<int> face_count(mesh.verts_num, 0);
    for (const int vert : mesh.corner_verts()) {
      face_count[vert]++;
    }
    for (const int v : IndexRange(mesh.verts_num)) {
      keep_corners[v] = (face_count[v] == 1);
    }
  }

  for (int level = 0; level < params.levels; level++) {
    Mesh *next = subdivide_level(
        *current, params, keep_corners, level + 1 == params.levels, display_edges);
    if (owned) {
      BKE_id_free(nullptr, owned);
    }
    owned = next;
    current = next;
  }

  if (params.use_optimal_display) {
    owned->runtime->subsurf_optimal_display_edges = std::move(display_edges);
  }
  return owned;
}

}  // namespace blender::geometry
