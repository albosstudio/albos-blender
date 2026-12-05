/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Albos build: the Trail node. Each point gets a trail of copies where it was on earlier
 * frames: Trail Length points in all (the point itself first), Increment frames apart (between
 * two frames, positions are blended). The result is points, or each trail joined into a curve
 * or a line of mesh edges. Trail points keep their point's attributes, plus "trail_index"
 * (0 is the point itself) and "trail_factor" (0 at the point, 1 at the end of its trail).
 * Includes the object's own movement when asked, matches points by "id" (or index), and needs
 * the frames played forward. See node_geo_albos_point_history.hh. */

#include "BKE_curves.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "GEO_join_geometries.hh"

#include "node_geo_albos_point_history.hh"

namespace blender::nodes::node_geo_trail_cc {

namespace history = albos_point_history;

enum class TrailResult {
  Points = 0,
  Curves = 1,
  MeshLines = 2,
};

static EnumPropertyItem result_items[] = {
    {int(TrailResult::Points), "POINTS", 0, N_("Points"), N_("The trail points on their own")},
    {int(TrailResult::Curves),
     "CURVES",
     0,
     N_("Curves"),
     N_("Each trail joined into a curve, starting at its point")},
    {int(TrailResult::MeshLines),
     "MESH_LINES",
     0,
     N_("Mesh Lines"),
     N_("Each trail joined into a line of mesh edges, starting at its point")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::PointCloud,
                       GeometryComponent::Type::Curve})
      .description("Moving points, mesh vertices or curve points to give trails");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Menu>("Result"_ustr)
      .static_items(result_items)
      .optional_label()
      .description("Points, or each trail joined into a curve or a mesh line");
  b.add_input<decl::Int>("Trail Length"_ustr)
      .default_value(6)
      .min(1)
      .max(1000)
      .description("Points in each trail, the point itself included");
  b.add_input<decl::Float>("Increment"_ustr)
      .default_value(1.0f)
      .min(0.01f)
      .max(100.0f)
      .description("Frames between trail points. Below 1 the points sit between frames, for "
                   "smoother, shorter trails");
  b.add_input<decl::Bool>("Object Motion"_ustr)
      .default_value(true)
      .description("Trails also follow the object's own movement (its animated location, "
                   "rotation and scale), not only what Geometry Nodes moves");
}

/** Trail points for one component's points: trail_length per point, one point's together. */
static PointCloud *trail_points(const GeometryComponent &component,
                                const GeoNodeExecParams &params,
                                const history::Clock &clock,
                                const float4x4 &to_world,
                                const int trail_length,
                                const float increment)
{
  const int n = component.attribute_domain_size(bke::AttrDomain::Point);
  const std::optional<ComputeContextHash> key = history::history_key(
      params, "albos_trail", int(component.type()));
  if (n == 0 || !key) {
    return nullptr;
  }
  const bke::AttributeAccessor src_attributes = *component.attributes();
  Array<float3> positions(n);
  src_attributes.lookup<float3>("position", bke::AttrDomain::Point).varray.materialize(positions);
  std::shared_ptr<history::Sample> now = history::make_sample(
      clock.time, to_world, positions, src_attributes);
  const history::Sample &current = *now;
  const double step = double(increment) * clock.frame;
  const Vector<history::SamplePtr> samples = history::update_history(
      *key, std::move(now), clock, double(trail_length - 1) * step);

  /* Where each point is in every earlier sample (the last one is now). */
  Array<Array<int>> matches(samples.size());
  threading::parallel_for(samples.index_range(), 1, [&](const IndexRange range) {
    for (const int s : range) {
      matches[s] = history::match_points(current, *samples[s]);
    }
  });

  const int total = n * trail_length;
  PointCloud *pointcloud = BKE_pointcloud_new_nomain(total);
  bke::MutableAttributeAccessor dst_attributes = pointcloud->attributes_for_write();
  {
    Array<int> sources(total);
    threading::parallel_for(IndexRange(n), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        sources.as_mutable_span().slice(i * trail_length, trail_length).fill(i);
      }
    });
    bke::gather_attributes(src_attributes,
                           bke::AttrDomain::Point,
                           bke::AttrDomain::Point,
                           bke::attribute_filter_from_skip_ref({"position"}),
                           sources.as_span(),
                           dst_attributes);
  }

  const float4x4 to_local = math::invert(to_world);
  MutableSpan<float3> dst_positions = pointcloud->positions_for_write();
  bke::SpanAttributeWriter<int> trail_index =
      dst_attributes.lookup_or_add_for_write_only_span<int>("trail_index", bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> trail_factor =
      dst_attributes.lookup_or_add_for_write_only_span<float>("trail_factor",
                                                              bke::AttrDomain::Point);
  const int last = samples.size() - 1;

  threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
    for (const int i : range) {
      /* Where point i was in sample s, in world space, if it was there. */
      auto world_at = [&](const int s, float3 &r_position) {
        const int j = matches[s][i];
        if (j < 0) {
          return false;
        }
        r_position = math::transform_point(samples[s]->to_world, samples[s]->positions[j]);
        return true;
      };
      float3 latest = math::transform_point(to_world, positions[i]);
      int s = last;
      for (const int k : IndexRange(trail_length)) {
        const int dst = i * trail_length + k;
        trail_index.span[dst] = k;
        trail_factor.span[dst] = trail_length > 1 ? float(k) / float(trail_length - 1) : 0.0f;
        if (k == 0) {
          dst_positions[dst] = positions[i];
          continue;
        }
        const double t = current.time - double(k) * step;
        while (s > 0 && samples[s]->time > t) {
          s--;
        }
        float3 world = latest;
        float3 newer;
        if (samples[s]->time <= t && s < last && world_at(s, world) && world_at(s + 1, newer)) {
          /* Between samples s and s + 1. */
          const double span = samples[s + 1]->time - samples[s]->time;
          const float f = span > 0.0 ? float((t - samples[s]->time) / span) : 0.0f;
          world = math::interpolate(world, newer, f);
        }
        else if (!world_at(s, world)) {
          /* Not there yet that long ago (or no history): the trail stops at its oldest place. */
          world = latest;
        }
        latest = world;
        dst_positions[dst] = math::transform_point(to_local, world);
      }
    }
  });
  trail_index.finish();
  trail_factor.finish();
  return pointcloud;
}

static Curves *points_to_trail_curves(const PointCloud &points, const int trail_length)
{
  const int trails = points.totpoint / trail_length;
  Curves *curves_id = bke::curves_new_nomain(points.totpoint, trails);
  bke::CurvesGeometry &curves = curves_id->geometry.wrap();
  MutableSpan<int> offsets = curves.offsets_for_write();
  threading::parallel_for(offsets.index_range(), 4096, [&](const IndexRange range) {
    for (const int c : range) {
      offsets[c] = c * trail_length;
    }
  });
  curves.fill_curve_types(CURVE_TYPE_POLY);
  bke::copy_attributes(points.attributes(),
                       bke::AttrDomain::Point,
                       bke::AttrDomain::Point,
                       {},
                       curves.attributes_for_write());
  return curves_id;
}

static Mesh *points_to_trail_lines(const PointCloud &points, const int trail_length)
{
  const int trails = points.totpoint / trail_length;
  Mesh *mesh = BKE_mesh_new_nomain(points.totpoint, trails * (trail_length - 1), 0, 0);
  MutableSpan<int2> edges = mesh->edges_for_write();
  threading::parallel_for(IndexRange(trails), 1024, [&](const IndexRange range) {
    for (const int t : range) {
      for (const int k : IndexRange(trail_length - 1)) {
        const int v = t * trail_length + k;
        edges[t * (trail_length - 1) + k] = int2(v, v + 1);
      }
    }
  });
  bke::copy_attributes(points.attributes(),
                       bke::AttrDomain::Point,
                       bke::AttrDomain::Point,
                       bke::attribute_filter_from_skip_ref({"radius"}),
                       mesh->attributes_for_write());
  mesh->tag_positions_changed();
  return mesh;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  const TrailResult result = params.extract_input<TrailResult>("Result"_ustr);
  const int trail_length = std::clamp(params.extract_input<int>("Trail Length"_ustr), 1, 1000);
  const float increment = std::max(params.extract_input<float>("Increment"_ustr), 0.01f);
  const bool object_motion = params.extract_input<bool>("Object Motion"_ustr);
  const std::optional<history::Clock> clock = history::scene_clock(params);
  if (!clock) {
    params.set_output("Geometry"_ustr, GeometrySet());
    return;
  }
  const Object *self = params.self_object();
  const float4x4 to_world = (object_motion && self) ? self->object_to_world() :
                                                      float4x4::identity();
  if (geometry.has_instances()) {
    params.error_message_add(NodeWarningType::Info,
                             TIP_("Instances are skipped: realize them first"));
  }

  Vector<GeometrySet> parts;
  for (const GeometryComponent::Type type : {GeometryComponent::Type::Mesh,
                                             GeometryComponent::Type::PointCloud,
                                             GeometryComponent::Type::Curve})
  {
    if (const GeometryComponent *component = geometry.get_component(type)) {
      if (PointCloud *points = trail_points(
              *component, params, *clock, to_world, trail_length, increment))
      {
        parts.append(GeometrySet::from_pointcloud(points));
      }
    }
  }
  GeometrySet points = parts.size() == 1 ? std::move(parts[0]) :
                                           geometry::join_geometries(parts, {});
  const PointCloud *pointcloud = points.get_pointcloud();
  if (pointcloud == nullptr) {
    params.set_output("Geometry"_ustr, GeometrySet());
    return;
  }
  switch (result) {
    case TrailResult::Points:
      params.set_output("Geometry"_ustr, std::move(points));
      return;
    case TrailResult::Curves:
      params.set_output("Geometry"_ustr,
                        GeometrySet::from_curves(points_to_trail_curves(*pointcloud,
                                                                        trail_length)));
      return;
    case TrailResult::MeshLines:
      params.set_output("Geometry"_ustr,
                        GeometrySet::from_mesh(points_to_trail_lines(*pointcloud, trail_length)));
      return;
  }
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeTrail"_ustr);
  ntype.ui_name = "Trail";
  ntype.ui_description =
      "Give each point a trail of copies where it was on earlier frames, as points, curves or "
      "mesh lines. Play the animation forward, like a simulation";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_trail_cc
