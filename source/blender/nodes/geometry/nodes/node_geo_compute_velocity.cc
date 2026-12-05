/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Albos build: the Compute Velocity node. Stores how fast each point moves (units per second)
 * in its "velocity" attribute, from where it was on the previous frame: the movement made by
 * Geometry Nodes and, optionally, by the object's own animation. Points are matched by their
 * "id" attribute, or by index when there is none. See node_geo_albos_point_history.hh. */

#include "BKE_curves.hh"
#include "BKE_mesh.hh"

#include "node_geo_albos_point_history.hh"

namespace blender::nodes::node_geo_compute_velocity_cc {

namespace history = albos_point_history;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::PointCloud,
                       GeometryComponent::Type::Curve})
      .description("Points, mesh vertices or curve points to measure");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Object Motion"_ustr)
      .default_value(true)
      .description("Count the object's own movement (its animated location, rotation and "
                   "scale) too, not only what Geometry Nodes moves");
}

static void compute_velocity(GeometryComponent &component,
                             const GeoNodeExecParams &params,
                             const history::Clock &clock,
                             const float4x4 &to_world)
{
  const int n = component.attribute_domain_size(bke::AttrDomain::Point);
  if (n == 0) {
    return;
  }
  const std::optional<ComputeContextHash> key = history::history_key(
      params, "albos_compute_velocity", int(component.type()));
  if (!key) {
    return;
  }
  Array<float3> positions(n);
  component.attributes()->lookup<float3>("position", bke::AttrDomain::Point).varray.materialize(
      positions);
  std::shared_ptr<history::Sample> now = history::make_sample(
      clock.time, to_world, positions, *component.attributes());
  const history::Sample &current = *now;
  const Vector<history::SamplePtr> samples = history::update_history(
      *key, std::move(now), clock, 2.0 * clock.frame);

  bke::MutableAttributeAccessor attributes = *component.attributes_for_write();
  if (samples.size() < 2) {
    /* Not known yet (the first frame): keep a velocity the points already have. */
    if (!attributes.contains("velocity")) {
      attributes.add<float3>(
          "velocity", bke::AttrDomain::Point, bke::AttributeInitVArray(VArray<float3>::from_single(float3(0.0f), n)));
    }
    return;
  }
  const history::Sample &before = *samples[samples.size() - 2];
  const Array<int> indices = history::match_points(current, before);
  const float inv_dt = float(1.0 / (current.time - before.time));
  const float4x4 to_local = math::invert(to_world);

  attributes.remove("velocity");
  bke::SpanAttributeWriter<float3> velocity =
      attributes.lookup_or_add_for_write_only_span<float3>("velocity", bke::AttrDomain::Point);
  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const int j = indices[i];
      if (j < 0) {
        velocity.span[i] = float3(0.0f);
        continue;
      }
      const float3 now_world = math::transform_point(to_world, positions[i]);
      const float3 then_world = math::transform_point(before.to_world, before.positions[j]);
      velocity.span[i] = math::transform_direction(to_local, (now_world - then_world) * inv_dt);
    }
  });
  velocity.finish();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  const bool object_motion = params.extract_input<bool>("Object Motion"_ustr);
  const std::optional<history::Clock> clock = history::scene_clock(params);
  if (!clock) {
    params.set_output("Geometry"_ustr, std::move(geometry));
    return;
  }
  const Object *self = params.self_object();
  const float4x4 to_world = (object_motion && self) ? self->object_to_world() :
                                                      float4x4::identity();
  for (const GeometryComponent::Type type : {GeometryComponent::Type::Mesh,
                                             GeometryComponent::Type::PointCloud,
                                             GeometryComponent::Type::Curve})
  {
    if (geometry.has(type)) {
      compute_velocity(geometry.get_component_for_write(type), params, *clock, to_world);
    }
  }
  if (geometry.has_instances()) {
    params.error_message_add(NodeWarningType::Info,
                             TIP_("Instances are skipped: realize them first"));
  }
  params.set_output("Geometry"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeComputeVelocity"_ustr);
  ntype.ui_name = "Compute Velocity";
  ntype.ui_description =
      "Store how fast each point moves in its \"velocity\" attribute (units per second), from "
      "where it was on the previous frame. Play the animation forward, like a simulation";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_compute_velocity_cc
