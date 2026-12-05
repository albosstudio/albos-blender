/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Albos build: the Particle Solver node. Inside a Simulation Zone (it reads the zone's time step
 * itself), it moves points by one frame:
 * the Force field (gravity is a force node too), collisions between the particles (with friction,
 * for grains) and with a collider mesh. Particles with a "lifetime" get older ("age") and are
 * removed past it. The heavy work is in geometry/intern/particle_solver.cc. */

#include <mutex>

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_scene_types.h"

#include "BLI_compute_context.hh"
#include "BLI_map.hh"

#include "BKE_pointcloud.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph_query.hh"

#include "BKE_node_legacy_types.hh"
#include "BKE_node_tree_zones.hh"

#include "GEO_particle_solver.hh"
#include "GEO_realize_instances.hh"

#include "NOD_geometry_nodes_lazy_function.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_particle_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Particles (points) to move by one frame: their position, velocity and radius");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  {
    auto &panel = b.add_panel("Solver"_ustr).default_closed(true);
    panel.add_input<decl::Float>("Time Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Speeds the simulation up or slows it down (0.5 is slow motion)");
    panel.add_input<decl::Int>("Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(1000)
        .description("Steps per frame. More steps make piles stiffer and fast particles more "
                     "accurate, but take longer. Frames with fast particles get extra steps "
                     "automatically (up to 4 times this)");
  }
  {
    auto &panel = b.add_panel("Particles"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Activation"_ustr)
        .default_value(true)
        .evaluated_geometry_field({0})
        .description("Which particles move. Inactive ones stay where they are (and others bump "
                     "into them); switch them on later, with a field, to let them go");
    panel.add_input<decl::Float>("Radius"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .evaluated_geometry_field({0})
        .description("Sets the particles' radius during the simulation (it can be animated, or "
                     "a field). 0 keeps each particle's own radius");
  }
  {
    auto &panel = b.add_panel("Forces"_ustr).default_closed(true);
    panel.add_input<decl::Vector>("Force"_ustr)
        .subtype(PROP_ACCELERATION)
        .hide_value()
        .evaluated_geometry_field({0})
        .description("Acceleration for each particle: connect Gravity Force and other force "
                     "nodes here, added together with Combine Forces (evaluated once per frame)");
    panel.add_input<decl::Float>("Air Resistance"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("How quickly the air slows the particles down. With a force pushing them, "
                     "particles settle at a top speed (the force divided by this)");
  }
  {
    /* Albos build: "Grains" (was Particle Collisions), off by default. The toggle keeps the
     * "Self Collision" identifier so older files keep their setting. */
    auto &panel = b.add_panel("Grains"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Grains"_ustr, "Self Collision"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Particles bump into each other instead of passing through, and pile up "
                     "like sand or grains");
    panel.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("How much particles slow each other down when they slide past each other. "
                     "Low flows like sugar, high piles up steeply like wet sand");
    panel.add_input<decl::Float>("Static Friction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Particles that are only gently pushed sideways don't slide at all (resting "
                     "piles stay put). Used when higher than Friction");
  }
  {
    auto &panel = b.add_panel("Colliders"_ustr).default_closed(true);
    panel.add_input<decl::Geometry>("Collider"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Meshes the particles bounce off and rest on. When they move, they push "
                     "and carry the particles (a velocity attribute on their points, when there "
                     "is one, says how fast they move)");
    panel.add_input<decl::Float>("Collider Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .description("How much particles slow down sliding along the collider");
    panel.add_input<decl::Float>("Bounce"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How much speed particles keep when they hit the collider");
  }
  {
    auto &panel = b.add_panel("Viscosity"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Viscosity"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Particles drag the ones around them along: thick, syrupy flow");
    panel.add_input<decl::Float>("Strength"_ustr, "Viscosity Strength"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_panel_toggle()
        .description("How much each particle takes on the speed of the particles around it, "
                     "per frame. 1 moves them together like a thick paste");
  }
  {
    auto &panel = b.add_panel("Surface"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Surface"_ustr, "Use Surface"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Keep the particles on a mesh's surface");
    panel.add_input<decl::Geometry>("Mesh"_ustr, "Surface Mesh"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .usage_by_panel_toggle()
        .description("The particles slide over this surface and can't leave it");
  }
  {
    auto &panel = b.add_panel("Advanced"_ustr).default_closed(true);
    panel.add_input<decl::Int>("Constraint Iterations"_ustr)
        .default_value(4)
        .min(1)
        .max(100)
        .description("Collision passes per step. More passes pack particles tighter and make "
                     "tall piles squash less, but take longer");
    panel.add_input<decl::Float>("Max Speed"_ustr)
        .default_value(100.0f)
        .min(0.0f)
        .subtype(PROP_VELOCITY)
        .description("No particle goes faster than this, so nothing can explode. 0 for no limit");
  }
}

/** Where each Particle Solver's collider was at its last step, to tell how fast it moves. */
struct ColliderMemory {
  double time = 0.0;
  Array<float3> positions;
};

static std::mutex memory_mutex;
static Map<ComputeContextHash, ColliderMemory> &collider_memory()
{
  static Map<ComputeContextHash, ColliderMemory> memory;
  return memory;
}

/**
 * How fast each collider vertex moves: its velocity attribute, or else how far it moved since
 * this node's previous step (when that was one Delta Time ago). Empty when it doesn't move or
 * isn't known yet (the first step).
 */
static Array<float3> collider_velocities(const GeoNodeExecParams &params,
                                         const Mesh &mesh,
                                         const float delta_time,
                                         const float time_scale)
{
  if (const bke::AttributeReader<float3> attribute = mesh.attributes().lookup<float3>(
          "velocity", bke::AttrDomain::Point))
  {
    Array<float3> velocities(mesh.verts_num);
    attribute.varray.materialize(velocities);
    return velocities;
  }
  const GeoNodesUserData *user_data = params.user_data();
  const Depsgraph *depsgraph = params.depsgraph();
  if (user_data == nullptr || user_data->compute_context == nullptr || depsgraph == nullptr) {
    return {};
  }
  const Scene *scene = DEG_get_input_scene(depsgraph);
  const double fps = double(scene->r.frs_sec) / double(scene->r.frs_sec_base);
  const double time = double(BKE_scene_ctime_get(scene)) / fps;
  const Object *self = params.self_object();
  const ComputeContextHash key = ComputeContextHash::from(user_data->compute_context,
                                                          "albos_particle_collider",
                                                          params.node().identifier,
                                                          self ? self->id.session_uid : 0u,
                                                          depsgraph);
  const Span<float3> positions = mesh.vert_positions();
  Array<float3> velocities;
  std::lock_guard lock(memory_mutex);
  Map<ComputeContextHash, ColliderMemory> &memory = collider_memory();
  if (const ColliderMemory *previous = memory.lookup_ptr(key)) {
    const double elapsed = time - previous->time;
    if (previous->positions.size() == positions.size() && elapsed > 0.0 &&
        std::abs(elapsed - double(delta_time)) <= 0.01 * double(delta_time) + 1e-6)
    {
      velocities.reinitialize(positions.size());
      /* In simulation time (Time Scale). */
      const float inv = float(1.0 / (elapsed * double(std::max(time_scale, 1e-6f))));
      const Span<float3> before = previous->positions;
      threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          velocities[i] = (positions[i] - before[i]) * inv;
        }
      });
    }
  }
  if (memory.size() > 256) {
    memory.clear();
  }
  memory.add_overwrite(key, ColliderMemory{time, Array<float3>(positions)});
  return velocities;
}

/**
 * The time step of the Simulation Zone this node is in: 0 on its first frame, none when it isn't
 * in one (or the zone isn't simulating).
 */
static std::optional<float> zone_delta_time(const GeoNodeExecParams &params)
{
  const GeoNodesUserData *user_data = params.user_data();
  if (user_data == nullptr || user_data->call_data->simulation_params == nullptr) {
    return std::nullopt;
  }
  const bke::bNodeTreeZones *zones = params.node().owner_tree().zones();
  if (zones == nullptr) {
    return std::nullopt;
  }
  for (const bke::bNodeTreeZone *zone = zones->get_zone_by_node(params.node().identifier);
       zone != nullptr;
       zone = zone->parent_zone)
  {
    const bNode *output = zone->output_node();
    if (output == nullptr || output->type_legacy != GEO_NODE_SIMULATION_OUTPUT) {
      continue;
    }
    const std::optional<FoundNestedNodeID> found = find_nested_node_id(*user_data,
                                                                        output->identifier);
    if (!found || found->is_in_loop || found->is_in_closure) {
      return std::nullopt;
    }
    SimulationZoneBehavior *behavior = user_data->call_data->simulation_params->get(found->id);
    if (behavior == nullptr) {
      return std::nullopt;
    }
    if (const auto *info = std::get_if<sim_input::UseCache>(&behavior->input)) {
      return info->delta_time;
    }
    return 0.0f;
  }
  return std::nullopt;
}

/* Lifetimes, as the Particle Source gives them: particles with a "lifetime" (in frames, 0 lives
 * forever) get one frame older ("age") every step, and are removed once older than it. */
static void age_particles(GeometrySet &geometry)
{
  PointCloud *pointcloud = geometry.get_pointcloud_for_write();
  bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
  const int n = pointcloud->totpoint;
  Array<float> lifetime(n);
  {
    const bke::AttributeReader<float> reader = attributes.lookup<float>("lifetime",
                                                                         bke::AttrDomain::Point);
    if (!reader) {
      return;
    }
    reader.varray.materialize(lifetime);
  }
  /* The age as a float, whatever type it was stored as. */
  Array<float> age(n, 0.0f);
  if (const bke::AttributeReader<float> reader = attributes.lookup<float>("age",
                                                                          bke::AttrDomain::Point))
  {
    reader.varray.materialize(age);
  }
  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      age[i] += 1.0f;
    }
  });
  attributes.remove("age");
  attributes.add<float>("age",
                        bke::AttrDomain::Point,
                        bke::AttributeInitVArray(VArray<float>::from_span(age.as_span())));

  IndexMaskMemory memory;
  const IndexMask keep = IndexMask::from_predicate(IndexRange(n), memory, [&](const int i) {
    return !(lifetime[i] > 0.0f && age[i] > lifetime[i]);
  });
  if (keep.size() == n) {
    return;
  }
  PointCloud *kept = BKE_pointcloud_new_nomain(int(keep.size()));
  bke::gather_attributes(pointcloud->attributes(),
                         bke::AttrDomain::Point,
                         bke::AttrDomain::Point,
                         {},
                         keep,
                         kept->attributes_for_write());
  geometry.replace_pointcloud(kept);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  GeometrySet collider = params.extract_input<GeometrySet>("Collider"_ustr);
  const Field<float3> force_field = params.extract_input<Field<float3>>("Force"_ustr);
  const Field<bool> activation_field = params.extract_input<Field<bool>>("Activation"_ustr);
  const Field<float> radius_field = params.extract_input<Field<float>>("Radius"_ustr);
  const bool use_surface = params.extract_input<bool>("Use Surface"_ustr);
  GeometrySet surface = params.extract_input<GeometrySet>("Surface Mesh"_ustr);
  const bool use_viscosity = params.extract_input<bool>("Viscosity"_ustr);

  const std::optional<float> zone_dt = zone_delta_time(params);
  if (!zone_dt) {
    params.error_message_add(NodeWarningType::Info,
                             TIP_("Put the Particle Solver inside a Simulation Zone"));
  }
  const float time_scale = std::max(0.0f, params.extract_input<float>("Time Scale"_ustr));

  geometry::ParticleSolverSettings s;
  s.delta_time = zone_dt.value_or(0.0f) * time_scale;
  s.substeps = params.extract_input<int>("Substeps"_ustr);
  s.iterations = params.extract_input<int>("Constraint Iterations"_ustr);
  s.air_drag = params.extract_input<float>("Air Resistance"_ustr);
  s.self_collision = params.extract_input<bool>("Self Collision"_ustr);
  s.friction = params.extract_input<float>("Friction"_ustr);
  s.static_friction = params.extract_input<float>("Static Friction"_ustr);
  s.collider_friction = params.extract_input<float>("Collider Friction"_ustr);
  s.collider_bounce = params.extract_input<float>("Bounce"_ustr);
  s.max_speed = params.extract_input<float>("Max Speed"_ustr);
  s.viscosity = use_viscosity ? params.extract_input<float>("Viscosity Strength"_ustr) : 0.0f;

  PointCloud *pointcloud = geometry.get_pointcloud_for_write();
  if (pointcloud == nullptr || pointcloud->totpoint == 0 || s.delta_time <= 0.0f) {
    params.set_output("Geometry"_ustr, std::move(geometry));
    return;
  }
  const int n = pointcloud->totpoint;

  /* The collider and surface as one mesh each (instances realized). */
  if (collider.has_instances()) {
    collider = geometry::realize_instances(collider, geometry::RealizeInstancesOptions()).geometry;
  }
  const Mesh *collider_mesh = collider.get_mesh();
  const Array<float3> collider_velocity = collider_mesh ?
                                              collider_velocities(params,
                                                                  *collider_mesh,
                                                                  zone_dt.value_or(0.0f),
                                                                  time_scale) :
                                              Array<float3>();
  const Mesh *surface_mesh = nullptr;
  if (use_surface) {
    if (surface.has_instances()) {
      surface = geometry::realize_instances(surface, geometry::RealizeInstancesOptions()).geometry;
    }
    surface_mesh = surface.get_mesh();
  }

  /* Fields, evaluated before anything is written. */
  Array<float3> accelerations;
  Array<bool> active;
  Array<float> radius_override;
  {
    const bke::PointCloudFieldContext context(*pointcloud);
    fn::FieldEvaluator evaluator(context, n);
    evaluator.add(force_field);
    evaluator.add(activation_field);
    evaluator.add(radius_field);
    evaluator.evaluate();
    const VArray<float3> force = evaluator.get_evaluated<float3>(0);
    if (!(force.is_single() && force.get_internal_single() == float3(0.0f))) {
      accelerations.reinitialize(n);
      force.materialize(accelerations);
    }
    const VArray<bool> activation = evaluator.get_evaluated<bool>(1);
    if (!(activation.is_single() && activation.get_internal_single())) {
      active.reinitialize(n);
      activation.materialize(active);
    }
    const VArray<float> radius = evaluator.get_evaluated<float>(2);
    if (!(radius.is_single() && radius.get_internal_single() <= 0.0f)) {
      radius_override.reinitialize(n);
      radius.materialize(radius_override);
    }
  }

  /* Radius: the particles' own, or the override (written back, so they show at that size). */
  Array<float> radii(n);
  if (radius_override.is_empty()) {
    pointcloud->radius().materialize(radii);
  }
  else {
    MutableSpan<float> stored = pointcloud->radius_for_write();
    threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (radius_override[i] > 0.0f) {
          stored[i] = radius_override[i];
        }
        radii[i] = stored[i];
      }
    });
    pointcloud->tag_radii_changed();
  }

  bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
  bke::SpanAttributeWriter<float3> velocities =
      attributes.lookup_or_add_for_write_span<float3>("velocity", bke::AttrDomain::Point);
  if (!velocities) {
    params.error_message_add(NodeWarningType::Error, TIP_("Could not write the velocity attribute"));
    params.set_output("Geometry"_ustr, std::move(geometry));
    return;
  }
  geometry::solve_particles(pointcloud->positions_for_write(),
                            velocities.span,
                            radii,
                            accelerations,
                            collider_mesh,
                            collider_velocity,
                            surface_mesh,
                            active,
                            s);
  velocities.finish();
  pointcloud->tag_positions_changed();
  age_particles(geometry);

  params.set_output("Geometry"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeParticleSolver"_ustr);
  ntype.ui_name = "Particle Solver";
  ntype.ui_description =
      "Move particles by one step, colliding with each other and with meshes. Use it inside a "
      "Simulation Zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_particle_solver_cc
