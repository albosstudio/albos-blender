/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <mutex>

#include "BLI_listbase_iterator.hh"
#include "BLI_math_constants.h"
#include "BLI_math_vector.hh"

#include "BLT_translation.hh"

#include "DNA_object_types.h"

#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_mesh_remesh_voxel.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_mesh_remesh_triangle.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_remesh_cc {

enum class RemeshMode {
  Triangle = 0,
  Voxel = 1,
};

static const EnumPropertyItem mode_items[] = {
    {int(RemeshMode::Triangle),
     "TRIANGLE",
     0,
     N_("Triangle"),
     N_("Evenly sized, near-equilateral triangles that follow the original surface")},
    {int(RemeshMode::Voxel),
     "VOXEL",
     0,
     N_("Voxel"),
     N_("Rebuild the volume of the mesh as a new closed surface")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh to rebuild");
  b.add_output<decl::Geometry>("Mesh"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(RemeshMode::Triangle)
      .static_items(mode_items)
      .optional_label();

  b.add_input<decl::Float>("Edge Length"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .usage_by_single_menu(int(RemeshMode::Triangle))
      .description("Target length of the triangle edges. Lower values give more triangles");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(10)
      .min(0)
      .max(100)
      .usage_by_single_menu(int(RemeshMode::Triangle))
      .description("Number of refinement passes. More passes give more even triangles");
  b.add_input<decl::Float>("Smoothing"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_single_menu(int(RemeshMode::Triangle))
      .description(
          "How strongly vertices are relaxed along the surface each pass. The surface itself is "
          "not smoothed");
  b.add_input<decl::Bool>("Keep Sharp Edges"_ustr)
      .default_value(true)
      .usage_by_single_menu(int(RemeshMode::Triangle))
      .description("Keep edges marked sharp and edges sharper than the Sharp Angle");
  b.add_input<decl::Float>("Sharp Angle"_ustr)
      .default_value(DEG2RADF(30.0f))
      .min(0.0f)
      .max(float(M_PI))
      .subtype(PROP_ANGLE)
      .usage_by_bool("Keep Sharp Edges"_ustr, true)
      .description("Edges whose faces meet at a sharper angle than this are kept");
  b.add_input<decl::Bool>("Hard Edges"_ustr)
      .default_value(false)
      .hide_value()
      .evaluated_geometry_field()
      .usage_by_single_menu(int(RemeshMode::Triangle))
      .description("Edges to keep as lines, whatever the other settings");

  b.add_input<decl::Float>("Voxel Size"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .usage_by_single_menu(int(RemeshMode::Voxel))
      .description("Size of the voxels. Lower values keep finer details");
  b.add_input<decl::Float>("Adaptivity"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description(
          "Smaller faces where the surface curves, larger ones where it is flat. In Triangle "
          "mode, Edge Length is the length on flat parts");
}

/** Rough count of the voxels the narrow band around the surface needs, to refuse sizes that
 * would run out of memory. */
static double estimated_surface_voxels(const Mesh &mesh, const float voxel_size)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  double area = 0.0;
  for (const int3 &tri : mesh.corner_tris()) {
    const float3 &a = positions[corner_verts[tri[0]]];
    const float3 &b = positions[corner_verts[tri[1]]];
    const float3 &c = positions[corner_verts[tri[2]]];
    area += 0.5 * double(math::length(math::cross(b - a, c - a)));
  }
  return area / (double(voxel_size) * double(voxel_size));
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  const RemeshMode mode = params.extract_input<RemeshMode>("Mode"_ustr);

  std::mutex error_mutex;
  std::string error;
  auto report = [&](const std::string &message) {
    std::scoped_lock lock(error_mutex);
    if (error.empty()) {
      error = message;
    }
  };

  if (mode == RemeshMode::Triangle) {
    geometry::TriangleRemeshParams remesh_params;
    remesh_params.edge_length = params.extract_input<float>("Edge Length"_ustr);
    remesh_params.iterations = params.extract_input<int>("Iterations"_ustr);
    remesh_params.smoothing = params.extract_input<float>("Smoothing"_ustr);
    remesh_params.keep_sharp = params.extract_input<bool>("Keep Sharp Edges"_ustr);
    remesh_params.sharp_angle = params.extract_input<float>("Sharp Angle"_ustr);
    remesh_params.adaptivity = params.extract_input<float>("Adaptivity"_ustr);
    const Field<bool> hard_field = params.extract_input<Field<bool>>("Hard Edges"_ustr);

    geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry) {
      const Mesh *mesh = geometry.get_mesh();
      if (mesh == nullptr || mesh->faces_num == 0) {
        return;
      }
      /* Hard Edges, per edge of this mesh. */
      const bke::MeshFieldContext field_context{*mesh, AttrDomain::Edge};
      fn::FieldEvaluator evaluator{field_context, mesh->edges_num};
      evaluator.add(hard_field);
      evaluator.evaluate();
      const VArray<bool> hard_varray = evaluator.get_evaluated<bool>(0);
      Array<bool> hard_edges;
      geometry::TriangleRemeshParams mesh_params = remesh_params;
      if (!(hard_varray.is_single() && !hard_varray.get_internal_single())) {
        hard_edges.reinitialize(mesh->edges_num);
        hard_varray.materialize(hard_edges);
        mesh_params.hard_edges = hard_edges;
      }

      std::string mesh_error;
      Mesh *result = geometry::mesh_remesh_triangle(*mesh, mesh_params, mesh_error);
      if (result == nullptr) {
        report(mesh_error);
        return;
      }
      geometry.replace_mesh(result);
    });
  }
  else {
    const float voxel_size = params.extract_input<float>("Voxel Size"_ustr);
    const float adaptivity = params.extract_input<float>("Adaptivity"_ustr);
    if (!(voxel_size > 0.0f)) {
      params.error_message_add(NodeWarningType::Error, TIP_("Voxel Size must be greater than 0"));
      params.set_output("Mesh"_ustr, std::move(geometry_set));
      return;
    }
    geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry) {
      const Mesh *mesh = geometry.get_mesh();
      if (mesh == nullptr || mesh->faces_num == 0) {
        return;
      }
      if (estimated_surface_voxels(*mesh, voxel_size) > 2.0e8) {
        report(TIP_("Voxel Size is too small for this mesh"));
        return;
      }
      Mesh *result = BKE_mesh_remesh_voxel(
          mesh, voxel_size, adaptivity, 0.0f, static_cast<ReportList *>(nullptr));
      if (result == nullptr) {
        report(TIP_("Voxel remeshing failed"));
        return;
      }
      bke::mesh_remesh_reproject_attributes(*mesh, *result);
      /* The reprojection may already have copied the vertex group names. */
      result->vertex_group_names.free_no_destruct();
      BKE_mesh_copy_parameters_for_eval(result, mesh);
      geometry.replace_mesh(result);
    });
  }

  if (!error.empty()) {
    params.error_message_add(NodeWarningType::Error, error);
  }
  params.set_output("Mesh"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static blender::bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRemesh"_ustr, std::nullopt);
  ntype.ui_name = "Remesh";
  ntype.ui_description =
      "Rebuild a mesh with new, even topology: evenly sized triangles that follow the surface, "
      "or a closed voxel surface";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = bke::NodeWidth::_180;
  blender::bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_remesh_cc
