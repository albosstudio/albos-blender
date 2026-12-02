# SPDX-License-Identifier: GPL-2.0-or-later
# Albos Pyro: Physics tab panels. Layout follows Blender's own physics panels: one main panel
# with collapsible sub-panels.

import bpy
from bpy.types import Panel

from . import engine, ops


class PyroPanel:
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "physics"


def split(layout):
    layout.use_property_split = True
    layout.use_property_decorate = False
    return layout


class SolverSubPanel(PyroPanel):
    bl_parent_id = "PHYSICS_PT_albos_pyro"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return engine.is_solver(context.object)

    def solver(self, context):
        return context.object.albos_pyro.solver


class TogglePanel(SolverSubPanel):
    """A sub-panel with its on/off switch in the header."""
    group = ""

    def data(self, context):
        return getattr(self.solver(context), self.group)

    def draw_header(self, context):
        self.layout.prop(self.data(context), "enable", text="")

    def draw(self, context):
        layout = split(self.layout)
        d = self.data(context)
        layout.active = d.enable
        self.draw_group(layout, d)


class ForcePanel(TogglePanel):
    bl_parent_id = "PHYSICS_PT_albos_pyro_forces"


def draw_points_info(layout, ob, p, context):
    """What a Geometry Nodes source finds on the object's geometry, and what the user still has to turn on."""
    try:
        n, found = engine.point_info(ob, context.evaluated_depsgraph_get())
    except Exception:
        n, found = 0, []
    box = layout.box().column(align=True)
    if n == 0:
        box.label(text="No points in this object's geometry", icon='ERROR')
        return found
    box.label(text=f"{n:,} points", icon='POINTCLOUD_DATA')
    box.label(text="Uses: " + (", ".join(found) if found else "no attributes, the values below"))
    # The values below multiply the attributes, so some must not be 0.
    if "fuel" in found and p.fuel == 0.0:
        box.label(text="Set Fuel above 0 to use the fuel attribute", icon='INFO')
    if "pressure" in found and p.pressure == 0.0:
        box.label(text="Set Pressure to use the pressure attribute", icon='INFO')
    if "color" in found and not p.use_color:
        box.label(text="Turn on Color to use the color attribute", icon='INFO')
    return found


class PHYSICS_PT_albos_pyro(PyroPanel, Panel):
    bl_label = "Pyro"

    @classmethod
    def poll(cls, context):
        ob = context.object
        return ob is not None and ob.type in {'MESH', 'VOLUME'} and ob.albos_pyro.enabled

    def draw(self, context):
        layout = split(self.layout)
        ob = context.object
        p = ob.albos_pyro
        if ob.type == 'VOLUME':
            return  # Everything is in the sub-panels, starting with Main.
        layout.prop(p, "type")
        if p.type == 'SOURCE':
            col = layout.column()
            col.prop(p, "emit_from")
            if p.emit_from == 'SURFACE':
                col.prop(p, "thickness")
            if p.emit_from == 'PARTICLES':
                col.prop_search(p, "particle_system", ob, "particle_systems")
                col.prop(p, "particle_size")
                col.prop(p, "trail_length")
            elif p.emit_from == 'POINTS':
                found = draw_points_info(col, ob, p, context)
                sub = col.column()
                sub.active = "radius" not in found  # Points with a radius use it instead.
                sub.prop(p, "particle_size", text="Point Size")
                col.prop(p, "trail_length")
            else:
                col.prop(p, "subframes")
            col.separator()
            col.prop(p, "density")
            col.prop(p, "temperature")
            col.prop(p, "fuel")
            col.prop(p, "pressure")
            row = col.row(heading="Color")
            row.prop(p, "use_color", text="")
            sub = row.row()
            sub.active = p.use_color
            sub.prop(p, "color", text="")
            if p.use_color and not any(sv.albos_pyro.solver.out_color for sv in engine.solvers(context.scene)):
                col.label(text="Turn on Color in the Pyro object's Cache panel", icon='INFO')
            col.separator()
            col.prop(p, "inherit_velocity")
            col.prop(p, "use_set_velocity")
            sub = col.column()
            sub.active = p.use_set_velocity
            sub.prop(p, "set_velocity")
        elif p.type == 'COLLIDER':
            col = layout.column()
            col.prop(p, "velocity_scale")
            col.prop(p, "invert")
        elif p.type == 'SINK':
            layout.prop(p, "invert")
        if not engine.solvers(context.scene):
            layout.label(text="Add a Pyro object: Add > Volume > Pyro", icon='INFO')


class PHYSICS_PT_albos_pyro_main(SolverSubPanel, Panel):
    bl_label = "Main"
    bl_options = set()

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        col = layout.column()
        col.prop(s, "division_size")
        col.prop(s, "time_scale")
        col.prop(s, "substeps")


class PHYSICS_PT_albos_pyro_boundaries(SolverSubPanel, Panel):
    bl_label = "Boundaries"
    bl_parent_id = "PHYSICS_PT_albos_pyro_main"

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        for label, b in (("X Axis", s.boundary_x), ("Y Axis", s.boundary_y), ("Z Axis", s.boundary_z)):
            col = layout.column(align=True)
            col.prop(b, "mode", text=label)
            if b.mode == 'CLOSED':
                col.prop(b, "side", text=" ")
                col.prop(b, "value", text=" ")


class PHYSICS_PT_albos_pyro_sourcing(SolverSubPanel, Panel):
    bl_label = "Sourcing"

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        col = layout.column(heading="Scale")
        col.prop(s, "density_scale")
        col.prop(s, "temperature_scale")
        col.prop(s, "fuel_scale")
        col.prop(s, "velocity_scale")
        col.prop(s, "pressure_scale")


class PHYSICS_PT_albos_pyro_fields(SolverSubPanel, Panel):
    bl_label = "Fields"

    def draw(self, context):
        pass


def rate_row(layout, data, label):
    row = layout.row(align=True)
    row.prop(data, "enable", text="")
    sub = row.row(align=True)
    sub.active = data.enable
    sub.prop(data, "value", text=label)


class PHYSICS_PT_albos_pyro_density(SolverSubPanel, Panel):
    bl_label = "Density"
    bl_parent_id = "PHYSICS_PT_albos_pyro_fields"

    def draw(self, context):
        s = self.solver(context)
        col = self.layout.column(align=True)
        rate_row(col, s.dissipation, "Dissipation")
        rate_row(col, s.density_diffusion, "Diffusion")


class PHYSICS_PT_albos_pyro_temperature(SolverSubPanel, Panel):
    bl_label = "Temperature"
    bl_parent_id = "PHYSICS_PT_albos_pyro_fields"

    def draw(self, context):
        s = self.solver(context)
        col = self.layout.column(align=True)
        rate_row(col, s.cooling, "Cooling Rate")
        rate_row(col, s.temperature_diffusion, "Diffusion")


class PHYSICS_PT_albos_pyro_forces(SolverSubPanel, Panel):
    bl_label = "Forces"

    def draw(self, context):
        pass


class PHYSICS_PT_albos_pyro_buoyancy(ForcePanel, Panel):
    bl_label = "Buoyancy"
    bl_options = set()
    group = "buoyancy"

    def draw_group(self, layout, d):
        layout.prop(d, "direction")
        layout.prop(d, "temperature")
        layout.prop(d, "density")


class PHYSICS_PT_albos_pyro_wind(ForcePanel, Panel):
    bl_label = "Wind"
    group = "wind"

    def draw_group(self, layout, d):
        layout.prop(d, "model")
        layout.prop(d, "direction")
        layout.prop(d, "strength")
        sub = layout.column()
        sub.active = d.model == 'ACCELERATION'
        sub.prop(d, "acceleration")


def control_rows(layout, d):
    layout.prop(d, "control_field")
    if d.control_field != 'NONE':
        col = layout.column(align=True)
        col.prop(d, "control_min")
        col.prop(d, "control_max")


class PHYSICS_PT_albos_pyro_turbulence(ForcePanel, Panel):
    bl_label = "Turbulence"
    group = "turbulence"

    def draw_group(self, layout, d):
        layout.prop(d, "strength")
        layout.prop(d, "swirl_size")
        layout.prop(d, "speed")
        layout.separator()
        layout.prop(d, "threshold")
        control_rows(layout, d)


class PHYSICS_PT_albos_pyro_disturbance(ForcePanel, Panel):
    bl_label = "Disturbance"
    group = "disturbance"

    def draw_group(self, layout, d):
        layout.prop(d, "strength")
        layout.prop(d, "operation")
        layout.prop(d, "block_scale")
        layout.prop(d, "speed")
        layout.separator()
        layout.prop(d, "threshold_field")
        sub = layout.column()
        sub.active = d.threshold_field != 'NONE'
        sub.prop(d, "threshold")
        layout.separator()
        layout.prop(d, "use_control")
        if d.use_control:
            layout.prop(d, "control_field")
            col = layout.column(align=True)
            col.prop(d, "control_min")
            col.prop(d, "control_max")


class PHYSICS_PT_albos_pyro_confinement(ForcePanel, Panel):
    bl_label = "Confinement"
    group = "confinement"

    def draw_group(self, layout, d):
        layout.prop(d, "strength")


class PHYSICS_PT_albos_pyro_drag(ForcePanel, Panel):
    bl_label = "Drag"
    group = "drag"

    def draw_group(self, layout, d):
        layout.prop(d, "coefficient")


class PHYSICS_PT_albos_pyro_viscosity(ForcePanel, Panel):
    bl_label = "Viscosity"
    group = "viscosity"

    def draw_group(self, layout, d):
        layout.prop(d, "strength")


class PHYSICS_PT_albos_pyro_combustion(TogglePanel, Panel):
    bl_label = "Combustion"
    bl_parent_id = "PHYSICS_PT_albos_pyro_fields"
    group = "combustion"

    def draw_group(self, layout, d):
        layout.prop(d, "ignition")
        layout.prop(d, "burn_rate")
        layout.prop(d, "inefficiency")
        layout.separator()
        col = layout.column(heading="Output")
        col.prop(d, "heat")
        col.prop(d, "expansion")
        col.prop(d, "smoke")
        layout.separator()
        layout.prop(d, "flame_lifespan")


class PHYSICS_PT_albos_pyro_cache(SolverSubPanel, Panel):
    bl_label = "Cache"

    def draw(self, context):
        layout = split(self.layout)
        ob = context.object
        s = self.solver(context)
        layout.prop(s, "cache_directory")
        layout.prop(s, "cache_type")
        col = layout.column(heading="Fields")
        col.prop(s, "out_density")
        col.prop(s, "out_temperature")
        sub = col.column()
        sub.active = s.combustion.enable
        sub.prop(s, "out_flame")
        sub.prop(s, "out_fuel")
        col.prop(s, "out_color")
        col.prop(s, "out_scatter")
        # A small gap: Velocity and Mask by Density belong together.
        col.separator(factor=0.5)
        col.prop(s, "out_velocity")
        sub = col.column()
        sub.active = s.out_velocity
        sub.prop(s, "trim_velocity")
        if s.out_velocity and s.trim_velocity and engine.advected(context.scene):
            # Points carried by the smoke stop dead where the velocity is masked.
            col.label(text="Pyro Advect Points is used: turn off Mask by Density", icon='INFO')
        if s.cache_type == 'BAKE':
            row = layout.row(align=True)
            row.use_property_split = False
            if ob.name in ops._bakes:
                row.operator("albos_pyro.cancel", icon='CANCEL')
            else:
                row.operator("albos_pyro.bake", icon='PLAY')
                row.operator("albos_pyro.free", icon='TRASH')
        if s.status:
            layout.label(text=s.status)


class PHYSICS_PT_albos_pyro_advanced(SolverSubPanel, Panel):
    bl_label = "Advanced"

    def draw(self, context):
        pass


class PHYSICS_PT_albos_pyro_substeps(SolverSubPanel, Panel):
    bl_label = "Substeps"
    bl_parent_id = "PHYSICS_PT_albos_pyro_advanced"

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        layout.prop(s, "use_adaptive_substeps")
        sub = layout.column()
        sub.active = s.use_adaptive_substeps
        sub.prop(s, "min_substeps")
        sub.prop(s, "cfl_condition")


class PHYSICS_PT_albos_pyro_advection(SolverSubPanel, Panel):
    bl_label = "Advection"
    bl_parent_id = "PHYSICS_PT_albos_pyro_advanced"

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        layout.prop(s, "advect_mode")
        sub = layout.column()
        sub.active = s.advect_mode != 'SINGLE'
        sub.prop(s, "limiter")
        layout.prop(s, "trace_mode")
        sub = layout.column()
        sub.active = s.trace_mode != 'SINGLE'
        sub.prop(s, "cfl")


class PHYSICS_PT_albos_pyro_pressure(SolverSubPanel, Panel):
    bl_label = "Project Non-Divergent"
    bl_parent_id = "PHYSICS_PT_albos_pyro_advanced"

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        layout.prop(s, "levels")
        layout.prop(s, "smooth_steps")
        layout.prop(s, "tolerance")
        layout.prop(s, "max_iterations")
        layout.prop(s, "hourglass")


class PHYSICS_PT_albos_pyro_sparse(SolverSubPanel, Panel):
    bl_label = "Sparse"
    bl_parent_id = "PHYSICS_PT_albos_pyro_advanced"

    def draw(self, context):
        layout = split(self.layout)
        s = self.solver(context)
        layout.prop(s, "activation_threshold")
        layout.prop(s, "margin")


class PHYSICS_PT_albos_pyro_device(SolverSubPanel, Panel):
    bl_label = "Device"
    bl_parent_id = "PHYSICS_PT_albos_pyro_advanced"

    def draw(self, context):
        layout = split(self.layout)
        layout.prop(self.solver(context), "device")


classes = (
    PHYSICS_PT_albos_pyro,
    PHYSICS_PT_albos_pyro_main,
    PHYSICS_PT_albos_pyro_boundaries,
    PHYSICS_PT_albos_pyro_sourcing,
    PHYSICS_PT_albos_pyro_fields,
    PHYSICS_PT_albos_pyro_density,
    PHYSICS_PT_albos_pyro_temperature,
    PHYSICS_PT_albos_pyro_combustion,
    PHYSICS_PT_albos_pyro_forces,
    PHYSICS_PT_albos_pyro_buoyancy,
    PHYSICS_PT_albos_pyro_wind,
    PHYSICS_PT_albos_pyro_turbulence,
    PHYSICS_PT_albos_pyro_disturbance,
    PHYSICS_PT_albos_pyro_confinement,
    PHYSICS_PT_albos_pyro_drag,
    PHYSICS_PT_albos_pyro_viscosity,
    PHYSICS_PT_albos_pyro_cache,
    PHYSICS_PT_albos_pyro_advanced,
    PHYSICS_PT_albos_pyro_substeps,
    PHYSICS_PT_albos_pyro_advection,
    PHYSICS_PT_albos_pyro_pressure,
    PHYSICS_PT_albos_pyro_sparse,
    PHYSICS_PT_albos_pyro_device,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
