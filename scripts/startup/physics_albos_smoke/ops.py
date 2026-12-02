# SPDX-License-Identifier: GPL-2.0-or-later
# Albos Pyro: operators (Add > Volume > Pyro, Physics tab buttons, bake).

import os
import time

import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator

from . import engine, particles, replay

# Running bakes: Pyro object name -> engine.Session.
_bakes = {}


def initialize_solver(ob):
    """A new Pyro object: defaults that pointer properties can't express, and its display."""
    p = ob.albos_pyro
    p.enabled = True
    p.type = 'SOLVER'
    s = p.solver
    s.cooling.enable = True
    s.cooling.value = 0.1
    s.dissipation.value = 0.1
    s.density_diffusion.value = 0.001
    s.temperature_diffusion.value = 0.001
    s.buoyancy.version = 1
    engine.setup_pyro_object(ob)
    ob.data.filepath = ""


class ALBOS_PYRO_OT_add(Operator):
    bl_idname = "albos_pyro.add"
    bl_label = "Pyro"
    bl_description = ("Add a Pyro object: a GPU smoke and fire simulation. Give meshes Pyro physics to make "
                      "them sources, colliders or sinks")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        vol = bpy.data.volumes.new("Pyro")
        ob = bpy.data.objects.new("Pyro", vol)
        context.collection.objects.link(ob)
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        initialize_solver(ob)
        particles.advect_group()  # Ready in the node editor for points carried by the smoke.
        return {'FINISHED'}


def menu_add(self, context):
    self.layout.operator(ALBOS_PYRO_OT_add.bl_idname, text="Pyro", icon='OUTLINER_OB_VOLUME')


class ALBOS_PYRO_OT_enable(Operator):
    bl_idname = "albos_pyro.enable"
    bl_label = "Pyro"
    bl_description = ("Add Pyro physics. A mesh becomes a source, collider or sink; a Volume object becomes a "
                      "Pyro simulation")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type in {'MESH', 'VOLUME'}

    def execute(self, context):
        ob = context.object
        engine.ensure_uid(ob)
        if ob.type == 'VOLUME':
            initialize_solver(ob)
        else:
            p = ob.albos_pyro
            p.enabled = True
            p.type = 'SOURCE'
            if not engine.solvers(context.scene):
                self.report({'INFO'}, "Add a Pyro object to simulate (Add > Volume > Pyro)")
        return {'FINISHED'}


class ALBOS_PYRO_OT_disable(Operator):
    bl_idname = "albos_pyro.disable"
    bl_label = "Pyro"
    bl_description = "Remove Pyro physics from this object"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ob = context.object
        if engine.is_solver(ob):
            replay.stop(ob)
            _bakes.pop(ob.name, None)
        ob.albos_pyro.enabled = False
        return {'FINISHED'}


def _solver(context):
    ob = context.object
    return ob if engine.is_solver(ob) else None


class ALBOS_PYRO_OT_bake(Operator):
    bl_idname = "albos_pyro.bake"
    bl_label = "Bake"
    bl_description = "Simulate the whole frame range and write it to the cache folder"

    _timer = None

    @classmethod
    def poll(cls, context):
        ob = _solver(context)
        return ob is not None and ob.name not in _bakes

    def start(self, context):
        ob = _solver(context)
        if not bpy.data.filepath and ob.albos_pyro.solver.cache_directory.startswith("//"):
            self.report({'ERROR'}, "Save the file first, or choose an absolute cache folder")
            return None
        replay.stop(ob)
        scene = context.scene
        try:
            os.makedirs(engine.cache_dir(ob), exist_ok=True)
            directory = engine.new_bake_dir(ob)
        except PermissionError:
            self.report({'ERROR'}, engine.BLOCKED_HELP.format(engine.cache_dir(ob)))
            return None
        engine.ensure_uid(ob)
        engine.show_frames(ob, directory, scene.frame_start, scene.frame_start - 1)
        if not engine.emitters(scene):
            self.report({'WARNING'}, "No sources: give a mesh Pyro physics (Physics tab) with Type Source")
        try:
            session = engine.Session(ob, scene, directory, True, scene.frame_start, scene.frame_end)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return None
        self.original_frame = scene.frame_current
        scene.frame_set(scene.frame_start - 1)
        session.seed(context.evaluated_depsgraph_get())
        ob.albos_pyro.solver.status = "Baking"
        _bakes[ob.name] = session
        self.session = session
        return session

    def step(self, context):
        """Exports the next frame when the solver is close to needing it. False when finished."""
        s = self.session
        scene = context.scene
        if s.static and s.payload is not None:
            # Nothing changes over time: send the same objects for every frame.
            while s.exported < s.last and s.exported - s.done < 3:
                s.export_copy(s.exported + 1)
        elif s.exported < s.last and s.exported - s.done < 3:
            f = s.exported + 1
            replay.suspend(True)
            try:
                scene.frame_set(f)
            finally:
                replay.suspend(False)
            s.export_frame(f, context.evaluated_depsgraph_get())
        running = s.poll()
        ob = s.object()
        if ob is not None:
            engine.show_frames(ob, s.output, s.first, s.done)
            ob.albos_pyro.solver.baked_frame = s.done
            # The engine's note while it runs: that it moved to the CPU when the card filled up.
            note = f" ({s.message})" if s.message and s.state == "running" else ""
            ob.albos_pyro.solver.status = f"Baking: frame {s.done} of {s.last}{note}"
        return running

    def execute(self, context):
        # Blocking bake, for background mode and scripts.
        if self.start(context) is None:
            return {'CANCELLED'}
        while self.step(context):
            time.sleep(0.002)
        return self.end(context, cancelled=False)

    def invoke(self, context, event):
        if bpy.app.background:
            return self.execute(context)
        if self.start(context) is None:
            return {'CANCELLED'}
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.02, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC' or self.session.ob_name not in _bakes:
            return self.end(context, cancelled=True)
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        running = self.step(context)
        for area in context.screen.areas:
            if area.type in {'PROPERTIES', 'VIEW_3D'}:
                area.tag_redraw()
        if not running:
            return self.end(context, cancelled=False)
        return {'PASS_THROUGH'}

    def end(self, context, cancelled):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
        s = self.session
        s.stop()
        s.poll()
        _bakes.pop(s.ob_name, None)
        ob = s.object()
        if ob is not None:
            engine.show_frames(ob, s.output, s.first, s.done)
            st = ob.albos_pyro.solver
            st.baked_frame = s.done
            st.status = "Error" if s.error else ("Cancelled" if cancelled else "Baked")
        context.scene.frame_set(self.original_frame)
        if s.error:
            self.report({'ERROR'}, s.error)
            return {'CANCELLED'}
        self.report({'INFO'}, "Bake cancelled" if cancelled else "Bake finished")
        return {'CANCELLED'} if cancelled else {'FINISHED'}


class ALBOS_PYRO_OT_cancel(Operator):
    bl_idname = "albos_pyro.cancel"
    bl_label = "Cancel"
    bl_description = "Stop the bake. Frames already baked are kept"

    def execute(self, context):
        ob = _solver(context)
        if ob is not None:
            _bakes.pop(ob.name, None)  # The bake sees this and stops.
        return {'FINISHED'}


class ALBOS_PYRO_OT_free(Operator):
    bl_idname = "albos_pyro.free"
    bl_label = "Free Bake"
    bl_description = "Delete the baked frames"

    @classmethod
    def poll(cls, context):
        ob = _solver(context)
        return ob is not None and ob.name not in _bakes

    def execute(self, context):
        ob = _solver(context)
        directory = engine.cache_dir(ob)
        try:
            engine.clear_bake(ob)
        except PermissionError:
            self.report({'ERROR'}, engine.BLOCKED_HELP.format(directory))
            return {'CANCELLED'}
        s = ob.albos_pyro.solver
        s.baked_frame = -1
        s.status = ""
        engine.show_frames(ob, directory, 1, 0)
        return {'FINISHED'}


# --- Files from before the Pyro object was a Volume. ---

def _copy_group(src, dst):
    for prop in src.bl_rna.properties:
        name = prop.identifier
        if name == "rna_type" or not hasattr(dst, name):
            continue
        if prop.type == 'POINTER':
            sub_src, sub_dst = getattr(src, name), getattr(dst, name)
            if isinstance(sub_src, bpy.types.PropertyGroup) and sub_dst is not None:
                _copy_group(sub_src, sub_dst)
            continue
        if prop.is_readonly:
            continue
        try:
            setattr(dst, name, getattr(src, name))
        except (TypeError, AttributeError, ValueError):
            pass


def convert_old_solvers():
    """A mesh that was the solver hands its settings to its smoke Volume object, which becomes
    the Pyro object. The mesh keeps no Pyro physics (it can be deleted)."""
    converted = []
    for ob in bpy.data.objects:
        p = ob.albos_pyro
        if ob.type != 'MESH' or not p.enabled or p.get("type", 1) != 0:
            continue
        vol_ob = p.smoke_object
        if vol_ob is None or vol_ob.type != 'VOLUME':
            vol = bpy.data.volumes.new(ob.name + " Pyro")
            vol_ob = bpy.data.objects.new(ob.name + " Pyro", vol)
            for coll in ob.users_collection:
                coll.objects.link(vol_ob)
        q = vol_ob.albos_pyro
        _copy_group(p.solver, q.solver)
        q.enabled = True
        q.uid = p.uid
        q["type"] = 0
        vol_ob.hide_select = False
        engine.setup_pyro_object(vol_ob)
        p.enabled = False
        p["type"] = 1
        p.smoke_object = None
        q.solver.status = f"Converted from {ob.name}, which can be deleted"
        converted.append((ob.name, vol_ob.name))
    for old, new in converted:
        print(f"Albos Pyro: the Pyro settings of {old} moved to the Volume object {new}")
    return converted


def flip_density_buoyancy():
    """Density Buoyancy used to be a downward pull (positive sank). It now goes along Direction
    like Temperature Buoyancy (negative sinks): files from before get their values, and keyframes,
    turned round once, so they simulate the same."""
    path = engine.PYRO_PATH + "solver.buoyancy.density"
    for ob in bpy.data.objects:
        if not engine.is_solver(ob) or ob.library is not None:
            continue
        b = ob.albos_pyro.solver.buoyancy
        if b.version >= 1:
            continue
        b.density = -b.density
        for fc in engine._fcurves(ob):
            if fc.data_path == path:
                for k in fc.keyframe_points:
                    k.co[1] = -k.co[1]
                    k.handle_left[1] = -k.handle_left[1]
                    k.handle_right[1] = -k.handle_right[1]
                fc.update()
        b.version = 1


@persistent
def on_load_post(*_args):
    convert_old_solvers()
    flip_density_buoyancy()


classes = (
    ALBOS_PYRO_OT_add,
    ALBOS_PYRO_OT_enable,
    ALBOS_PYRO_OT_disable,
    ALBOS_PYRO_OT_bake,
    ALBOS_PYRO_OT_cancel,
    ALBOS_PYRO_OT_free,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.VIEW3D_MT_volume_add.append(menu_add)
    bpy.app.handlers.load_post.append(on_load_post)


def unregister():
    for s in list(_bakes.values()):
        s.stop()
    _bakes.clear()
    if on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load_post)
    bpy.types.VIEW3D_MT_volume_add.remove(menu_add)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
