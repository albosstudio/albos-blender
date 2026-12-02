# SPDX-License-Identifier: GPL-2.0-or-later

"""
Albos Pyro: GPU sparse smoke and fire solver. Add > Volume > Pyro adds the simulation; Physics tab >
Pyro makes meshes its sources, colliders and sinks. The solver itself is bin/albos_smoke.exe (GPU
and CPU): the Albos Pyro engine, a separate program by Thomas Albos with its own license
(bin/PYRO ENGINE LICENSE.txt). Its source is private and not part of this Blender source.

Two ways to ship the same code:
  - Part of the Albos build (scripts/startup/physics_albos_smoke), like Blender's own physics
    panels. Its Physics tab button is in bl_ui/properties_physics_common.py.
  - The Pyro add-on for official Blender (the engine's packaging script copies this folder, adds
    blender_manifest.toml, the add-on's engine and its libraries). It adds its own Physics tab
    button.
"""

if "properties" in locals():
    import importlib
    for _m in (properties, engine, replay, ops, particles, burst, ui):
        importlib.reload(_m)
else:
    from . import properties, engine, replay, ops, particles, burst, ui

import bpy

# False when this copy didn't register because Pyro is already there (the add-on installed in the
# Albos build, which has Pyro built in).
_registered = False


def _physics_button(self, context):
    """Add-on only: the Pyro button in the Physics tab, below Blender's own buttons."""
    ob = context.object
    if ob is None or ob.type not in {'MESH', 'VOLUME'}:
        return
    from bl_ui.properties_physics_common import physics_add_special
    # Half width, in the left column like the buttons above (an empty right column).
    flow = self.layout.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=False, align=True)
    physics_add_special(flow.column(), ob.albos_pyro.enabled, "Pyro", "albos_pyro.enable",
                        "albos_pyro.disable", 'OUTLINER_OB_VOLUME')
    flow.column()


def register():
    global _registered
    if hasattr(bpy.types.Object, "albos_pyro"):
        print("Albos Pyro: already part of this Blender, the add-on copy is not used")
        return
    properties.register()
    ops.register()
    particles.register()
    burst.register()
    replay.register()
    ui.register()
    if not engine.BUILT_IN:
        bpy.types.PHYSICS_PT_add.append(_physics_button)
    _registered = True


def unregister():
    global _registered
    if not _registered:
        return
    if not engine.BUILT_IN:
        bpy.types.PHYSICS_PT_add.remove(_physics_button)
    ui.unregister()
    replay.unregister()
    burst.unregister()
    particles.unregister()
    ops.unregister()
    properties.unregister()
    _registered = False
