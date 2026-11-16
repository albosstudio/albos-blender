# SPDX-License-Identifier: GPL-2.0-or-later
"""
Albos Pyro: points carried by the smoke. "Pyro Advect Points" is a Geometry Nodes group built
from standard nodes (it reads the Pyro object's velocity grid with Sample Grid), so it works the
same in stock Blender and in the Albos build. It's made with every new Pyro object; use it inside
a Simulation Zone and connect the zone's Delta Time.
"""

import bpy
from bpy.types import Operator

from . import engine

ADVECT_NAME = "Pyro Advect Points"
VERSION = 5  # Raise when the group changes: files then get it rebuilt.
_KEY = "albos_pyro_version"


class _Tree:
    """Small helper for building node trees from Python."""

    def __init__(self, tree):
        self.nodes = tree.nodes
        self.links = tree.links

    def node(self, idname, x, y, label="", parent=None, **props):
        n = self.nodes.new(idname)
        if parent is not None:
            n.parent = parent
        n.location = (x * 200.0, y * -170.0)
        if label:
            n.label = label
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, socket, value):
        """Links an output socket to an input, or sets the input's value."""
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value


def _socket(tree, name, kind, desc, in_out='INPUT', default=None, lo=None, hi=None):
    """The group's input or output: the existing one when the group is rebuilt, so nodes using
    the group keep their links and values."""
    s = next((i for i in tree.interface.items_tree if i.item_type == 'SOCKET' and i.name == name
              and i.in_out == in_out and i.socket_type == kind), None)
    if s is None:
        s = tree.interface.new_socket(name, in_out=in_out, socket_type=kind)
    s.description = desc
    _kept.append(s)
    if default is not None:
        s.default_value = default
    if lo is not None:
        s.min_value = lo
    if hi is not None:
        s.max_value = hi
    return s


_kept = []


def _tidy_interface(tree):
    """Removes sockets the new version doesn't have. (New ones are added at the end.)"""
    for item in list(tree.interface.items_tree):
        if not any(item == k for k in _kept):
            tree.interface.remove(item)
    _kept.clear()


def build_advect(tree):
    """Each step samples the smoke's velocity at the points and moves them by it, for the step's
    share of the frame. More steps follow swirls more closely."""
    tree[engine.ADVECT_KEY] = 1
    tree.description = ("Moves points with the velocity of a Pyro simulation. Put it inside a Simulation "
                        "Zone and connect the zone's Delta Time")
    _socket(tree, "Geometry", 'NodeSocketGeometry', "Points to move")
    _socket(tree, "Pyro", 'NodeSocketObject', "The Pyro object whose smoke carries the points")
    _socket(tree, "Delta Time", 'NodeSocketFloat', "Connect the Simulation Zone's Delta Time",
            default=0.0, lo=0.0).hide_value = True
    _socket(tree, "Steps", 'NodeSocketInt', "Steps per frame. More follows swirls more closely, but is "
            "slower", default=4, lo=1, hi=64)
    _socket(tree, "Velocity Scale", 'NodeSocketFloat', "Multiplies the smoke's velocity", default=1.0, lo=0.0)
    _socket(tree, "Geometry", 'NodeSocketGeometry', "Points moved by the smoke. Their speed is stored "
            "as \"velocity\", for motion blur", in_out='OUTPUT')
    _tidy_interface(tree)

    b = _Tree(tree)
    gi = b.node("NodeGroupInput", -1, 0)
    go = b.node("NodeGroupOutput", 9, 0)

    # The smoke's velocity grid, placed relative to this object.
    smoke = b.node("NodeFrame", 0, 0, label="Smoke velocity grid")
    info = b.node("GeometryNodeObjectInfo", 1, 2, parent=smoke, transform_space='RELATIVE')
    b.set(info.inputs["Object"], gi.outputs["Pyro"])
    grid = b.node("GeometryNodeGetNamedGrid", 2, 2, parent=smoke, data_type='VECTOR')
    b.set(grid.inputs["Volume"], info.outputs["Geometry"])
    grid.inputs["Name"].default_value = "velocity"

    # Turns the smoke's directions into this object's space, in case it's moved, rotated or scaled.
    space = b.node("NodeFrame", 0, 0, label="Into this object's space")
    me = b.node("GeometryNodeSelfObject", 0, 4, parent=space)
    me_info = b.node("GeometryNodeObjectInfo", 1, 4, parent=space)
    b.set(me_info.inputs["Object"], me.outputs[0])
    to_local = b.node("FunctionNodeInvertMatrix", 2, 4, parent=space)
    b.set(to_local.inputs[0], me_info.outputs["Transform"])

    step_time = b.node("ShaderNodeMath", 2, 6, label="Time per Step", operation='DIVIDE')
    b.set(step_time.inputs[0], gi.outputs["Delta Time"])
    b.set(step_time.inputs[1], gi.outputs["Steps"])

    # The steps: sample the velocity, store it, move by it.
    rin = b.node("GeometryNodeRepeatInput", 3, 0)
    rout = b.node("GeometryNodeRepeatOutput", 8, 0)
    rin.pair_with_output(rout)
    b.set(rin.inputs["Iterations"], gi.outputs["Steps"])
    b.set(rin.inputs["Geometry"], gi.outputs["Geometry"])

    pos = b.node("GeometryNodeInputPosition", 3, 2)
    sample = b.node("GeometryNodeSampleGrid", 4, 2, data_type='VECTOR')
    b.set(sample.inputs["Grid"], grid.outputs["Grid"])
    b.set(sample.inputs["Position"], pos.outputs[0])
    direction = b.node("FunctionNodeTransformDirection", 5, 2)
    b.set(direction.inputs["Direction"], sample.outputs[0])
    b.set(direction.inputs["Transform"], to_local.outputs[0])
    velocity = b.node("ShaderNodeVectorMath", 6, 2, label="Velocity Scale", operation='SCALE')
    b.set(velocity.inputs[0], direction.outputs[0])
    b.set(velocity.inputs["Scale"], gi.outputs["Velocity Scale"])
    offset = b.node("ShaderNodeVectorMath", 7, 3, label="Distance per Step", operation='SCALE')
    b.set(offset.inputs[0], velocity.outputs[0])
    b.set(offset.inputs["Scale"], step_time.outputs[0])

    store = b.node("GeometryNodeStoreNamedAttribute", 6, 0, data_type='FLOAT_VECTOR', domain='POINT')
    store.inputs["Name"].default_value = "velocity"
    b.set(store.inputs["Geometry"], rin.outputs["Geometry"])
    b.set(store.inputs["Value"], velocity.outputs[0])
    move = b.node("GeometryNodeSetPosition", 7, 0)
    b.set(move.inputs["Geometry"], store.outputs["Geometry"])
    b.set(move.inputs["Offset"], offset.outputs[0])
    b.set(rout.inputs["Geometry"], move.outputs["Geometry"])
    b.set(go.inputs["Geometry"], rout.outputs["Geometry"])


def advect_group():
    """The Pyro Advect Points group: made if missing, rebuilt in place if an older version (so
    nodes already using it get the new one)."""
    tree = next((t for t in bpy.data.node_groups
                 if t.bl_idname == 'GeometryNodeTree' and t.get(engine.ADVECT_KEY)), None)
    if tree is not None and tree.get(_KEY) == VERSION:
        return tree
    if tree is None:
        tree = bpy.data.node_groups.new(ADVECT_NAME, 'GeometryNodeTree')
    else:
        tree.nodes.clear()  # The inputs and outputs stay, so links to the group survive.
    tree[_KEY] = VERSION
    tree.use_fake_user = True  # Kept in the file even before anything uses it.
    build_advect(tree)
    return tree


class ALBOS_PYRO_OT_add_advect_node(Operator):
    bl_idname = "albos_pyro.add_advect_node"
    bl_label = "Pyro Advect Points"
    bl_description = ("Moves points with the velocity of a Pyro simulation. Put it inside a Simulation Zone "
                      "and connect the zone's Delta Time")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and space.type == 'NODE_EDITOR' and space.tree_type == 'GeometryNodeTree' \
            and space.edit_tree is not None

    def invoke(self, context, event):
        group = advect_group()
        return bpy.ops.node.add_node('INVOKE_DEFAULT', type="GeometryNodeGroup", use_transform=True,
                                     settings=[{"name": "node_tree",
                                                "value": f"bpy.data.node_groups[{group.name!r}]"}])


def menu_advect(self, context):
    self.layout.separator()
    self.layout.operator(ALBOS_PYRO_OT_add_advect_node.bl_idname, icon='OUTLINER_OB_VOLUME')


@bpy.app.handlers.persistent
def on_load_post(*_args):
    """Files saved with an older Pyro Advect Points get the current one."""
    if any(t.get(engine.ADVECT_KEY) and t.get(_KEY) != VERSION for t in bpy.data.node_groups):
        advect_group()


def register():
    bpy.utils.register_class(ALBOS_PYRO_OT_add_advect_node)
    bpy.types.NODE_MT_category_GEO_POINT.append(menu_advect)
    bpy.app.handlers.load_post.append(on_load_post)


def unregister():
    if on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load_post)
    bpy.types.NODE_MT_category_GEO_POINT.remove(menu_advect)
    bpy.utils.unregister_class(ALBOS_PYRO_OT_add_advect_node)
