# SPDX-FileCopyrightText: 2026 Thomas Albos
#
# SPDX-License-Identifier: GPL-2.0-or-later
"""
Albos build: node groups that go with the Particle Solver, in Add > Simulation.

- Particle Source: makes particles from a mesh's surface or volume, or from points, on one frame,
  a range of frames or every frame; gives them a radius, a lifetime and a starting velocity.
- Particle Forces: each gives a "Force" (an acceleration, m/s²) per particle for the Particle
  Solver's Force input; Combine Forces adds several up.

They're built from standard nodes, so they can be opened and changed like any other group.
"""

import bpy
from bpy.props import StringProperty
from bpy.types import Menu, Operator

VERSION = 3  # Raise when a group changes: files then get the new one.
_KEY = "albos_force"  # The group's name, stored on it (kept from the first version).
_VERSION_KEY = "albos_force_version"


class _Tree:
    """Small helper for building node trees from Python."""

    def __init__(self, tree):
        self.tree = tree
        self.nodes = tree.nodes
        self.links = tree.links
        self.parent = None  # Frame new nodes go in.

    def node(self, idname, x, y, label="", **props):
        n = self.nodes.new(idname)
        if self.parent is not None:
            n.parent = self.parent
        n.location = (x * 200.0, y * -170.0)
        if label:
            n.label = label
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def frame(self, label):
        """A labelled frame; the nodes made after it go in it."""
        f = self.nodes.new("NodeFrame")
        f.label = label
        f.label_size = 16
        self.parent = f
        return f

    def inp(self, x, y):
        """A Group Input node; finish() hides the outputs it doesn't use."""
        return self.node("NodeGroupInput", x, y).outputs

    def finish(self):
        for n in self.nodes:
            if n.bl_idname == "NodeGroupInput":
                for s in n.outputs:
                    s.hide = not s.is_linked

    def set(self, socket, value):
        """Links an output socket to an input, or sets the input's value."""
        if value is None:
            return
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, a, b=None, x=0, y=0, c=None, label=""):
        n = self.node("ShaderNodeMath", x, y, label=label, operation=operation)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        if c is not None:
            self.set(n.inputs[2], c)
        return n.outputs[0]

    def vmath(self, operation, a, b=None, x=0, y=0, label=""):
        n = self.node("ShaderNodeVectorMath", x, y, label=label, operation=operation)
        self.set(n.inputs[0], a)
        if b is not None:
            if operation == 'SCALE':
                self.set(n.inputs["Scale"], b)
            else:
                self.set(n.inputs[1], b)
        return n.outputs["Value" if operation in {'LENGTH', 'DOT_PRODUCT', 'DISTANCE'} else "Vector"]

    def compare(self, operation, a, b, x, y):
        n = self.node("FunctionNodeCompare", x, y, data_type='FLOAT', operation=operation)
        self.set(n.inputs["A"], a)
        self.set(n.inputs["B"], b)
        return n

    def boolean(self, operation, a, b, x, y):
        n = self.node("FunctionNodeBooleanMath", x, y, operation=operation)
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        return n.outputs[0]

    def switch(self, kind, condition, false, true, x, y, label=""):
        n = self.node("GeometryNodeSwitch", x, y, label=label, input_type=kind)
        self.set(n.inputs["Switch"], condition)
        self.set(n.inputs["False"], false)
        self.set(n.inputs["True"], true)
        return n.outputs[0]

    def menu_switch(self, kind, menu, items, x, y, label=""):
        """A Menu Switch with the given item names; returns the node (inputs 1.. are the items)."""
        n = self.node("GeometryNodeMenuSwitch", x, y, label=label, data_type=kind)
        n.enum_items.clear()
        for name in items:
            n.enum_items.new(name)
        self.set(n.inputs["Menu"], menu)
        return n

    def attribute(self, name, kind, x, y):
        n = self.node("GeometryNodeInputNamedAttribute", x, y, label=name.title(), data_type=kind)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def store(self, geometry, name, kind, value, x, y):
        n = self.node("GeometryNodeStoreNamedAttribute", x, y, label=f"Store {name}", data_type=kind,
                      domain='POINT')
        n.inputs["Name"].default_value = name
        self.set(n.inputs["Geometry"], geometry)
        self.set(n.inputs["Value"], value)
        return n.outputs["Geometry"]

    def random(self, kind, lo, hi, seed, x, y, label=""):
        n = self.node("FunctionNodeRandomValue", x, y, label=label, data_type=kind)
        self.set(n.inputs["Min"], lo)
        self.set(n.inputs["Max"], hi)
        self.set(n.inputs["Seed"], seed)
        return n.outputs["Value"]

    def power_falloff(self, distance, power, x, y):
        """1 / (1 + distance) ^ Power: the same everywhere at 0, weaker further away above it."""
        return self.math('POWER', self.math('ADD', distance, 1.0, x, y), self.math('MULTIPLY', power, -1.0, x, y + 1),
                         x + 1, y, label="Falloff")


# Interface helpers. While a group is rebuilt with its sockets kept, these do nothing (see
# _build_nodes_only), so the builders can always call them.

def _socket(tree, name, kind, desc, in_out='INPUT', default=None, lo=None, hi=None, subtype=None,
            hide_value=False, panel=None):
    s = tree.interface.new_socket(name, in_out=in_out, socket_type=kind, parent=panel)
    s.description = desc
    if default is not None and kind != 'NodeSocketMenu':
        s.default_value = default
    if lo is not None:
        s.min_value = lo
    if hi is not None:
        s.max_value = hi
    if subtype is not None:
        try:
            s.subtype = subtype
        except (TypeError, AttributeError):
            pass
    s.hide_value = hide_value
    return s


def _panel(tree, name, closed=False):
    return tree.interface.new_panel(name, default_closed=closed)


def _menu_default(tree, name, value):
    """Menu sockets get their default once they're linked to a Menu Switch."""
    for item in tree.interface.items_tree:
        if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name == name:
            try:
                item.default_value = value
            except (TypeError, AttributeError):
                pass


def _force_output(tree):
    _socket(tree, "Force", 'NodeSocketVector', "Connect to the Particle Solver's Force (or Combine Forces)",
            in_out='OUTPUT')


def _object_socket(tree, desc):
    _socket(tree, "Object", 'NodeSocketObject', desc)


def _power_socket(tree, desc):
    _socket(tree, "Power", 'NodeSocketFloat', desc, default=0.0, lo=0.0, hi=10.0)


def _time_offset(b, gi, x, y):
    """Scene time times Speed, plus Seed (moves through the noise; a new Seed is new noise)."""
    t = b.node("GeometryNodeInputSceneTime", x, y)
    return b.math('MULTIPLY_ADD', t.outputs["Seconds"], gi.outputs["Speed"], x + 1, y,
                  c=b.math('MULTIPLY', gi.outputs["Seed"], 17.31, x, y + 1), label="Time + Seed")


# Forces. ----------------------------------------------------------------------------------------

def build_gravity(tree):
    tree.description = "Pulls every particle the same way, like the Earth does"
    _socket(tree, "Direction", 'NodeSocketVector', "Which way is down", default=(0.0, 0.0, -1.0))
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard it pulls (9.81 on Earth)", default=9.81,
            subtype='ACCELERATION')
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 3, 0)
    down = b.vmath('NORMALIZE', gi.outputs["Direction"], x=1, y=0)
    b.set(go.inputs["Force"], b.vmath('SCALE', down, gi.outputs["Strength"], 2, 0))


def build_wind(tree):
    tree.description = ("Pushes every particle one way. With the solver's Air Resistance they settle at a "
                        "top speed, like in real wind")
    _socket(tree, "Direction", 'NodeSocketVector', "Which way the wind blows", default=(1.0, 0.0, 0.0))
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard it pushes", default=2.0, subtype='ACCELERATION')
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 3, 0)
    way = b.vmath('NORMALIZE', gi.outputs["Direction"], x=1, y=0)
    b.set(go.inputs["Force"], b.vmath('SCALE', way, gi.outputs["Strength"], 2, 0))


def build_vortex(tree):
    tree.description = ("Swirls particles around an object's Z axis (move, rotate and animate the object "
                        "to steer it), like a whirlpool. For a tornado, add a Wind Force upwards")
    _object_socket(tree, "The vortex turns around this object's Z axis (the world's Z axis when empty)")
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard it pushes particles around the axis. Negative "
            "turns the other way", default=2.0, subtype='ACCELERATION')
    _socket(tree, "Inflow", 'NodeSocketFloat', "How hard it pulls particles in towards the axis. Negative "
            "flings them out", default=1.0, subtype='ACCELERATION')
    _power_socket(tree, "How quickly the vortex weakens away from the axis. 0 is the same everywhere")
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 11, 0)
    info = b.node("GeometryNodeObjectInfo", 1, 2, transform_space='RELATIVE')
    b.set(info.inputs["Object"], gi.outputs["Object"])
    axis_node = b.node("FunctionNodeRotateVector", 2, 3, label="Object Z Axis")
    axis_node.inputs["Vector"].default_value = (0.0, 0.0, 1.0)
    b.set(axis_node.inputs["Rotation"], info.outputs["Rotation"])
    axis = axis_node.outputs[0]
    pos = b.node("GeometryNodeInputPosition", 1, 4)
    rel = b.vmath('SUBTRACT', pos.outputs[0], info.outputs["Location"], 2, 4)
    along = b.vmath('DOT_PRODUCT', rel, axis, 3, 4)
    radial = b.vmath('SUBTRACT', rel, b.vmath('SCALE', axis, along, 4, 4), 5, 4, label="From Axis")
    out = b.vmath('NORMALIZE', radial, x=6, y=4, label="Outward")
    around = b.vmath('CROSS_PRODUCT', axis, out, 7, 4, label="Around")
    push = b.vmath('ADD', b.vmath('SCALE', around, gi.outputs["Strength"], 8, 3),
                   b.vmath('SCALE', out, b.math('MULTIPLY', gi.outputs["Inflow"], -1.0, 7, 6), 8, 5), 9, 4)
    fade = b.power_falloff(b.vmath('LENGTH', radial, x=6, y=8), gi.outputs["Power"], 7, 8)
    b.set(go.inputs["Force"], b.vmath('SCALE', push, fade, 10, 4))


def build_point(tree):
    tree.description = "Pulls particles towards an object's origin (or pushes them away with a negative Strength)"
    _object_socket(tree, "Particles are pulled towards this object (the world's centre when empty)")
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard it pulls. Negative pushes away", default=5.0,
            subtype='ACCELERATION')
    _power_socket(tree, "How quickly the pull weakens with distance. 0 is the same everywhere, 2 is like "
                  "real gravity or magnets")
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 7, 0)
    info = b.node("GeometryNodeObjectInfo", 1, 2, transform_space='RELATIVE')
    b.set(info.inputs["Object"], gi.outputs["Object"])
    pos = b.node("GeometryNodeInputPosition", 1, 4)
    rel = b.vmath('SUBTRACT', info.outputs["Location"], pos.outputs[0], 2, 3)
    fade = b.power_falloff(b.vmath('LENGTH', rel, x=3, y=5), gi.outputs["Power"], 4, 5)
    pull = b.math('MULTIPLY', gi.outputs["Strength"], fade, 6, 4)
    b.set(go.inputs["Force"], b.vmath('SCALE', b.vmath('NORMALIZE', rel, x=3, y=3), pull, 6, 2))


def build_surface(tree):
    tree.description = "Pulls particles towards the closest point of an object's surface"
    _object_socket(tree, "Particles are pulled towards this mesh's surface")
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard it pulls. Negative pushes away", default=5.0,
            subtype='ACCELERATION')
    _power_socket(tree, "How quickly the pull weakens with distance. 0 is the same everywhere")
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 8, 0)
    info = b.node("GeometryNodeObjectInfo", 1, 2, transform_space='RELATIVE')
    b.set(info.inputs["Object"], gi.outputs["Object"])
    pos = b.node("GeometryNodeInputPosition", 1, 4)
    near = b.node("GeometryNodeSampleNearestSurface", 2, 2, data_type='FLOAT_VECTOR')
    b.set(near.inputs["Mesh"], info.outputs["Geometry"])
    b.set(near.inputs["Value"], pos.outputs[0])
    b.set(near.inputs["Sample Position"], pos.outputs[0])
    rel = b.vmath('SUBTRACT', near.outputs["Value"], pos.outputs[0], 3, 3, label="To Surface")
    fade = b.power_falloff(b.vmath('LENGTH', rel, x=4, y=5), gi.outputs["Power"], 5, 5)
    pull = b.math('MULTIPLY', gi.outputs["Strength"], fade, 7, 4)
    b.set(go.inputs["Force"], b.vmath('SCALE', b.vmath('NORMALIZE', rel, x=4, y=3), pull, 7, 2))


def build_turbulence(tree):
    tree.description = "Pushes particles in random, changing directions (noise)"
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard it pushes", default=5.0, subtype='ACCELERATION')
    _socket(tree, "Scale", 'NodeSocketFloat', "Size of the noise: higher makes it finer", default=1.0)
    _socket(tree, "Detail", 'NodeSocketFloat', "Finer noise on top of the big shapes", default=1.0, lo=0.0, hi=15.0)
    _socket(tree, "Speed", 'NodeSocketFloat', "How quickly the noise changes over time", default=1.0)
    _socket(tree, "Seed", 'NodeSocketInt', "A different noise for each seed", default=0)
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 6, 0)
    noise = b.node("ShaderNodeTexNoise", 3, 0, noise_dimensions='4D')
    b.set(noise.inputs["W"], _time_offset(b, gi, 1, 3))
    b.set(noise.inputs["Scale"], gi.outputs["Scale"])
    b.set(noise.inputs["Detail"], gi.outputs["Detail"])
    centred = b.vmath('SUBTRACT', noise.outputs["Color"], (0.5, 0.5, 0.5), 4, 0)
    # The noise's colour stays near the middle: x4 makes Strength roughly the push it gives.
    b.set(go.inputs["Force"], b.vmath('SCALE', centred, b.math('MULTIPLY', gi.outputs["Strength"], 4.0, 4, 2), 5, 0))


def build_curl(tree):
    tree.description = ("Swirls particles with curl noise: the swirls never bunch particles up or spread "
                        "them out, like smoke")
    _socket(tree, "Strength", 'NodeSocketFloat', "How hard the swirls push", default=5.0, subtype='ACCELERATION')
    _socket(tree, "Scale", 'NodeSocketFloat', "Size of the swirls: higher makes them smaller", default=1.0)
    _socket(tree, "Detail", 'NodeSocketFloat', "Smaller swirls on top of the big ones. More is slower",
            default=1.0, lo=0.0, hi=15.0)
    _socket(tree, "Speed", 'NodeSocketFloat', "How quickly the swirls change over time", default=0.5)
    _socket(tree, "Seed", 'NodeSocketInt', "Different swirls for each seed", default=0)
    _force_output(tree)
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", 5, 0)
    curl = b.node("FunctionNodeCurlNoise", 3, 0)
    b.set(curl.inputs["W"], _time_offset(b, gi, 1, 3))
    b.set(curl.inputs["Scale"], gi.outputs["Scale"])
    b.set(curl.inputs["Detail"], gi.outputs["Detail"])
    b.set(go.inputs["Force"], b.vmath('SCALE', curl.outputs["Curl"], gi.outputs["Strength"], 4, 0))


COMBINE_INPUTS = 5


def build_combine(tree):
    tree.description = "Adds forces together, for the Particle Solver's Force input"
    for _ in range(COMBINE_INPUTS):
        _socket(tree, "Force", 'NodeSocketVector', "A force to add", hide_value=True)
    _socket(tree, "Force", 'NodeSocketVector', "All the forces added together", in_out='OUTPUT')
    b = _Tree(tree)
    gi = b.node("NodeGroupInput", 0, 0)
    go = b.node("NodeGroupOutput", COMBINE_INPUTS + 1, 0)
    total = gi.outputs[0]
    for i in range(1, COMBINE_INPUTS):
        total = b.vmath('ADD', total, gi.outputs[i], i, i)
    b.set(go.inputs[0], total)


# Particle Source. -------------------------------------------------------------------------------

EMIT_FROM = ("Surface", "Volume", "Points")
EMISSION = ("Single Frame", "Frame Range", "Continuous")


def build_source(tree):
    tree.description = ("Makes particles from a mesh (its surface or inside) or from points, and adds them "
                        "to the particles so far. Use it inside the Simulation Zone, before the Particle Solver")
    _socket(tree, "Particles", 'NodeSocketGeometry', "The particles so far: connect the Simulation Input's "
            "Geometry")
    _socket(tree, "Source", 'NodeSocketGeometry', "The mesh or points to make particles from")
    _socket(tree, "Emit From", 'NodeSocketMenu', "Surface: on the mesh's faces. Volume: inside the (closed) "
            "mesh. Points: one particle on each point or vertex")
    _socket(tree, "Radius", 'NodeSocketFloat', "Size of the new particles", default=0.02, lo=0.0,
            subtype='DISTANCE')
    _socket(tree, "Radius Randomness", 'NodeSocketFloat', "Makes some particles smaller, up to this much",
            default=0.0, lo=0.0, hi=1.0, subtype='FACTOR')
    p = _panel(tree, "Distribution", closed=True)
    _socket(tree, "Density", 'NodeSocketFloat', "How many particles per square metre (Surface) or cubic "
            "metre (Volume). On a surface, particles never overlap, which can make fewer", default=1000.0,
            lo=0.0, panel=p)
    _socket(tree, "Packed Grid", 'NodeSocketBool', "Volume: fill the inside with particles side by side, one "
            "diameter apart (instead of Density)", default=False, panel=p)
    _socket(tree, "Seed", 'NodeSocketInt', "A different random layout for each seed", default=0, panel=p)
    p = _panel(tree, "Emission", closed=True)
    _socket(tree, "Emission", 'NodeSocketMenu', "Single Frame: once, on the Start Frame. Frame Range: every "
            "frame from Start to End. Continuous: every frame from Start on", panel=p)
    _socket(tree, "Start Frame", 'NodeSocketInt', "First frame to make particles on", default=1, panel=p)
    _socket(tree, "End Frame", 'NodeSocketInt', "Last frame to make particles on (Frame Range)", default=50,
            panel=p)
    p = _panel(tree, "Lifetime", closed=True)
    _socket(tree, "Lifetime", 'NodeSocketInt', "How many frames each particle lives. 0 lives forever",
            default=0, lo=0, panel=p)
    _socket(tree, "Lifetime Randomness", 'NodeSocketFloat', "Makes some particles die sooner, by up to "
            "this much", default=0.0, lo=0.0, hi=1.0, subtype='FACTOR', panel=p)
    p = _panel(tree, "Velocity", closed=True)
    _socket(tree, "Velocity", 'NodeSocketVector', "Starting speed and direction", default=(0.0, 0.0, 0.0),
            subtype='VELOCITY', panel=p)
    _socket(tree, "Normal Velocity", 'NodeSocketFloat', "Surface: starting speed straight out of the surface",
            default=0.0, subtype='VELOCITY', panel=p)
    _socket(tree, "Random Velocity", 'NodeSocketFloat', "Adds a random speed in a random direction, up to "
            "this", default=0.0, lo=0.0, subtype='VELOCITY', panel=p)
    p = _panel(tree, "Cleanup", closed=True)
    _socket(tree, "Merge by Distance", 'NodeSocketBool', "Removes new particles closer together than Merge "
            "Distance", default=False, panel=p)
    _socket(tree, "Merge Distance", 'NodeSocketFloat', "", default=0.01, lo=0.0, subtype='DISTANCE', panel=p)
    _socket(tree, "Relax", 'NodeSocketBool', "Spreads new particles out so they don't overlap (staying on the "
            "surface when emitting from it)", default=False, panel=p)
    _socket(tree, "Relax Iterations", 'NodeSocketInt', "More spreads them out more evenly, but is slower",
            default=10, lo=1, hi=100, panel=p)
    _socket(tree, "Particles", 'NodeSocketGeometry', "The particles so far plus the new ones: connect to the "
            "Particle Solver", in_out='OUTPUT')

    b = _Tree(tree)

    # ---- When to emit ----
    b.frame("When to Emit")
    G = b.inp(-14, -10)
    frame = b.node("GeometryNodeInputSceneTime", -14, -12).outputs["Frame"]
    after_start = b.compare('GREATER_EQUAL', frame, b.math('SUBTRACT', G["Start Frame"], 0.5, -13, -10), -12, -10)
    before_end = b.compare('LESS_EQUAL', frame, b.math('ADD', G["End Frame"], 0.5, -13, -11), -12, -11)
    on_start = b.compare('EQUAL', frame, G["Start Frame"], -12, -9)
    on_start.inputs["Epsilon"].default_value = 0.5
    when = b.menu_switch('BOOLEAN', G["Emission"], EMISSION, -10, -10, label="Emit Now?")
    b.set(when.inputs[1], on_start.outputs[0])
    b.set(when.inputs[2], b.boolean('AND', after_start.outputs[0], before_end.outputs[0], -11, -11))
    b.set(when.inputs[3], after_start.outputs[0])
    # A different random layout every frame.
    seed = b.math('ADD', G["Seed"], b.math('MULTIPLY', frame, 7.0, -13, -13), -12, -13, label="Seed + Frame")

    # ---- The source mesh or points ----
    b.frame("Source")
    G = b.inp(-14, 0)
    source = b.node("GeometryNodeRealizeInstances", -13, 0)
    b.set(source.inputs["Geometry"], G["Source"])
    src = source.outputs[0]
    diameter = b.math('MULTIPLY', G["Radius"], 2.0, -13, 1, label="Diameter")

    # ---- Surface: never closer than a diameter, moving out of the faces ----
    b.frame("Emit From Surface")
    G = b.inp(-10, 2)
    faces = b.node("GeometryNodeDistributePointsOnFaces", -9, 1, distribute_method='POISSON')
    b.set(faces.inputs["Mesh"], src)
    b.set(faces.inputs["Distance Min"], diameter)
    b.set(faces.inputs["Density Max"], G["Density"])
    b.set(faces.inputs["Seed"], seed)
    surface_pts = b.store(faces.outputs["Points"], "velocity", 'FLOAT_VECTOR',
                          b.vmath('SCALE', faces.outputs["Normal"], G["Normal Velocity"], -8, 2), -7, 1)

    # ---- Volume: at random by Density, or packed side by side ----
    b.frame("Emit From Volume")
    G = b.inp(-10, 5)
    to_volume = b.node("GeometryNodeMeshToVolume", -9, 4)
    b.set(to_volume.inputs["Mesh"], src)
    to_volume.inputs["Resolution Mode"].default_value = "Size"
    voxel = b.math('MAXIMUM', G["Radius"], 0.001, -10, 4, label="Voxel Size")
    b.set(to_volume.inputs["Voxel Size"], voxel)
    # A thin fade-in from the surface: the inside is filled evenly (a thick one thins it out).
    b.set(to_volume.inputs["Interior Band Width"], voxel)
    rand_vol = b.node("GeometryNodeDistributePointsInVolume", -8, 4, label="At Random")
    b.set(rand_vol.inputs["Volume"], to_volume.outputs[0])
    rand_vol.inputs["Mode"].default_value = "Random"
    b.set(rand_vol.inputs["Density"], G["Density"])
    b.set(rand_vol.inputs["Seed"], seed)
    grid_vol = b.node("GeometryNodeDistributePointsInVolume", -8, 6, label="Packed Grid")
    b.set(grid_vol.inputs["Volume"], to_volume.outputs[0])
    grid_vol.inputs["Mode"].default_value = "Grid"
    spacing = b.node("ShaderNodeCombineXYZ", -9, 7, label="One Diameter Apart")
    for axis in "XYZ":
        b.set(spacing.inputs[axis], diameter)
    b.set(grid_vol.inputs["Spacing"], spacing.outputs[0])
    grid_vol.inputs["Threshold"].default_value = 0.1
    volume_pts = b.switch('GEOMETRY', G["Packed Grid"], rand_vol.outputs[0], grid_vol.outputs[0], -7, 5)

    # ---- Points: the source's points and vertices ----
    b.frame("Emit From Points")
    parts = b.node("GeometryNodeSeparateComponents", -9, 8)
    b.set(parts.inputs[0], src)
    verts = b.node("GeometryNodeMeshToPoints", -8, 8, mode='VERTICES')
    b.set(verts.inputs["Mesh"], parts.outputs["Mesh"])
    point_join = b.node("GeometryNodeJoinGeometry", -7, 8)
    b.set(point_join.inputs[0], parts.outputs["Point Cloud"])
    b.set(point_join.inputs[0], verts.outputs[0])

    # ---- Pick one, only on frames that emit ----
    b.frame("New Particles")
    G = b.inp(-6, 0)
    emit_from = b.menu_switch('GEOMETRY', G["Emit From"], EMIT_FROM, -5, 3, label="Emit From")
    b.set(emit_from.inputs[1], surface_pts)
    b.set(emit_from.inputs[2], volume_pts)
    b.set(emit_from.inputs[3], point_join.outputs[0])
    on_surface = emit_from.outputs["Surface"]
    new = b.switch('GEOMETRY', when.outputs[0], None, emit_from.outputs[0], -4, 3, label="Only When Emitting")
    # Radius, some smaller by Radius Randomness.
    shrink = b.math('MULTIPLY', b.random('FLOAT', 0.0, 1.0, b.math('ADD', seed, 1.0, -5, 6), -4, 6),
                    G["Radius Randomness"], -3, 6)
    radius = b.node("GeometryNodeSetPointRadius", -3, 3)
    b.set(radius.inputs["Points"], new)
    b.set(radius.inputs["Radius"], b.math('MULTIPLY', G["Radius"], b.math('SUBTRACT', 1.0, shrink, -2, 6), -2, 5))

    # ---- Cleanup: merge particles that are too close ----
    b.frame("Merge by Distance")
    G = b.inp(-1, 1)
    merge = b.node("GeometryNodeMergeByDistance", 0, 4)
    b.set(merge.inputs["Geometry"], radius.outputs[0])
    b.set(merge.inputs["Distance"], G["Merge Distance"])
    merged = b.switch('GEOMETRY', G["Merge by Distance"], radius.outputs[0], merge.outputs[0], 1, 3)

    # ---- Cleanup: push each particle off its nearest one, back onto the surface ----
    b.frame("Relax (Spread Apart)")
    G = b.inp(2, 1)
    rin = b.node("GeometryNodeRepeatInput", 3, 6)
    rout = b.node("GeometryNodeRepeatOutput", 10, 6)
    rin.pair_with_output(rout)
    b.set(rin.inputs["Iterations"], G["Relax Iterations"])
    b.set(rin.inputs["Geometry"], merged)
    pos = b.node("GeometryNodeInputPosition", 3, 8).outputs[0]
    nearest = b.node("GeometryNodeIndexOfNearest", 4, 8)
    b.set(nearest.inputs["Position"], pos)
    other_pos = b.node("GeometryNodeSampleIndex", 5, 8, data_type='FLOAT_VECTOR', domain='POINT',
                       label="Nearest Position")
    b.set(other_pos.inputs["Geometry"], rin.outputs["Geometry"])
    b.set(other_pos.inputs["Value"], pos)
    b.set(other_pos.inputs["Index"], nearest.outputs["Index"])
    own_r = b.node("GeometryNodeInputRadius", 4, 10).outputs[0]
    other_r = b.node("GeometryNodeSampleIndex", 5, 10, data_type='FLOAT', domain='POINT', label="Nearest Radius")
    b.set(other_r.inputs["Geometry"], rin.outputs["Geometry"])
    b.set(other_r.inputs["Value"], own_r)
    b.set(other_r.inputs["Index"], nearest.outputs["Index"])
    apart = b.vmath('SUBTRACT', pos, other_pos.outputs[0], 6, 8)
    overlap = b.math('MAXIMUM', b.math('SUBTRACT', b.math('ADD', own_r, other_r.outputs[0], 6, 10),
                                       b.vmath('LENGTH', apart, x=6, y=9), 7, 10), 0.0, 7, 9, label="Overlap")
    push = b.vmath('SCALE', b.vmath('NORMALIZE', apart, x=7, y=8), b.math('MULTIPLY', overlap, 0.5, 8, 9), 8, 8,
                   label="Push Half the Overlap")
    spread = b.node("GeometryNodeSetPosition", 8, 6)
    b.set(spread.inputs["Geometry"], rin.outputs["Geometry"])
    b.set(spread.inputs["Selection"], nearest.outputs["Has Neighbor"])
    b.set(spread.inputs["Offset"], push)
    onto = b.node("GeometryNodeSampleNearestSurface", 8, 11, data_type='FLOAT_VECTOR')
    b.set(onto.inputs["Mesh"], src)
    b.set(onto.inputs["Value"], pos)
    b.set(onto.inputs["Sample Position"], pos)
    back = b.node("GeometryNodeSetPosition", 9, 6, label="Back onto the Surface")
    b.set(back.inputs["Geometry"], spread.outputs[0])
    b.set(back.inputs["Selection"], on_surface)
    b.set(back.inputs["Position"], onto.outputs["Value"])
    b.set(rout.inputs["Geometry"], back.outputs[0])
    relaxed = b.switch('GEOMETRY', G["Relax"], merged, rout.outputs["Geometry"], 11, 3)

    # ---- The new particles' attributes: velocity, age, lifetime and id ----
    b.frame("New Particle Attributes")
    G = b.inp(12, 8)
    rand_dir = b.random('FLOAT_VECTOR', (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), b.math('ADD', seed, 2.0, 12, 9), 13, 9,
                        label="Random Direction")
    velocity = b.vmath('ADD', b.vmath('ADD', b.attribute("velocity", 'FLOAT_VECTOR', 12, 8), G["Velocity"], 13, 8),
                       b.vmath('SCALE', rand_dir, G["Random Velocity"], 14, 9), 14, 8, label="Velocity")
    with_vel = b.store(relaxed, "velocity", 'FLOAT_VECTOR', velocity, 15, 3)
    with_age = b.store(with_vel, "age", 'FLOAT', 0.0, 16, 3)
    shorter = b.math('MULTIPLY', b.random('FLOAT', 0.0, 1.0, b.math('ADD', seed, 3.0, 14, 12), 15, 12),
                     G["Lifetime Randomness"], 16, 12)
    lifetime = b.math('MULTIPLY', G["Lifetime"], b.math('SUBTRACT', 1.0, shorter, 16, 11), 17, 11, label="Lifetime")
    with_life = b.store(with_age, "lifetime", 'FLOAT', lifetime, 17, 3)
    # Ids carry on from the highest one so far, so every particle keeps its own.
    last_id = b.node("GeometryNodeAttributeStatistic", 16, 14, data_type='FLOAT', domain='POINT',
                     label="Highest Id So Far")
    b.set(last_id.inputs["Geometry"], G["Particles"])
    b.set(last_id.inputs["Attribute"], b.attribute("id", 'INT', 15, 15))
    index = b.node("GeometryNodeInputIndex", 16, 16).outputs[0]
    new_id = b.math('ADD', b.math('ADD', last_id.outputs["Max"], 1.0, 17, 14), index, 18, 14, label="New Id")
    with_id = b.store(with_life, "id", 'INT', new_id, 18, 3)

    # ---- The particles so far: one frame older, removed past their lifetime ----
    b.frame("Age the Particles So Far")
    G = b.inp(12, -12)
    older = b.store(G["Particles"], "age", 'FLOAT',
                    b.math('ADD', b.attribute("age", 'FLOAT', 12, -13), 1.0, 13, -13), 14, -12)
    life_now = b.attribute("lifetime", 'FLOAT', 13, -15)
    dead = b.boolean('AND', b.compare('GREATER_THAN', life_now, 0.0, 14, -15).outputs[0],
                     b.compare('GREATER_EQUAL', b.attribute("age", 'FLOAT', 13, -16), life_now, 14, -16).outputs[0],
                     15, -15)
    remove = b.node("GeometryNodeDeleteGeometry", 16, -12, domain='POINT', mode='ALL', label="Remove Dead Ones")
    b.set(remove.inputs["Geometry"], older)
    b.set(remove.inputs["Selection"], dead)

    # ---- Together ----
    b.frame("Old and New Together")
    join = b.node("GeometryNodeJoinGeometry", 20, 0)
    b.set(join.inputs[0], with_id)
    b.set(join.inputs[0], remove.outputs[0])
    b.parent = None
    go = b.node("NodeGroupOutput", 22, 0)
    b.set(go.inputs["Particles"], join.outputs[0])
    b.finish()
    from physics_albos_smoke.burst import _layout
    _layout(tree, [["When to Emit", "Source"],
                   ["Emit From Surface", "Emit From Volume", "Emit From Points"],
                   ["New Particles"],
                   ["Merge by Distance", "Relax (Spread Apart)"],
                   ["New Particle Attributes", "Age the Particles So Far"],
                   ["Old and New Together"]], go)

    _menu_default(tree, "Emit From", "Surface")
    _menu_default(tree, "Emission", "Single Frame")


# Registry. --------------------------------------------------------------------------------------

FORCES = (
    ("Gravity Force", build_gravity, 'FORCE_FORCE'),
    ("Wind Force", build_wind, 'FORCE_WIND'),
    ("Vortex Force", build_vortex, 'FORCE_VORTEX'),
    ("Point Force", build_point, 'FORCE_CHARGE'),
    ("Surface Force", build_surface, 'FORCE_MAGNETIC'),
    ("Turbulence Force", build_turbulence, 'FORCE_TURBULENCE'),
    ("Curl Noise Force", build_curl, 'FORCE_CURVE'),
    ("Combine Forces", build_combine, 'ADD'),
)
_BUILDERS = {name: build for name, build, _icon in FORCES}
_BUILDERS["Particle Source"] = build_source
TOOLTIPS = {
    "Gravity Force": "Pulls every particle the same way, like the Earth does",
    "Wind Force": "Pushes every particle one way",
    "Vortex Force": "Swirls particles around an object's Z axis, like a whirlpool",
    "Point Force": "Pulls particles towards an object (or pushes them away)",
    "Surface Force": "Pulls particles towards an object's surface",
    "Turbulence Force": "Pushes particles in random, changing directions",
    "Curl Noise Force": "Swirls particles with curl noise, like smoke",
    "Combine Forces": "Adds forces together, for the Particle Solver's Force input",
    "Particle Source": "Makes particles from a mesh's surface or volume, or from points, on one frame, "
                       "a range of frames or every frame. Use it in the Simulation Zone before the Particle Solver",
}


def _interface_signature(tree):
    return [(i.in_out, i.socket_type, i.name) for i in tree.interface.items_tree if i.item_type == 'SOCKET']


def particle_group(name):
    """The group: made if missing, rebuilt in place if from an older version (nodes using it keep
    their links when its inputs stayed the same)."""
    tree = next((t for t in bpy.data.node_groups
                 if t.bl_idname == 'GeometryNodeTree' and t.get(_KEY) == name), None)
    if tree is not None and tree.get(_VERSION_KEY) == VERSION:
        return tree
    if tree is None:
        tree = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    _build(tree, name)
    return tree


force_group = particle_group  # The first version's name.


def _build(tree, name):
    # Build into a scratch group first: only replace the inputs if they changed.
    scratch = bpy.data.node_groups.new("_albos_particle_scratch", 'GeometryNodeTree')
    try:
        _BUILDERS[name](scratch)
        if _interface_signature(tree) != _interface_signature(scratch):
            tree.interface.clear()
            tree.nodes.clear()
            _BUILDERS[name](tree)
        else:
            for old, new in zip([i for i in tree.interface.items_tree if i.item_type == 'SOCKET'],
                                [i for i in scratch.interface.items_tree if i.item_type == 'SOCKET']):
                old.description = new.description
                for attr in ("min_value", "max_value", "hide_value"):
                    if hasattr(new, attr):
                        try:
                            setattr(old, attr, getattr(new, attr))
                        except (TypeError, AttributeError):
                            pass
            # Panels open or closed as in the new version.
            for old, new in zip([i for i in tree.interface.items_tree if i.item_type == 'PANEL'],
                                [i for i in scratch.interface.items_tree if i.item_type == 'PANEL']):
                old.default_closed = new.default_closed
            _build_nodes_only(tree, name)
    finally:
        bpy.data.node_groups.remove(scratch)
    tree[_KEY] = name
    tree[_VERSION_KEY] = VERSION
    tree.use_fake_user = True  # Kept in the file even before anything uses it.


def _build_nodes_only(tree, name):
    """Runs the builder with the interface left alone (its sockets are already there)."""
    global _socket, _panel
    real = _socket, _panel
    _socket = _panel = lambda *args, **kwargs: None  # noqa: E731
    try:
        tree.nodes.clear()
        _BUILDERS[name](tree)
    finally:
        _socket, _panel = real


class NODE_OT_albos_add_particle_group(Operator):
    bl_idname = "node.albos_add_particle_group"
    bl_label = "Add Particle Node"
    bl_description = "Add a node for the Particle Solver"
    bl_options = {'REGISTER', 'UNDO'}

    group: StringProperty(options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return (space is not None and space.type == 'NODE_EDITOR' and space.tree_type == 'GeometryNodeTree'
                and space.edit_tree is not None)

    @classmethod
    def description(cls, _context, properties):
        return TOOLTIPS.get(properties.group, cls.bl_description)

    def invoke(self, context, event):
        if self.group not in _BUILDERS:
            return {'CANCELLED'}
        group = particle_group(self.group)
        return bpy.ops.node.add_node('INVOKE_DEFAULT', type="GeometryNodeGroup", use_transform=True,
                                     settings=[{"name": "node_tree",
                                                "value": f"bpy.data.node_groups[{group.name!r}]"}])


class NODE_MT_albos_particle_forces(Menu):
    bl_idname = "NODE_MT_albos_particle_forces"
    bl_label = "Particle Forces"

    def draw(self, _context):
        layout = self.layout
        for name, _build, icon in FORCES:
            if name == "Combine Forces":
                layout.separator()
            layout.operator(NODE_OT_albos_add_particle_group.bl_idname, text=name, icon=icon).group = name


def draw_simulation_menu(layout):
    """Particle Source and the Particle Forces menu, for Add > Simulation."""
    layout.operator(NODE_OT_albos_add_particle_group.bl_idname, text="Particle Source",
                    icon='PARTICLES').group = "Particle Source"
    layout.menu(NODE_MT_albos_particle_forces.bl_idname)


@bpy.app.handlers.persistent
def on_load_post(*_args):
    """Files saved with older groups get the current ones."""
    for t in list(bpy.data.node_groups):
        name = t.get(_KEY)
        if name in _BUILDERS and t.get(_VERSION_KEY) != VERSION:
            particle_group(name)


classes = (NODE_OT_albos_add_particle_group, NODE_MT_albos_particle_forces)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.app.handlers.load_post.append(on_load_post)


def unregister():
    if on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load_post)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
