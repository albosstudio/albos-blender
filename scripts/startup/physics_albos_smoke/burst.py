# SPDX-License-Identifier: GPL-2.0-or-later
"""
Albos Pyro: "Pyro Burst Source", a Geometry Nodes group (standard nodes, so it works in stock
Blender too, and anyone can open it and change it) that makes an explosion's source points, like
Houdini's Pyro Burst Source: trails shoot out from each burst centre, each a cone filled with
points, and the whole burst expands fast and slows down over a set number of frames. The points
carry what a Pyro source with Emit From > Geometry Nodes reads: radius, velocity, trail_start, density,
temperature, fuel, pressure and color (multipliers of the source's own settings).
"""

import math

import bpy
from bpy.types import Operator

from .particles import _Tree

NAME = "Pyro Burst Source"
VERSION = 4  # Raise when the group changes: files then get it rebuilt.
_KEY = "albos_pyro_burst"


class _B(_Tree):
    def __init__(self, tree):
        super().__init__(tree)
        self.tree = tree
        self.parent = None  # Frame new nodes go in.

    def node(self, idname, x, y, label="", parent=None, **props):
        return super().node(idname, x, y, label=label, parent=parent or self.parent, **props)

    def frame(self, label):
        f = self.nodes.new("NodeFrame")
        f.label = label
        f.label_size = 16
        self.parent = f
        return f

    def inp(self, x, y):
        """A Group Input node; its unused outputs are hidden at the end."""
        return self.node("NodeGroupInput", x, y).outputs

    def math(self, operation, a, b=None, x=0, y=0, c=None, label=""):
        n = self.node("ShaderNodeMath", x, y, label=label, operation=operation)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.set(n.inputs[i], v)
        return n.outputs[0]

    def vmath(self, operation, a, b=None, x=0, y=0, label=""):
        n = self.node("ShaderNodeVectorMath", x, y, label=label, operation=operation)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs["Scale"] if operation == 'SCALE' else n.inputs[1], b)
        return n.outputs["Value" if operation in {'LENGTH', 'DOT_PRODUCT'} else "Vector"]

    def random(self, lo, hi, id_, seed, x, y, kind='FLOAT', label=""):
        n = self.node("FunctionNodeRandomValue", x, y, label=label, data_type=kind)
        self.set(n.inputs["Min"], lo)
        self.set(n.inputs["Max"], hi)
        if id_ is not None:
            self.set(n.inputs["ID"], id_)
        self.set(n.inputs["Seed"], seed)
        return n.outputs["Value"]

    def store(self, geometry, name, kind, value, x, y):
        n = self.node("GeometryNodeStoreNamedAttribute", x, y, label=name.title(), data_type=kind, domain='POINT')
        n.inputs["Name"].default_value = name
        self.set(n.inputs["Geometry"], geometry)
        self.set(n.inputs["Value"], value)
        return n.outputs["Geometry"]

    def xyz(self, vector, x, y):
        n = self.node("ShaderNodeSeparateXYZ", x, y)
        self.set(n.inputs[0], vector)
        return n.outputs

    def combine(self, vx, vy, vz, x, y):
        n = self.node("ShaderNodeCombineXYZ", x, y)
        for s, v in zip(n.inputs, (vx, vy, vz)):
            self.set(s, v)
        return n.outputs[0]

    def finish(self):
        """Hide the Group Input outputs nothing uses, so each one shows only what it feeds."""
        for n in self.nodes:
            if n.bl_idname == "NodeGroupInput":
                for s in n.outputs:
                    s.hide = not s.is_linked


# ---- Layout: the group is meant to be opened and changed, so it is laid out tidily ----

_ROW = 22.0  # Height of a socket row, in node editor units.


def _node_height(n):
    """Rough drawn height of a node (they only get their real size once drawn): header, one row
    per visible socket (unlinked vectors show three fields), and the node's own settings."""
    rows = 0.0
    for s in n.outputs:
        rows += 1 if s.enabled and not s.hide else 0
    for s in n.inputs:
        if not s.enabled or s.hide:
            continue
        unlinked_vector = (not s.is_linked and s.type in {'VECTOR', 'ROTATION'} and not s.hide_value)
        rows += 4 if unlinked_vector else 1
    props = {
        "ShaderNodeMath": 2, "ShaderNodeVectorMath": 1, "FunctionNodeRandomValue": 1, "FunctionNodeCompare": 2,
        "FunctionNodeBooleanMath": 1, "GeometryNodeSwitch": 1, "GeometryNodeMenuSwitch": 1,
        "GeometryNodeSampleIndex": 3, "GeometryNodeCaptureAttribute": 1, "GeometryNodeDuplicateElements": 1,
        "GeometryNodeDeleteGeometry": 2, "GeometryNodeStoreNamedAttribute": 2, "ShaderNodeMapRange": 3,
        "ShaderNodeTexNoise": 3, "FunctionNodeAlignRotationToVector": 2, "GeometryNodeMeshToPoints": 1,
        "GeometryNodeAttributeDomainSize": 1,
    }.get(n.bl_idname, 0)
    return 40.0 + _ROW * rows + 26.0 * props


def _arrange_frame(nodes, links):
    """Places a frame's nodes in columns, left to right along their links. Returns the
    (width, height) the nodes take and sets their positions relative to (0, 0), top left."""
    inside = set(nodes)
    feeds = {n: [] for n in nodes}
    for link in links:
        if link.from_node in inside and link.to_node in inside and link.from_node != link.to_node:
            feeds[link.to_node].append(link.from_node)
    column = {}

    def col(n, seen=()):
        if n not in column:
            column[n] = 1 + max((col(m, seen + (n,)) for m in feeds[n] if m not in seen), default=-1)
        return column[n]
    for n in nodes:
        col(n)
    columns = {}
    for n in nodes:
        columns.setdefault(column[n], []).append(n)
    x = 0.0
    height = 0.0
    order = {n: i for i, n in enumerate(nodes)}
    place_y = {}
    for c in sorted(columns):
        members = columns[c]
        # Under the nodes that feed them, roughly, to keep links short.
        members.sort(key=lambda n: (sum(place_y.get(m, 0.0) for m in feeds[n]) / max(len(feeds[n]), 1)
                                    if feeds[n] else order[n] * 1000.0, order[n]))
        y = 0.0
        width = 0.0
        for n in members:
            place_y[n] = y
            n.location = (x, -y)
            y += _node_height(n) + 24.0
            width = max(width, n.width)
        height = max(height, y)
        x += width + 50.0
    return x, height


def _layout(tree, stages, output):
    """Lays out the frames in columns (stages, each a list of frame labels, top to bottom), with the
    nodes inside each frame arranged by _arrange_frame()."""
    frames = {f.label: f for f in tree.nodes if f.bl_idname == "NodeFrame"}
    pad, head = 40.0, 60.0
    sizes = {}
    for label, f in frames.items():
        members = [n for n in tree.nodes if n.parent == f]
        # Positions relative to the frame while arranging; moved into place below.
        for n in members:
            n.parent = None
        sizes[label] = (_arrange_frame(members, tree.links), members)
    x = 0.0
    for stage in stages:
        y = 0.0
        width = 0.0
        for label in stage:
            (w, h), members = sizes[label]
            for n in members:
                n.location = (n.location.x + x + pad, n.location.y - y - head)
                n.parent = frames[label]
            y += h + head + pad + 80.0
            width = max(width, w)
        x += width + 2 * pad + 120.0
    output.location = (x, -60.0)
    for n in tree.nodes:
        n.select = False


def _interface(tree):
    """The group's inputs, in panels like Houdini's Pyro Burst Source."""
    iface = tree.interface

    def sock(name, kind, desc, default=None, lo=None, hi=None, subtype=None, panel=None, in_out='INPUT'):
        s = iface.new_socket(name, in_out=in_out, socket_type=kind, parent=panel)
        s.description = desc
        if subtype:
            try:
                s.subtype = subtype
            except TypeError:
                pass  # Not every socket type has every subtype.
        if default is not None and kind != 'NodeSocketMenu':
            s.default_value = default
        if lo is not None:
            s.min_value = lo
        if hi is not None:
            s.max_value = hi
        return s

    sock("Centers", 'NodeSocketGeometry', "Points where bursts go off, one burst each. Empty: one burst at "
         "the object's origin")
    sock("Seed", 'NodeSocketInt', "A different burst for each seed", default=0)
    p = iface.new_panel("Shape", default_closed=True)
    sock("Type", 'NodeSocketMenu', "Aerial: trails shoot out all around. Ground: only upwards, and nothing "
         "below the burst centre", panel=p)
    sock("Size", 'NodeSocketFloat', "How far the longest trails reach from the centre when the burst is done",
         default=2.0, lo=0.0, subtype='DISTANCE', panel=p)
    sock("Trails", 'NodeSocketInt', "How many trails shoot out of each burst", default=25, lo=1, hi=10000,
         panel=p)
    sock("Roundness", 'NodeSocketFloat', "1: every trail as long as Size, a round burst. Lower: trails of "
         "random lengths, a ragged burst", default=0.3, lo=0.0, hi=1.0, subtype='FACTOR', panel=p)
    sock("Thickness", 'NodeSocketFloat', "Width of each trail at its wide inner end, as a share of its "
         "length. The trails narrow to a point at their tips", default=0.2, lo=0.0, hi=1.0, subtype='FACTOR',
         panel=p)
    sock("Lift", 'NodeSocketFloat', "Bends the trails upwards. 0: straight out from the centre", default=0.25,
         lo=0.0, hi=1.0, subtype='FACTOR', panel=p)
    sock("Point Separation", 'NodeSocketFloat', "Distance between the points that fill the trails. About the "
         "Pyro voxel size or a little less. Smaller makes many more points", default=0.04, lo=0.001,
         subtype='DISTANCE', panel=p)
    p = iface.new_panel("Timing", default_closed=True)
    sock("Start Frame", 'NodeSocketFloat', "When the burst goes off", default=1.0, panel=p)
    sock("Duration", 'NodeSocketFloat', "How many frames the burst expands and emits for", default=8.0,
         lo=0.1, panel=p)
    sock("Start Size", 'NodeSocketFloat', "Size of the burst when it goes off, as a share of its full size",
         default=0.1, lo=0.0, hi=1.0, subtype='FACTOR', panel=p)
    sock("Ease Out", 'NodeSocketFloat', "How suddenly the burst slows down. 1: a steady speed. Higher: it "
         "shoots out fast and then slows", default=3.0, lo=1.0, hi=10.0, panel=p)
    sock("Stagger", 'NodeSocketFloat', "With several centers: each burst goes off up to this many frames "
         "later than Start Frame, at random", default=0.0, lo=0.0, panel=p)
    p = iface.new_panel("Emission", default_closed=True)
    sock("Density", 'NodeSocketFloat', "Smoke made (times the source's Density)", default=1.0, lo=0.0, panel=p)
    sock("Temperature", 'NodeSocketFloat', "Heat (times the source's Temperature)", default=1.0, lo=0.0,
         panel=p)
    sock("Fuel", 'NodeSocketFloat', "Fuel that burns into fire when Combustion is on (times the source's "
         "Fuel)", default=1.0, lo=0.0, panel=p)
    sock("Pressure", 'NodeSocketFloat', "Pushes the smoke outwards, the blast (times the source's Pressure)",
         default=1.0, lo=0.0, panel=p)
    sock("Velocity", 'NodeSocketFloat', "Multiplies the outward speed the points give the smoke. At 1 it "
         "matches how fast the burst expands", default=1.0, lo=0.0, panel=p)
    sock("Color", 'NodeSocketColor', "Smoke color (used when the source's Color is on)",
         default=(1.0, 1.0, 1.0, 1.0), panel=p)
    sock("Breakup", 'NodeSocketFloat', "Breaks the emission up with noise, for more detail. 0: even",
         default=0.5, lo=0.0, hi=1.0, subtype='FACTOR', panel=p)
    sock("Fade Out", 'NodeSocketBool', "Emits less towards the end of the Duration, so the blast dies down",
         default=True, panel=p)
    sock("Points", 'NodeSocketGeometry', "The burst's points: output them from the source object's modifier, "
         "with the Pyro source's Emit From set to Geometry Nodes", in_out='OUTPUT')


def _nodes(tree):
    b = _B(tree)

    # ---- Burst centres: the input's points (or the origin) ----
    b.frame("Burst Centers (empty: the origin)")
    G = b.inp(-16, -8)
    realize = b.node("GeometryNodeRealizeInstances", -15, -8)
    b.set(realize.inputs["Geometry"], G["Centers"])
    parts = b.node("GeometryNodeSeparateComponents", -14, -8)
    b.set(parts.inputs[0], realize.outputs[0])
    verts = b.node("GeometryNodeMeshToPoints", -13, -9, mode='VERTICES')
    b.set(verts.inputs["Mesh"], parts.outputs["Mesh"])
    joined = b.node("GeometryNodeJoinGeometry", -12, -8)
    b.set(joined.inputs[0], parts.outputs["Point Cloud"])
    b.set(joined.inputs[0], verts.outputs[0])
    count = b.node("GeometryNodeAttributeDomainSize", -11, -10, component='POINTCLOUD')
    b.set(count.inputs[0], joined.outputs[0])
    has = b.node("FunctionNodeCompare", -10, -10, data_type='INT', operation='GREATER_THAN')
    b.set(has.inputs["A"], count.outputs["Point Count"])
    has.inputs["B"].default_value = 0
    origin = b.node("GeometryNodePoints", -11, -7)
    origin.inputs["Count"].default_value = 1
    centers = b.node("GeometryNodeSwitch", -9, -8, input_type='GEOMETRY', label="Centers")
    b.set(centers.inputs["Switch"], has.outputs[0])
    b.set(centers.inputs["False"], origin.outputs[0])
    b.set(centers.inputs["True"], joined.outputs[0])
    n_centers = b.math('MAXIMUM', count.outputs["Point Count"], 1.0, -9, -10, label="Burst Count")

    # ---- Trail starts: one point per trail, inside a small core around its burst's centre ----
    b.frame("Create Trail Starts")
    G = b.inp(-16, 0)
    points = b.node("GeometryNodePoints", -9, 0, label="One Point per Trail")
    b.set(points.inputs["Count"], b.math('MULTIPLY', G["Trails"], n_centers, -12, 0))
    index = b.node("GeometryNodeInputIndex", -16, 2).outputs[0]
    burst = b.math('FLOOR', b.math('DIVIDE', index, G["Trails"], -15, 2), x=-14, y=2, label="Burst Index")
    centre = b.node("GeometryNodeSampleIndex", -12, 2, data_type='FLOAT_VECTOR', domain='POINT',
                    label="Burst Center")
    b.set(centre.inputs["Geometry"], centers.outputs[0])
    b.set(centre.inputs["Value"], b.node("GeometryNodeInputPosition", -13, 3).outputs[0])
    b.set(centre.inputs["Index"], burst)

    # A random direction, even all around (Ground: folded up into the top half).
    b.frame("Random Direction (Ground: Upper Half)")
    G = b.inp(-16, 5)
    seed = G["Seed"]
    z = b.random(-1.0, 1.0, None, seed, -15, 5, label="Height")
    phi = b.random(0.0, 2.0 * math.pi, None, b.math('ADD', seed, 1.0, -15, 6), -14, 6, label="Angle")
    ring = b.math('SQRT', b.math('SUBTRACT', 1.0, b.math('MULTIPLY', z, z, -14, 7), -13, 7), x=-12, y=7)
    ground = b.node("GeometryNodeMenuSwitch", -14, 4, data_type='BOOLEAN', label="Type")
    ground.enum_items[0].name = "Aerial"
    ground.enum_items[1].name = "Ground"
    b.set(ground.inputs["Menu"], G["Type"])
    ground.inputs["Aerial"].default_value = False
    ground.inputs["Ground"].default_value = True
    up_z = b.node("GeometryNodeSwitch", -12, 5, input_type='FLOAT')
    b.set(up_z.inputs["Switch"], ground.outputs[0])
    b.set(up_z.inputs["False"], z)
    b.set(up_z.inputs["True"], b.math('ABSOLUTE', z, x=-13, y=5))
    away = b.combine(b.math('MULTIPLY', ring, b.math('COSINE', phi, x=-12, y=8), -11, 7),
                     b.math('MULTIPLY', ring, b.math('SINE', phi, x=-12, y=9), -11, 8),
                     up_z.outputs[0], -10, 6)

    # Start inside a core a quarter of the Size across, more of them near the middle.
    b.frame("Start Inside the Core")
    G = b.inp(-11, 2)
    core = b.math('MULTIPLY', b.math('MULTIPLY', G["Size"], 0.25, -10, 2),
                  b.random(0.0, 1.0, None, b.math('ADD', G["Seed"], 2.0, -10, 3), -9, 3), -8, 2)
    start = b.vmath('ADD', centre.outputs[0], b.vmath('SCALE', away, core, -7, 3), -6, 2, label="Trail Start")
    b.set(points.inputs["Position"], start)

    # ---- Trail shape: direction, length, width ----
    b.frame("Trail Direction, Length and Width")
    G = b.inp(-9, 10)
    up = (0.0, 0.0, 1.0)
    lifted = b.vmath('ADD', away, b.vmath('SCALE', b.vmath('SUBTRACT', up, away, -8, 11), G["Lift"], -7, 11),
                     -6, 10)
    direction = b.vmath('NORMALIZE', lifted, x=-5, y=10, label="Direction")
    length = b.math('MULTIPLY', G["Size"],
                    b.random(G["Roundness"], 1.0, None, b.math('ADD', G["Seed"], 3.0, -8, 13), -7, 13), -6, 13,
                    label="Length")
    width = b.math('MULTIPLY', length, G["Thickness"], -5, 13, label="Width")
    aim = b.node("FunctionNodeAlignRotationToVector", -4, 10, axis='Z')
    b.set(aim.inputs["Vector"], direction)
    # Points to fill it with: the cone's volume over the separation cubed (at most 100000 a trail).
    sep = G["Point Separation"]
    volume = b.math('MULTIPLY', b.math('MULTIPLY', b.math('MULTIPLY', width, width, -4, 13), length, -3, 13),
                    math.pi / 3.0, -2, 13, label="Cone Volume")
    fill = b.math('MINIMUM', b.math('CEIL', b.math('DIVIDE', volume, b.math('POWER', sep, 3.0, -3, 14), -1, 13),
                                    x=0, y=13), 100000.0, 1, 13, label="Points in Trail")

    capture = b.node("GeometryNodeCaptureAttribute", -2, 0, domain='POINT', label="Keep per Trail")
    b.set(capture.inputs["Geometry"], points.outputs[0])
    items = {}
    for name, kind, value in (("Center", 'VECTOR', centre.outputs[0]), ("Burst", 'FLOAT', burst),
                              ("Rotation", 'ROTATION', aim.outputs[0]), ("Length", 'FLOAT', length),
                              ("Width", 'FLOAT', width), ("Start", 'VECTOR', start)):
        capture.capture_items.new(kind, name)
        b.set(capture.inputs[name], value)
        items[name] = capture.outputs[name]

    # ---- Fill each trail (a cone, wide at the inner end) with evenly spread random points ----
    b.frame("Fill Trails With Points")
    G = b.inp(0, 4)
    dup = b.node("GeometryNodeDuplicateElements", 1, 0, domain='POINT')
    b.set(dup.inputs["Geometry"], capture.outputs["Geometry"])
    b.set(dup.inputs["Amount"], fill)
    pid = b.node("GeometryNodeInputIndex", 0, 2).outputs[0]
    u = b.random(0.0, 1.0, pid, b.math('ADD', G["Seed"], 4.0, 1, 3), 2, 2, label="Along")
    v = b.random(0.0, 1.0, pid, b.math('ADD', G["Seed"], 5.0, 1, 4), 2, 3, label="Out")
    w = b.random(0.0, 2.0 * math.pi, pid, b.math('ADD', G["Seed"], 6.0, 1, 5), 2, 4, label="Around")
    L = items["Length"]
    # Distance from the tip: more points towards the wide end, as the cone is wider there.
    from_tip = b.math('MULTIPLY', L, b.math('POWER', u, 1.0 / 3.0, 3, 2), 4, 2, label="From Tip")
    radial = b.math('MULTIPLY', b.math('MULTIPLY', items["Width"], b.math('DIVIDE', from_tip, L, 5, 3), 6, 3),
                    b.math('SQRT', v, x=3, y=3), 7, 3, label="Out From Axis")
    # The inner end sits a quarter of the length behind the trail's start.
    local = b.combine(b.math('MULTIPLY', radial, b.math('COSINE', w, x=3, y=4), 8, 4),
                      b.math('MULTIPLY', radial, b.math('SINE', w, x=3, y=5), 8, 5),
                      b.math('SUBTRACT', b.math('MULTIPLY', L, 0.75, 4, 3), from_tip, 5, 2), 9, 3)
    turn = b.node("FunctionNodeRotateVector", 10, 3)
    b.set(turn.inputs["Vector"], local)
    b.set(turn.inputs["Rotation"], items["Rotation"])
    placed = b.node("GeometryNodeSetPosition", 12, 0, label="Full-Size Position")
    b.set(placed.inputs["Geometry"], dup.outputs["Geometry"])
    b.set(placed.inputs["Position"], b.vmath('ADD', items["Start"], turn.outputs[0], 11, 3))
    # Ground: nothing below the centre.
    below = b.node("FunctionNodeCompare", 11, 5, data_type='FLOAT', operation='LESS_THAN')
    b.set(below.inputs["A"], b.xyz(b.node("GeometryNodeInputPosition", 9, 6).outputs[0], 10, 5)[2])
    b.set(below.inputs["B"], b.xyz(items["Center"], 10, 6)[2])
    cut = b.node("FunctionNodeBooleanMath", 12, 5, operation='AND')
    b.set(cut.inputs[0], ground.outputs[0])
    b.set(cut.inputs[1], below.outputs[0])

    # ---- Timing: how far through its burst each point is ----
    b.frame("Timing")
    G = b.inp(0, 9)
    time = b.node("GeometryNodeInputSceneTime", 0, 8)
    frame = time.outputs["Frame"]
    fps = b.math('DIVIDE', frame, time.outputs["Seconds"], 1, 8, label="Frames per Second")
    delay = b.random(0.0, G["Stagger"], items["Burst"], b.math('ADD', G["Seed"], 7.0, 1, 10), 2, 10,
                     label="Stagger")
    begin = b.math('ADD', G["Start Frame"], delay, 3, 9, label="Burst Start")
    progress = b.math('DIVIDE', b.math('SUBTRACT', frame, begin, 4, 8), G["Duration"], 5, 8, label="Progress")
    outside = b.node("FunctionNodeBooleanMath", 7, 9, operation='OR', label="Not Bursting")
    early = b.node("FunctionNodeCompare", 6, 9, data_type='FLOAT', operation='LESS_THAN')
    b.set(early.inputs["A"], progress)
    early.inputs["B"].default_value = 0.0
    late = b.node("FunctionNodeCompare", 6, 10, data_type='FLOAT', operation='GREATER_THAN')
    b.set(late.inputs["A"], progress)
    late.inputs["B"].default_value = 1.0
    b.set(outside.inputs[0], early.outputs[0])
    b.set(outside.inputs[1], late.outputs[0])
    t = b.math('MINIMUM', b.math('MAXIMUM', progress, 0.0, 6, 8), 1.0, 7, 8, label="0 to 1")
    left = b.math('SUBTRACT', 1.0, t, 8, 8, label="Left")
    grow = b.math('SUBTRACT', 1.0, G["Start Size"], 8, 11, label="Growth")
    # Size: Start Size + Growth x (1 - Left^Ease Out), fast at first, slowing down.
    ease = b.math('SUBTRACT', 1.0, b.math('POWER', left, G["Ease Out"], 9, 8), 10, 8)
    scale = b.math('ADD', G["Start Size"], b.math('MULTIPLY', grow, ease, 11, 8), 12, 8, label="Size Now")
    # How fast that grows, per second: Growth x Ease Out x Left^(Ease Out - 1) / Duration x fps.
    rate = b.math('MULTIPLY', b.math('MULTIPLY', grow, G["Ease Out"], 9, 11),
                  b.math('POWER', left, b.math('SUBTRACT', G["Ease Out"], 1.0, 9, 12), 10, 12), 11, 11)
    per_second = b.math('MULTIPLY', b.math('DIVIDE', rate, G["Duration"], 12, 11), fps, 13, 11,
                        label="Growth per Second")
    # The size a frame earlier, for the trails (where each point was a frame ago).
    t_prev = b.math('MINIMUM', b.math('MAXIMUM', b.math('SUBTRACT', progress, b.math('DIVIDE', 1.0, G["Duration"],
                                                                                   5, 13), 6, 13), 0.0, 7, 13),
                    1.0, 8, 13, label="A Frame Earlier")
    ease_prev = b.math('SUBTRACT', 1.0, b.math('POWER', b.math('SUBTRACT', 1.0, t_prev, 9, 14), G["Ease Out"], 10, 14),
                       11, 14)
    scale_prev = b.math('ADD', G["Start Size"], b.math('MULTIPLY', grow, ease_prev, 12, 14), 13, 14,
                        label="Size a Frame Earlier")

    # ---- Expand: points move out from their burst's centre ----
    b.frame("Expand")
    G = b.inp(12, 1)
    drop = b.node("FunctionNodeBooleanMath", 13, 5, operation='OR')
    b.set(drop.inputs[0], cut.outputs[0])
    b.set(drop.inputs[1], outside.outputs[0])
    delete = b.node("GeometryNodeDeleteGeometry", 14, 0, domain='POINT', mode='ALL',
                    label="Only While Bursting")
    b.set(delete.inputs["Geometry"], placed.outputs[0])
    b.set(delete.inputs["Selection"], drop.outputs[0])
    keep = b.node("GeometryNodeCaptureAttribute", 15, -1, domain='POINT', label="Keep Full-Size Offset")
    b.set(keep.inputs["Geometry"], delete.outputs[0])
    keep.capture_items.new('VECTOR', "From Center")
    b.set(keep.inputs["From Center"], b.vmath('SUBTRACT', b.node("GeometryNodeInputPosition", 13, 2).outputs[0],
                                              items["Center"], 14, 2))
    offset = keep.outputs["From Center"]
    moved = b.node("GeometryNodeSetPosition", 16, 0)
    b.set(moved.inputs["Geometry"], keep.outputs["Geometry"])
    b.set(moved.inputs["Position"], b.vmath('ADD', items["Center"], b.vmath('SCALE', offset, scale, 15, 2),
                                            16, 2))
    radius = b.node("GeometryNodeSetPointRadius", 17, 0)
    b.set(radius.inputs["Points"], moved.outputs[0])
    # Points spread apart as the burst grows: radius a bit over their spacing.
    b.set(radius.inputs["Radius"], b.math('MULTIPLY', b.math('MULTIPLY', G["Point Separation"], 1.25, 13, 1),
                                          scale, 17, 2))
    velocity = b.vmath('SCALE', offset, b.math('MULTIPLY', per_second, G["Velocity"], 14, 3), 15, 3,
                       label="Velocity")
    # Where the point was a frame ago: Pyro emits along the way from there (its trail), which
    # follows the real motion however strong the Velocity push is.
    trail_start = b.vmath('ADD', items["Center"], b.vmath('SCALE', offset, scale_prev, 15, 4), 16, 4,
                          label="Trail Start")

    # ---- Emission: what each point puts into the smoke ----
    b.frame("Emission (Breakup and Fade Out)")
    G = b.inp(12, 6)
    noise = b.node("ShaderNodeTexNoise", 14, 6, noise_dimensions='4D')
    b.set(noise.inputs["Vector"], offset)
    b.set(noise.inputs["W"], b.math('ADD', b.math('MULTIPLY', G["Seed"], 1.7, 13, 8),
                                    b.math('MULTIPLY', items["Burst"], 3.1, 13, 9), 14, 8))
    b.set(noise.inputs["Scale"], b.math('DIVIDE', 3.0, b.math('MAXIMUM', G["Size"], 0.001, 13, 7), 14, 7))
    noise.inputs["Detail"].default_value = 3.0
    clumps = b.node("ShaderNodeMapRange", 15, 6, clamp=True)
    b.set(clumps.inputs["Value"], noise.outputs["Fac"])
    clumps.inputs["From Min"].default_value = 0.35
    clumps.inputs["From Max"].default_value = 0.65
    breakup = b.math('ADD', b.math('SUBTRACT', 1.0, G["Breakup"], 15, 8),
                     b.math('MULTIPLY', G["Breakup"], clumps.outputs[0], 16, 7), 17, 7, label="Breakup")
    fade = b.node("GeometryNodeSwitch", 16, 9, input_type='FLOAT', label="Fade Out")
    b.set(fade.inputs["Switch"], G["Fade Out"])
    fade.inputs["False"].default_value = 1.0
    b.set(fade.inputs["True"], b.math('SUBTRACT', 1.0, b.math('POWER', t, 3.0, 15, 9), 16, 10))
    strength = b.math('MULTIPLY', breakup, fade.outputs[0], 18, 7)

    b.frame("Store Attributes for Pyro")
    G = b.inp(17, 3)
    geo = b.store(radius.outputs[0], "velocity", 'FLOAT_VECTOR', velocity, 18, 0)
    geo = b.store(geo, "trail_start", 'FLOAT_VECTOR', trail_start, 19, 0)
    x = 20
    for name in ("Density", "Temperature", "Fuel"):
        geo = b.store(geo, name.lower(), 'FLOAT', b.math('MULTIPLY', G[name], strength, x, 3), x, 0)
        x += 1
    geo = b.store(geo, "pressure", 'FLOAT', b.math('MULTIPLY', G["Pressure"], fade.outputs[0], x, 3), x, 0)
    x += 1
    geo = b.store(geo, "color", 'FLOAT_COLOR', G["Color"], x, 0)
    b.parent = None
    go = b.node("NodeGroupOutput", x + 1, 0)
    b.set(go.inputs["Points"], geo)
    b.finish()
    _layout(tree, [["Burst Centers (empty: the origin)", "Create Trail Starts",
                    "Random Direction (Ground: Upper Half)", "Start Inside the Core"],
                   ["Trail Direction, Length and Width"],
                   ["Fill Trails With Points", "Timing"],
                   ["Expand", "Emission (Breakup and Fade Out)"],
                   ["Store Attributes for Pyro"]], go)
    # The Type menu's default, now that the menu switch gives it its items.
    for item in tree.interface.items_tree:
        if item.item_type == 'SOCKET' and item.socket_type == 'NodeSocketMenu':
            try:
                item.default_value = 'Aerial'
            except TypeError:
                pass


def _signature(tree):
    return [(i.in_out, i.socket_type, i.name) for i in tree.interface.items_tree if i.item_type == 'SOCKET']


def keep_users(tree, renames=None):
    """Before a group's inputs and outputs are remade (a newer version changed them): remembers
    what every node using the group had, by socket name (values and links), and returns a function
    that puts it back on the remade sockets. Without it those nodes lose all their settings.
    renames: {old input name: new name} for inputs the newer version renamed."""
    renames = renames or {}
    def value(s):
        if not hasattr(s, "default_value"):
            return None
        v = s.default_value
        return tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
    saved = []
    for owner in bpy.data.node_groups:
        for node in owner.nodes:
            if getattr(node, "node_tree", None) != tree:
                continue
            ins = {}
            for s in node.inputs:
                ins.setdefault(renames.get(s.name, s.name), (s.type, value(s), [(l.from_node.name, l.from_socket.identifier)
                                                           for l in s.links]))
            outs = {}
            for s in node.outputs:
                outs.setdefault(s.name, [(l.to_node.name, l.to_socket.identifier) for l in s.links])
            saved.append((owner, node.name, ins, outs))

    def restore():
        for owner, name, ins, outs in saved:
            node = owner.nodes.get(name)
            if node is None:
                continue
            for s in node.inputs:
                if s.name not in ins:
                    continue
                kind, val, links = ins[s.name]
                if val is not None and kind == s.type and hasattr(s, "default_value"):
                    try:
                        s.default_value = val
                    except (TypeError, ValueError, AttributeError):
                        pass
                for other, ident in links:
                    n = owner.nodes.get(other)
                    sock = next((o for o in n.outputs if o.identifier == ident), None) if n else None
                    if sock is not None:
                        owner.links.new(sock, s)
            for s in node.outputs:
                for other, ident in outs.get(s.name, ()):
                    n = owner.nodes.get(other)
                    sock = next((i for i in n.inputs if i.identifier == ident), None) if n else None
                    if sock is not None:
                        owner.links.new(s, sock)
    return restore


def burst_group():
    """The Pyro Burst Source group: made if missing, rebuilt in place if an older version (its
    inputs are only remade when they changed, so nodes using it keep their links and values)."""
    tree = next((t for t in bpy.data.node_groups
                 if t.bl_idname == 'GeometryNodeTree' and t.get(_KEY) is not None), None)
    if tree is not None and tree.get(_KEY) == VERSION:
        return tree
    if tree is None:
        tree = bpy.data.node_groups.new(NAME, 'GeometryNodeTree')
    scratch = bpy.data.node_groups.new("_albos_burst_scratch", 'GeometryNodeTree')
    try:
        _interface(scratch)
        if _signature(tree) != _signature(scratch):
            restore = keep_users(tree)
            tree.interface.clear()
            _interface(tree)
            restore()
    finally:
        bpy.data.node_groups.remove(scratch)
    # Panels start closed, so the node isn't a wall of settings.
    for item in tree.interface.items_tree:
        if item.item_type == 'PANEL':
            item.default_closed = True
    tree.nodes.clear()
    _nodes(tree)
    tree.description = ("Makes an explosion's source points: trails of points shooting out from burst centers, expanding "
                        "and slowing down. For a Pyro source with Emit From set to Geometry Nodes")
    tree[_KEY] = VERSION
    tree.use_fake_user = True
    return tree


class ALBOS_PYRO_OT_add_burst_node(Operator):
    bl_idname = "albos_pyro.add_burst_node"
    bl_label = NAME
    bl_description = ("Makes an explosion's source points: trails of points shooting out from burst centers, expanding "
                      "and slowing down. For a Pyro source with Emit From set to Geometry Nodes")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and space.type == 'NODE_EDITOR' and space.tree_type == 'GeometryNodeTree' \
            and space.edit_tree is not None

    def invoke(self, context, event):
        group = burst_group()
        return bpy.ops.node.add_node('INVOKE_DEFAULT', type="GeometryNodeGroup", use_transform=True,
                                     settings=[{"name": "node_tree",
                                                "value": f"bpy.data.node_groups[{group.name!r}]"}])


def menu_burst(self, context):
    self.layout.operator(ALBOS_PYRO_OT_add_burst_node.bl_idname, icon='FORCE_FORCE')


@bpy.app.handlers.persistent
def on_load_post(*_args):
    """Files saved with an older Pyro Burst Source get the current one."""
    if any(t.get(_KEY) is not None and t.get(_KEY) != VERSION for t in bpy.data.node_groups):
        burst_group()


def register():
    bpy.utils.register_class(ALBOS_PYRO_OT_add_burst_node)
    bpy.types.NODE_MT_category_GEO_POINT.append(menu_burst)
    bpy.app.handlers.load_post.append(on_load_post)


def unregister():
    if on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load_post)
    bpy.types.NODE_MT_category_GEO_POINT.remove(menu_burst)
    bpy.utils.unregister_class(ALBOS_PYRO_OT_add_burst_node)
