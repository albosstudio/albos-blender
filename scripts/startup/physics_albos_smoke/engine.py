# SPDX-License-Identifier: GPL-2.0-or-later
# Albos Pyro: talking to the solver (bin/albos_smoke.exe, GPU or CPU).
#
# The solver runs as its own process. For every frame Blender exports the sources, colliders and
# sinks (world space, with velocities), writes a small manifest with the frame's settings, and
# waits for the solver to write smoke_NNNN.vdb. Bake mode writes to the cache folder; Replay mode
# writes to a temporary folder as the timeline plays.

import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
import time
import uuid

import bpy
import numpy as np

EXE_NAME = "albos_smoke.exe" if os.name == "nt" else "albos_smoke"
ROLE = {'SOURCE': 0, 'COLLIDER': 1, 'SINK': 2}

BLOCKED_HELP = ("Windows or your antivirus blocked Blender from changing files in {}. "
                "Allow blender.exe (and albos_smoke.exe) in your antivirus, or pick a cache folder "
                "outside Desktop and Documents")


# True in the Albos build (scripts/startup/physics_albos_smoke), False when installed as the Pyro
# add-on in official Blender.
BUILT_IN = __package__ == "physics_albos_smoke"


def solver_exe():
    path = os.path.join(os.path.dirname(__file__), "bin", EXE_NAME)
    if os.name != "nt":
        # macOS: copying or unzipping can lose the "this is a program" permission.
        try:
            mode = os.stat(path).st_mode
            if not mode & 0o100:
                os.chmod(path, mode | 0o755)
        except OSError:
            pass
    return path


def solver_env():
    """The solver needs OpenVDB and TBB, and the Microsoft C++ runtime. The add-on has them next to
    the solver (found first); the Albos build uses Blender's own copies."""
    env = os.environ.copy()
    blender_dir = os.path.dirname(bpy.app.binary_path)
    dirs = [os.path.join(blender_dir, d) for d in ("blender.shared", "blender.crt")]
    env["PATH"] = os.pathsep.join(dirs + [env.get("PATH", "")])
    return env


_devices = None


def devices():
    """[(id, name)] for every device the solver can run on, e.g. ("gpu:0", "NVIDIA GeForce RTX 4090"),
    ("cpu", "CPU (24 threads)"). Asked once per session."""
    global _devices
    if _devices is None:
        _devices = []
        try:
            flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
            out = subprocess.run([solver_exe(), "devices"], env=solver_env(), capture_output=True, text=True,
                                 timeout=20, creationflags=flags).stdout
            for line in out.splitlines():
                if "|" in line:
                    ident, name = line.strip().split("|", 1)
                    _devices.append((ident, name))
        except Exception as e:
            print("Albos Pyro: could not list devices:", e)
    return _devices


def device_id(s):
    """The solver's name for the chosen device. A missing GPU falls back to the CPU in the solver."""
    try:
        return s.device or "gpu:0"
    except Exception:
        return "gpu:0"


def ensure_uid(ob):
    p = ob.albos_pyro
    if not p.uid:
        p.uid = uuid.uuid4().hex[:12]
    return p.uid


def work_dir(ob):
    """Scratch files (job, progress, exported meshes, replay frames) in the system temp folder,
    which antivirus folder protection leaves alone."""
    return os.path.join(tempfile.gettempdir(), "albos_pyro", ob.albos_pyro.uid or "solver")


def cache_dir(ob):
    path = bpy.path.abspath(ob.albos_pyro.solver.cache_directory)
    return os.path.normpath(os.path.join(path, bpy.path.clean_name(ob.name)))


def bake_dir(ob):
    """Where the baked frames are. Official Blender keeps volume files it has read in memory by
    file name (the Albos build checks whether they changed), so the add-on gives every bake its own
    folder; otherwise a new bake would show the old frames."""
    sub = ob.albos_pyro.solver.bake_folder
    return os.path.join(cache_dir(ob), sub) if sub else cache_dir(ob)


def _remove_frames(directory):
    for name in os.listdir(directory):
        if name.startswith("smoke_") and name.endswith((".vdb", ".tmp")):
            os.remove(os.path.join(directory, name))


def clear_bake(ob):
    """Deletes the baked frames, and old bake folders. PermissionError when Windows blocks it."""
    directory = cache_dir(ob)
    if os.path.isdir(directory):
        _remove_frames(directory)
        for name in os.listdir(directory):
            sub = os.path.join(directory, name)
            if name.startswith("bake_") and os.path.isdir(sub):
                try:
                    _remove_frames(sub)
                    os.rmdir(sub)
                except OSError:
                    pass  # Still in use: left for the next bake or Free Bake.
    ob.albos_pyro.solver.bake_folder = ""


def new_bake_dir(ob):
    """Clears the old bake and returns the (new) folder to bake into."""
    clear_bake(ob)
    if not BUILT_IN:
        ob.albos_pyro.solver.bake_folder = "bake_" + uuid.uuid4().hex[:8]
    directory = bake_dir(ob)
    os.makedirs(directory, exist_ok=True)
    return directory


def frame_path(directory, frame):
    return os.path.join(directory, f"smoke_{frame:04d}.vdb")


def scene_fps(scene):
    return scene.render.fps / scene.render.fps_base


def is_solver(ob):
    """The Pyro object: a Volume object with Pyro physics."""
    return ob is not None and ob.type == 'VOLUME' and ob.albos_pyro.enabled


def solvers(scene):
    return [o for o in scene.objects if is_solver(o)]


def emitters(scene):
    return [o for o in scene.objects
            if o.type == 'MESH' and o.albos_pyro.enabled and o.albos_pyro.type in ROLE]


# Modifiers whose result never changes over time on their own.
STATIC_MODIFIERS = {'SUBSURF', 'MIRROR', 'BEVEL', 'SOLIDIFY', 'TRIANGULATE', 'WELD', 'EDGE_SPLIT',
                    'DECIMATE', 'REMESH', 'WIREFRAME', 'SCREW', 'SMOOTH', 'MULTIRES'}


PYRO_PATH = "albos_pyro."


def _fcurves(id_data):
    """F-curves of the ID's active action (empty when there is none)."""
    ad = getattr(id_data, "animation_data", None) if id_data is not None else None
    if not ad or not ad.action:
        return []
    try:
        from bpy_extras import anim_utils
        bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
        return list(bag.fcurves) if bag else []
    except Exception:
        return list(getattr(ad.action, "fcurves", []))


def _has_animation(id_data, ignore_pyro=False):
    """True when the ID is animated. With ignore_pyro, plain keyframes on Pyro settings don't
    count: those are evaluated ahead of time (see pyro_curves)."""
    ad = getattr(id_data, "animation_data", None) if id_data is not None else None
    if not ad:
        return False
    if len(ad.drivers) or len(ad.nla_tracks):
        return True
    if not ad.action:
        return False
    if not ignore_pyro:
        return True
    return any(not fc.data_path.startswith(PYRO_PATH) for fc in _fcurves(id_data))


def pyro_curves(ob):
    """{data path: [(array index, F-curve)]} for the keyframed Pyro settings of an object."""
    out = {}
    for fc in _fcurves(ob):
        if fc.data_path.startswith(PYRO_PATH):
            out.setdefault(fc.data_path[len(PYRO_PATH):], []).append((fc.array_index, fc))
    return out


def _signature(rna):
    """The settings of an RNA struct (keyframe, F-curve modifier, driver), for fingerprints."""
    vals = []
    for prop in rna.bl_rna.properties:
        if prop.identifier == "rna_type" or prop.type in {'POINTER', 'COLLECTION'}:
            continue
        v = getattr(rna, prop.identifier)
        vals.append(tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v)
    return tuple(vals)


def _curve_signature(fc):
    keys = tuple((tuple(k.co), tuple(k.handle_left), tuple(k.handle_right), k.interpolation, k.easing)
                 for k in fc.keyframe_points)
    mods = tuple((m.type, _signature(m)) for m in fc.modifiers)
    return (fc.array_index, fc.extrapolation, fc.mute, keys, mods)


class Settings:
    """Reads a Pyro property group, with keyframed values taken at `frame` instead of the
    current frame (so frames ahead can be sent without moving the timeline)."""

    __slots__ = ("_pg", "_prefix", "_curves", "_frame")

    def __init__(self, pg, prefix="", curves=None, frame=None):
        self._pg, self._prefix, self._curves, self._frame = pg, prefix, curves or {}, frame

    def __getattr__(self, name):
        v = getattr(self._pg, name)
        path = self._prefix + name
        if isinstance(v, bpy.types.PropertyGroup):
            return Settings(v, path + ".", self._curves, self._frame)
        curves = self._curves.get(path) if self._frame is not None else None
        if not curves:
            return v
        prop = self._pg.bl_rna.properties[name]

        def convert(x):
            if prop.type == 'BOOLEAN':
                return x >= 0.5
            if prop.type == 'INT':
                return int(round(x))
            if prop.type == 'ENUM':
                for item in prop.enum_items:
                    if item.value == int(round(x)):
                        return item.identifier
                return v
            return x

        if getattr(prop, "is_array", False) and prop.array_length > 0:
            vals = list(v)
            for index, fc in curves:
                vals[index] = convert(fc.evaluate(self._frame))
            return vals
        return convert(curves[0][1].evaluate(self._frame))


def _animated(ob):
    """True when the object might move or change shape over time."""
    while ob is not None:
        if _has_animation(ob, ignore_pyro=True) or len(ob.constraints) or ob.rigid_body is not None:
            return True
        for m in ob.modifiers:
            if m.type not in STATIC_MODIFIERS:
                return True
        data = ob.data
        if _has_animation(data):
            return True
        keys = getattr(data, "shape_keys", None)
        if keys is not None and _has_animation(keys):
            return True
        ob = ob.parent
    return False


def is_static(scene, solver_ob):
    """True when nothing the simulation reads changes over time: every frame sends the same
    objects and settings, so frames can be sent ahead without moving the timeline."""
    if _animated(solver_ob):
        return False
    for e in emitters(scene):
        if e.albos_pyro.type == 'SOURCE' and e.albos_pyro.emit_from in POINT_MODES:
            return False
        if _animated(e):
            return False
    return True


# --- The Pyro object (a Volume object that shows the simulation). ---

def smoke_material():
    """Smoke with fire: density scatters, the flame field glows."""
    mat = bpy.data.materials.get("Pyro")
    if mat is None:
        mat = bpy.data.materials.new("Pyro")
        mat.use_nodes = True
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (300, 0)
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 2.0
        flame = nt.nodes.new("ShaderNodeAttribute")
        flame.attribute_name = "flame"
        flame.location = (-600, -200)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-380, -120)
        ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        ramp.color_ramp.elements[1].color = (1.0, 0.75, 0.3, 1.0)
        mid = ramp.color_ramp.elements.new(0.35)
        mid.color = (1.0, 0.18, 0.02, 1.0)
        strength = nt.nodes.new("ShaderNodeMath")
        strength.operation = 'MULTIPLY'
        strength.inputs[1].default_value = 20.0
        strength.location = (-380, -340)
        nt.links.new(flame.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(flame.outputs["Fac"], strength.inputs[0])
        nt.links.new(ramp.outputs["Color"], pv.inputs["Emission Color"])
        nt.links.new(strength.outputs[0], pv.inputs["Emission Strength"])
        nt.links.new(pv.outputs[0], out.inputs["Volume"])
    return mat


def setup_pyro_object(ob):
    """Display and transform settings of a Pyro object. The simulation is in world space, so the
    object stays at the origin."""
    ensure_uid(ob)
    vol = ob.data
    if not len(vol.materials):
        vol.materials.append(smoke_material())
    # Solid-mode display as thick as Mantaflow smoke (Mantaflow draws at 10x density).
    vol.display.density = 10.0
    ob.matrix_world.identity()
    ob.lock_location = (True, True, True)
    ob.lock_rotation = (True, True, True)
    ob.lock_scale = (True, True, True)


def show_frames(ob, directory, first, last):
    """Points the Pyro object at frames first..last in directory."""
    if ob is None or ob.type != 'VOLUME':
        return
    vol = ob.data
    if last < first:
        vol.filepath = ""
        return
    path = frame_path(directory, first)
    if vol.filepath != path:
        vol.filepath = path
    vol.is_sequence = True
    vol.sequence_mode = 'CLIP'
    vol.frame_start = first
    vol.frame_offset = first - 1
    vol.frame_duration = last - first + 1


# --- Settings for the solver. ---

def _f(v):
    return f"{v:.6g}"


def control_lines(name, d):
    """Control field: scales the strength by the field, remapped from the control range to 0..1."""
    if d.control_field == 'NONE':
        return [f"{name}.ctl.scale=none", f"{name}.ctl.field=off"]
    return [f"{name}.ctl.scale=none", f"{name}.ctl.field={d.control_field.lower()}",
            f"{name}.ctl.min={_f(d.control_min)}", f"{name}.ctl.max={_f(d.control_max)}", f"{name}.ctl.ramp=0,1"]


def _substep_lines(s):
    """Main Substeps is the most steps per frame; Adaptive picks fewer when the smoke is slow."""
    if s.use_adaptive_substeps:
        lo = min(s.min_substeps, s.substeps)
        return [f"substeps={lo}", f"maxsubsteps={s.substeps}", f"cfl={_f(s.cfl_condition)}"]
    return [f"substeps={s.substeps}"]


HONEY_VISCOSITY = 0.005  # m^2/s: honey's kinematic viscosity.


def viscosity_m2s(strength):
    """Viscosity Strength (0 none, 1 honey) to kinematic viscosity in m^2/s. Squared, so the
    slider has room for the subtle values most smoke needs."""
    return HONEY_VISCOSITY * strength * strength


def setting_lines(ob, scene, frame=None, curves=None):
    """All solver settings as key=value lines. Sent every frame, so animated settings work.
    With `frame` and `curves` (from pyro_curves), keyframed settings are taken at that frame."""
    s = Settings(ob.albos_pyro, "", curves, frame).solver
    lines = [
        f"timescale={_f(s.time_scale)}", *_substep_lines(s),
        "advect=" + {'SINGLE': "single", 'BFECC': "bfecc"}.get(s.advect_mode, "maccormack"),
        "trace=" + s.trace_mode.lower(), f"tracecfl={_f(s.cfl)}",
        f"limiter={s.limiter.lower()}", f"hourglass={_f(s.hourglass)}",
        f"threshold={_f(s.activation_threshold)}", f"margin={s.margin}",
        f"levels={s.levels}", f"smooth={s.smooth_steps}", f"tolerance={_f(s.tolerance)}",
        f"maxiter={s.max_iterations}",
        f"src.density.scale={_f(s.density_scale)}", f"src.temperature.scale={_f(s.temperature_scale)}",
        f"src.velocity.scale={_f(s.velocity_scale)}", f"src.pressure.scale={_f(s.pressure_scale)}",
        f"src.fuel.scale={_f(s.fuel_scale)}",
        f"dissipation={_f(s.dissipation.value)}", f"dissipation.on={int(s.dissipation.enable)}",
        "dissipation.ctl.field=off",
        f"ddiff={_f(s.density_diffusion.value)}", f"ddiff.on={int(s.density_diffusion.enable)}",
        f"cooling={_f(s.cooling.value)}", f"cooling.on={int(s.cooling.enable)}",
        f"tdiff={_f(s.temperature_diffusion.value)}", f"tdiff.on={int(s.temperature_diffusion.enable)}",
    ]
    for a, bd in zip("xyz", (s.boundary_x, s.boundary_y, s.boundary_z)):
        lines += [f"bound.{a}.closed={int(bd.mode == 'CLOSED')}", f"bound.{a}.above={int(bd.side == 'ABOVE')}",
                  f"bound.{a}.value={_f(bd.value)}"]
    b = s.buoyancy
    # The solver takes the density's pull against Direction: Density Buoyancy is along it.
    lines += [f"buoyancy={_f(b.temperature)}", f"buoyancy.on={int(b.enable)}", f"buoyancy.density={_f(-b.density)}"]
    lines += [f"buoyancy.d{a}={_f(v)}" for a, v in zip("xyz", b.direction)]
    w = s.wind
    lines += [f"wind={_f(w.acceleration)}", f"wind.on={int(w.enable)}", f"wind.model={w.model.lower()}"]
    lines += [f"wind.v{a}={_f(v * w.strength)}" for a, v in zip("xyz", w.direction)]
    t = s.turbulence
    lines += [f"turb1={_f(t.strength)}", f"turb1.on={int(t.enable)}", f"turb1.size={_f(t.swirl_size)}",
              f"turb1.pulse={_f(1.0 / max(1e-3, t.speed))}", f"turb1.threshold={_f(t.threshold)}",
              "turb2.on=0", "turb3.on=0"] + control_lines("turb1", t)
    d = s.disturbance
    block = d.block_scale * s.division_size
    # Block-based only; the reference size is the block size, so Strength is the acceleration (m/s²)
    # of the blocks. Smaller layers: Houdini's defaults (they only show with blocks over ~4 voxels).
    lines += [f"dist1={_f(d.strength)}", f"dist1.on={int(d.enable)}", "dist1.mode=block",
              f"dist1.rotate={int(d.operation == 'ROTATE')}",
              f"dist1.ref={_f(block)}", f"dist1.block={_f(block)}", f"dist1.pulse={_f(1.0 / max(1e-3, d.speed))}",
              "dist1.rough=0.5", "dist1.octaves=3", "dist1.lac=2.1",
              f"dist1.thr.on={int(d.threshold_field != 'NONE')}",
              f"dist1.thr.field={'density' if d.threshold_field == 'NONE' else d.threshold_field.lower()}",
              f"dist1.thr.min={_f(d.threshold)}", "dist1.thr.max=0",
              "dist2.on=0", "dist3.on=0"]
    lines += control_lines("dist1", d) if d.use_control else ["dist1.ctl.scale=none", "dist1.ctl.field=off"]
    c = s.confinement
    lines += [f"confinement={_f(c.strength)}", f"confinement.on={int(c.enable)}",
              "confinement.ctl.scale=none"]
    cb = s.combustion
    lines += [f"combust.on={int(cb.enable)}", f"combust.ignition={_f(cb.ignition)}",
              f"combust.burn={_f(cb.burn_rate)}", f"combust.inefficiency={_f(cb.inefficiency)}",
              f"combust.heat={_f(cb.heat)}", f"combust.expansion={_f(cb.expansion)}",
              f"combust.smoke={_f(cb.smoke)}", f"combust.lifespan={_f(cb.flame_lifespan)}"]
    lines += [f"drag={_f(s.drag.coefficient)}", f"drag.on={int(s.drag.enable)}",
              f"viscosity={_f(viscosity_m2s(s.viscosity.strength))}", f"viscosity.on={int(s.viscosity.enable)}",
              "gravity.on=0", "force.on=0"]
    return lines


# Not part of the simulation (or covered elsewhere): changing these doesn't restart Replay.
HASH_SKIP = {"status", "baked_frame", "bake_folder", "cache_directory", "cache_type", "uid", "enabled", "smoke_object", "solver"}


def _walk(pg, prefix, curves, out):
    for prop in pg.bl_rna.properties:
        name = prop.identifier
        if name == "rna_type" or name in HASH_SKIP or prop.type == 'COLLECTION':
            continue
        path = prefix + name
        if prop.type == 'POINTER':
            v = getattr(pg, name)
            if isinstance(v, bpy.types.PropertyGroup):
                _walk(v, path + ".", curves, out)
            continue
        if path in curves:
            out.append((path, tuple(_curve_signature(fc) for _i, fc in curves[path])))
            continue
        v = getattr(pg, name)
        out.append((path, tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v))


ADVECT_KEY = "albos_pyro_advect"  # Marks the Pyro Advect Points node group.


def advected(scene):
    """Whether a Geometry Nodes modifier in the scene uses Pyro Advect Points. Replay then writes
    the velocity too, which it otherwise leaves out."""
    seen = set()

    def uses(tree):
        if tree is None or tree in seen:
            return False
        seen.add(tree)
        return bool(tree.get(ADVECT_KEY)) or any(
            uses(n.node_tree) for n in tree.nodes if n.bl_idname == "GeometryNodeGroup")
    return any(uses(m.node_group) for o in scene.objects for m in o.modifiers if m.type == 'NODES')


def settings_hash(ob, scene):
    """Changes whenever a setting that affects the simulation changes (not object motion, and not
    a keyframed setting moving along its curve: editing the curve itself does count)."""
    out = [("scene", scene.frame_start, scene_fps(scene)), ("advected", advected(scene))]
    _walk(ob.albos_pyro.solver, "solver.", pyro_curves(ob), out)
    for e in emitters(scene):
        out.append(("emitter", e.name))
        _walk(e.albos_pyro, "", pyro_curves(e), out)
    return hashlib.sha1(repr(out).encode()).hexdigest()


def used_fields(ob, scene):
    """Which fields anything sources (or burning makes). The rest stay out of the simulation."""
    s = ob.albos_pyro.solver
    use = {"density": False, "temperature": False, "fuel": False, "color": False}
    for e in emitters(scene):
        p = e.albos_pyro
        if p.type != 'SOURCE':
            continue
        curves = pyro_curves(e)
        for name in ("density", "temperature", "fuel"):
            if getattr(p, name) > 0.0 or name in curves:
                use[name] = True
        # Color is only simulated when it's saved.
        if s.out_color and (p.use_color or "use_color" in curves):
            use["color"] = True
    cb = s.combustion
    if use["fuel"] and (cb.enable or "solver.combustion.enable" in pyro_curves(ob)):
        use["density"] |= cb.smoke > 0.0
        use["temperature"] |= cb.heat > 0.0
    return use


# --- Export. ---

def evaluate_mesh(ob, depsgraph):
    ob_eval = ob.evaluated_get(depsgraph)
    me = ob_eval.to_mesh()
    try:
        me.calc_loop_triangles()
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
    finally:
        ob_eval.to_mesh_clear()
    m = np.array(ob_eval.matrix_world, dtype=np.float32)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    return co.astype(np.float32), tris


def evaluate_particles(ob, depsgraph):
    """Live particles: positions, velocities (m/s, from Blender's particle velocity), sizes and
    trail starts (where each particle was Trail Length frames ago, along its velocity, but not
    before it was born)."""
    p = ob.albos_pyro
    ob_eval = ob.evaluated_get(depsgraph)
    psys = ob_eval.particle_systems.get(p.particle_system) if p.particle_system else None
    if psys is None and len(ob_eval.particle_systems):
        psys = ob_eval.particle_systems[0]
    if psys is None or not len(psys.particles):
        empty = np.zeros((0, 3), np.float32)
        return empty, empty, np.zeros(0, np.float32), empty
    n = len(psys.particles)
    loc = np.empty(n * 3, np.float32)
    vel = np.empty(n * 3, np.float32)
    size = np.empty(n, np.float32)
    alive = np.empty(n, np.int32)
    birth = np.empty(n, np.float32)
    psys.particles.foreach_get("birth_time", birth)
    psys.particles.foreach_get("location", loc)
    psys.particles.foreach_get("velocity", vel)
    psys.particles.foreach_get("size", size)
    psys.particles.foreach_get("alive_state", alive)
    alive_value = bpy.types.Particle.bl_rna.properties['alive_state'].enum_items['ALIVE'].value
    keep = alive == alive_value
    loc, vel = loc.reshape(-1, 3)[keep], vel.reshape(-1, 3)[keep]
    scene = depsgraph.scene
    frame = scene.frame_current + scene.frame_subframe
    seconds = np.clip(frame - birth[keep], 0.0, p.trail_length) / scene_fps(scene)
    tails = (loc - vel * seconds[:, None]).astype(np.float32)
    return loc, vel, size[keep], tails


# Point attributes a Points source reads, in the order (and bit) the solver expects them.
POINT_VALUES = ("density", "temperature", "fuel", "pressure", "color")
POINT_MODES = {'PARTICLES', 'POINTS'}


def _point_attribute(attributes, name, n):
    """A point attribute as numbers (n, or n x 3 for vectors and colors), or None when missing.
    Integers and booleans count as numbers too."""
    a = attributes.get(name)
    if a is None or a.domain != 'POINT' or n == 0:
        return None
    kind = a.data_type
    if kind == 'FLOAT':
        arr = np.empty(n, np.float32)
        a.data.foreach_get("value", arr)
    elif kind in {'INT', 'INT8'}:
        arr = np.empty(n, np.int32)
        a.data.foreach_get("value", arr)
    elif kind == 'BOOLEAN':
        arr = np.empty(n, bool)
        a.data.foreach_get("value", arr)
    elif kind == 'FLOAT_VECTOR':
        arr = np.empty(n * 3, np.float32)
        a.data.foreach_get("vector", arr)
        arr = arr.reshape(-1, 3)
    elif kind in {'FLOAT_COLOR', 'BYTE_COLOR'}:
        arr = np.empty(n * 4, np.float32)
        a.data.foreach_get("color", arr)
        arr = arr.reshape(-1, 4)[:, :3]
    else:
        return None
    return arr.astype(np.float32)


def _evaluated_points(ob, depsgraph):
    """The points of the object's final geometry: its point cloud (Geometry Nodes points), or else
    its mesh's vertices. Returns (geometry set, data with .attributes, count); keep the geometry
    set alive while reading."""
    geo = ob.evaluated_get(depsgraph).evaluated_geometry()
    for data in (geo.pointcloud, geo.mesh):
        if data is not None:
            pos = data.attributes.get("position")
            n = len(pos.data) if pos is not None else 0
            if n:
                return geo, data, n
    return geo, None, 0


def point_info(ob, depsgraph):
    """For the panel: how many points, and which of the attributes Points reads they have."""
    geo, data, n = _evaluated_points(ob, depsgraph)
    if data is None:
        return 0, []
    found = []
    for name in ("radius", "velocity", "trail_start") + POINT_VALUES:
        a = data.attributes.get(name)
        if a is not None and a.domain == 'POINT':
            found.append(name)
    return n, found


def evaluate_points(ob, depsgraph):
    """Points source: positions, velocities (the "velocity" attribute, m/s), radii (the "radius"
    attribute, or Particle Size), trail starts (Trail Length frames back along the velocity), and
    the per-point values the points have attributes for."""
    p = ob.albos_pyro
    geo, data, n = _evaluated_points(ob, depsgraph)
    empty = np.zeros((0, 3), np.float32)
    if data is None:
        return empty, empty, np.zeros(0, np.float32), empty, {}
    attrs = data.attributes
    loc = _point_attribute(attrs, "position", n)
    vel = _point_attribute(attrs, "velocity", n)
    if vel is None or vel.ndim != 2:
        vel = np.zeros((n, 3), np.float32)
    radius = _point_attribute(attrs, "radius", n)
    # Into world space; radii grow with the object's (average) scale.
    m = np.array(ob.matrix_world, dtype=np.float32)
    loc = loc @ m[:3, :3].T + m[:3, 3]
    vel = vel @ m[:3, :3].T
    scale = abs(float(np.linalg.det(m[:3, :3]))) ** (1.0 / 3.0)
    size = (radius * scale if radius is not None and radius.ndim == 1
            else np.full(n, p.particle_size * scale, np.float32))
    values = {}
    for name in POINT_VALUES:
        arr = _point_attribute(attrs, name, n)
        if arr is not None and arr.ndim == (2 if name == "color" else 1):
            values[name] = arr
    # Trails: back along the velocity, or towards each point's own "trail_start" (where it was a
    # frame ago, which a Pyro Burst Source gives: its velocity is the push the smoke gets, which
    # can be much more than the points' real motion).
    start = _point_attribute(attrs, "trail_start", n)
    del geo
    if start is not None and start.ndim == 2:
        start = start @ m[:3, :3].T + m[:3, 3]
        tails = loc + (start - loc) * p.trail_length
    else:
        tails = loc - vel * (p.trail_length / scene_fps(depsgraph.scene))

    def f32(a):
        return np.ascontiguousarray(a, dtype=np.float32)
    return f32(loc), f32(vel), f32(size), f32(tails), values


def object_bytes(p, co, vel, tris, particles):
    """One object for the solver. p: the object's albos_pyro settings (or a Settings reader)."""
    role = ROLE[p.type]
    mode = ({'VOLUME': 0.0, 'SURFACE': 1.0, 'PARTICLES': 2.0, 'POINTS': 2.0}[p.emit_from]
            if p.type == 'SOURCE' else 0.0)
    points = p.type == 'SOURCE' and p.emit_from == 'POINTS'
    inherit = p.inherit_velocity if p.type == 'SOURCE' else p.velocity_scale
    sv = tuple(p.set_velocity)
    settings = [p.density, p.temperature, inherit, p.fuel if p.type == 'SOURCE' else 0.0, mode, p.thickness, float(p.invert),
                sv[0], sv[1], sv[2], p.pressure,
                1.0 if points else p.particle_size,  # Points send their radii as they are.
                float(p.use_set_velocity),
                float(p.subframes if p.type == 'SOURCE' and p.emit_from not in POINT_MODES else 0)]
    use_color = p.type == 'SOURCE' and p.use_color
    col = tuple(p.color) if use_color else (0.0, 0.0, 0.0)
    ploc, pvel, psize, ptail, values = particles
    # Per-point values: which ones follow, as a bit mask (in POINT_VALUES order).
    sent = [k for k in POINT_VALUES if k in values]
    mask = sum(1 << POINT_VALUES.index(k) for k in sent)
    settings += [float(use_color), col[0], col[1], col[2], float(mask), 0.0]
    parts = [b"ASM5", struct.pack("<4i", role, len(co), len(tris) // 3, len(psize)),
             struct.pack("<20f", *settings)]
    arrays = [(co, np.float32), (vel, np.float32), (tris, np.int32),
              (ploc, np.float32), (pvel, np.float32), (psize, np.float32), (ptail, np.float32)]
    arrays += [(values[k], np.float32) for k in sent]
    for arr, dt in arrays:
        parts.append(np.ascontiguousarray(arr, dtype=dt).tobytes())
    return b"".join(parts)


def replace_with_retry(src, dst):
    """os.replace, retried briefly: antivirus scanners can hold a new file for a moment."""
    for attempt in range(50):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


class Session:
    """One running solver process for one solver object."""

    def __init__(self, ob, scene, output_dir, compress, first, last, preview=False):
        self.ob_name = ob.name
        self.scene = scene
        self.output = output_dir
        self.first, self.last = first, last
        self.work = work_dir(ob)
        self.input_dir = os.path.join(self.work, "input")
        self.progress = os.path.join(self.work, "progress.txt")
        self.log = os.path.join(self.work, "solver_log.txt")
        self.velocity_scale = scene_fps(scene) / max(1e-6, ob.albos_pyro.solver.time_scale)
        self.previous = {}
        self.exported = first - 1
        self.done = first - 1
        self.state = "starting"
        self.message = ""
        self.error = None
        self.hash = settings_hash(ob, scene)
        # Static scenes send frames ahead (see is_static); `payload` is what the last frame sent.
        self.static = is_static(scene, ob)
        self.payload = None
        self.sent = {}
        # Static scenes with keyframed Pyro settings: the curves, evaluated per frame sent.
        self.geometry = []
        self.curves = {o.name: pyro_curves(o) for o in [ob] + emitters(scene)}
        self.animated = any(self.curves.values())
        self.used = used_fields(ob, scene)

        shutil.rmtree(self.input_dir, ignore_errors=True)
        os.makedirs(self.input_dir, exist_ok=True)
        if os.path.exists(self.progress):
            os.remove(self.progress)
        s = ob.albos_pyro.solver
        job = os.path.join(self.work, "job.txt")
        lines = [f"cache={output_dir}", f"input={self.input_dir}", f"progress={self.progress}",
                 f"frame_start={first}", f"frame_end={last}", f"dx={_f(s.division_size)}",
                 f"fps={_f(scene_fps(scene))}", "mode=reflectionsingle", "half=1", f"compress={int(compress)}",
                 f"out.density={int(s.out_density)}", f"out.temperature={int(s.out_temperature)}",
                 # Replay is a preview: velocity (for motion blur) is left out, as it is most of
                 # the file size, unless Pyro particles need it.
                 f"out.velocity={int(s.out_velocity and (not preview or advected(scene)))}",
                 # Untrimmed: velocity in the clear air too, for Pyro particles.
                 f"out.velocity.full={int(not s.trim_velocity)}", "src.velocity.blend=pull", "src.pressure.blend=replace",
                 f"out.flame={int(s.out_flame)}", f"out.fuel={int(s.out_fuel)}", f"device={device_id(s)}",
                 f"out.color={int(s.out_color)}", f"out.scatter={int(s.out_scatter)}",
                 f"field.density={int(self.used['density'])}", f"field.temperature={int(self.used['temperature'])}",
                 f"field.color={int(self.used['color'])}",
                 # A source holds density, temperature and fuel at its own value, instead of piling up.
                 "src.density.blend=max", "src.temperature.blend=max", "src.fuel.blend=max"]
        lines += setting_lines(ob, scene)
        with open(job, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

        exe = solver_exe()
        if not os.path.exists(exe):
            raise RuntimeError(f"Solver not found: {exe}")
        env = solver_env()
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        self.log_file = open(self.log, "w", encoding="utf-8")
        self.process = subprocess.Popen([exe, f"job={job}"], env=env, stdout=self.log_file,
                                        stderr=subprocess.STDOUT, creationflags=flags)

    def object(self):
        return bpy.data.objects.get(self.ob_name)

    def seed(self, depsgraph):
        """Positions at the frame before the first, so the first frame gets correct velocities."""
        for e in emitters(self.scene):
            if e.albos_pyro.type == 'SOURCE' and e.albos_pyro.emit_from in POINT_MODES:
                continue
            self.previous[e.name] = evaluate_mesh(e, depsgraph)[0]

    def export_frame(self, frame, depsgraph):
        ob = self.object()
        self.sent = {}
        self.geometry = []
        for i, e in enumerate(emitters(self.scene)):
            p = e.albos_pyro
            empty = np.zeros((0, 3), np.float32)
            if p.type == 'SOURCE' and p.emit_from in POINT_MODES:
                if p.emit_from == 'PARTICLES':
                    particles = evaluate_particles(e, depsgraph) + ({},)
                else:
                    particles = evaluate_points(e, depsgraph)
                co, vel, tris = empty, empty, np.zeros(0, np.int32)
            else:
                co, tris = evaluate_mesh(e, depsgraph)
                prev = self.previous.get(e.name)
                vel = (co - prev) * self.velocity_scale if prev is not None and prev.shape == co.shape else np.zeros_like(co)
                self.previous[e.name] = co
                self.sent[e.name] = co
                particles = (empty, empty, np.zeros(0, np.float32), empty, {})
            self.geometry.append((e.name, co, vel, tris, particles))
        # Moving scenes are exported with the timeline at `frame`, so the current values are right.
        # Static ones may not be: their keyframed settings are evaluated at `frame`.
        self.payload = self._build(frame if self.static and self.animated else None)
        self._send(frame)

    def _build(self, frame):
        """Object files and settings: current values (frame None), or keyframed values at frame."""
        ob = self.object()
        blobs = []
        for name, co, vel, tris, particles in self.geometry:
            e = bpy.data.objects.get(name)
            if e is None:
                continue
            p = Settings(e.albos_pyro, "", self.curves.get(name), frame)
            blobs.append(object_bytes(p, co, vel, tris, particles))
        settings = ["set " + l for l in setting_lines(ob, self.scene, frame, self.curves.get(self.ob_name))] if ob else []
        return blobs, settings

    def export_copy(self, frame):
        """Static scenes: sends the last frame's objects again for `frame`, with keyframed Pyro
        settings evaluated at that frame."""
        if self.animated:
            self.payload = self._build(frame)
        self._send(frame)

    def matches_scene(self, depsgraph):
        """Static scenes: True when the scene still gives what was sent (nothing moved after all)."""
        if self.payload is None:
            return True
        # Settings are checked by the fingerprint (settings_hash); here only the geometry.
        current = emitters(self.scene)
        if sorted(e.name for e in current) != sorted(self.sent):
            return False
        for e in current:
            co = evaluate_mesh(e, depsgraph)[0]
            if not np.array_equal(co, self.sent[e.name]):
                return False
        return True

    def _send(self, frame):
        blobs, settings = self.payload
        files = []
        for i, blob in enumerate(blobs):
            path = os.path.join(self.input_dir, f"f{frame:04d}_{i:03d}.obj.bin")
            with open(path, "wb") as fh:
                fh.write(blob)
            files.append(path)
        lines = files + settings
        manifest = os.path.join(self.input_dir, f"frame_{frame:04d}.txt")
        with open(manifest + ".tmp", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        replace_with_retry(manifest + ".tmp", manifest)
        self.exported = frame

    def poll(self):
        """Reads the solver's progress. Returns False once the process has ended."""
        try:
            with open(self.progress, encoding="utf-8") as fh:
                info = dict(line.strip().split("=", 1) for line in fh if "=" in line)
            self.state = info.get("state", self.state)
            self.message = info.get("message", "")
            frame = int(info.get("frame", self.done))
            if frame > self.done and os.path.exists(frame_path(self.output, frame)):
                self.done = frame
        except (OSError, ValueError):
            pass
        code = self.process.poll()
        if code is None:
            return True
        if code != 0 and self.state != "cancelled" and self.error is None:
            if self.state == "blocked":
                self.error = BLOCKED_HELP.format(self.output)
            elif self.state in {"locked", "memory"}:
                # The Albos build's engine copied into another Blender, or the simulation outgrew
                # the graphics card: the engine's message says what to do.
                self.error = self.message
            else:
                self.error = (self.message or f"Solver stopped (code {code})") + f". Log: {self.log}"
        return False

    def wait_for(self, frame, timeout=120.0):
        """Blocks until the solver has written frame (Replay)."""
        t0 = time.time()
        while self.done < frame:
            if not self.poll():
                self.poll()
                return self.done >= frame
            if time.time() - t0 > timeout:
                self.error = "The solver took too long"
                return False
            time.sleep(0.001)
        return True

    def stop(self):
        if self.process.poll() is None:
            try:
                open(os.path.join(self.input_dir, "cancel"), "w").close()
                self.process.wait(timeout=2)
            except Exception:
                self.process.kill()
        try:
            self.log_file.close()
        except Exception:
            pass
        shutil.rmtree(self.input_dir, ignore_errors=True)
