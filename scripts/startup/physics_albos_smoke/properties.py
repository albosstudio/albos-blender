# SPDX-License-Identifier: GPL-2.0-or-later
# Albos Pyro: settings stored on objects (Physics tab > Pyro).
#
# The Pyro object is a Volume object (Add > Volume > Pyro): it holds the solver settings and
# plays back the simulated smoke. Meshes with Pyro physics are its sources, colliders and sinks.

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

CONTROL_FIELDS = (
    ('NONE', "None", "Same strength everywhere"),
    ('DENSITY', "Density", "Stronger where the smoke is denser"),
    ('TEMPERATURE', "Temperature", "Stronger where the smoke is hotter"),
    ('FLAME', "Flame", "Stronger where there are flames"),
    ('FUEL', "Fuel", "Stronger where there is unburned fuel"),
    ('SPEED', "Speed", "Stronger where the smoke moves faster"),
)


class PyroBuoyancy(PropertyGroup):
    enable: BoolProperty(name="Buoyancy", default=True)
    direction: FloatVectorProperty(
        name="Direction", description="Direction hot smoke rises in", size=3, default=(0.0, 0.0, 1.0),
        subtype='XYZ')
    temperature: FloatProperty(
        name="Temperature Buoyancy", description="Upward acceleration per unit of temperature, in m/s²",
        default=1.0, soft_min=0.0, soft_max=10.0)
    density: FloatProperty(
        name="Density Buoyancy",
        description="Acceleration along Direction per unit of density, in m/s². Negative makes thick smoke "
        "sink",
        default=0.0, soft_min=-10.0, soft_max=10.0)
    # 1: Density Buoyancy has its current sign (positive rises). Files from before had it the other
    # way round and are converted when they load (ops.flip_density_buoyancy).
    version: IntProperty(options={'HIDDEN'}, default=0)


class PyroWind(PropertyGroup):
    enable: BoolProperty(name="Wind", default=False)
    model: EnumProperty(
        name="Wind Model",
        items=(
            ('INITIALIZE', "Initialize", "The whole atmosphere moves with the wind: new parts of the simulation "
             "start at the wind velocity and the surrounding air moves at it. Smoke is carried and sheared by "
             "the moving air, and wakes form behind colliders (like Houdini)"),
            ('ACCELERATION', "Acceleration", "Pulls the smoke's velocity towards the wind velocity at the "
             "Acceleration rate (like Axiom)"),
        ),
        default='INITIALIZE')
    direction: FloatVectorProperty(name="Direction", size=3, default=(1.0, 0.0, 0.0), subtype='XYZ')
    strength: FloatProperty(name="Strength", description="Wind speed, in m/s", default=1.0, soft_min=0.0, soft_max=20.0)
    acceleration: FloatProperty(
        name="Acceleration", description="How quickly the smoke picks up the wind speed (per second)",
        default=0.5, min=0.0, soft_max=10.0)


class PyroTurbulence(PropertyGroup):
    """Houdini-style turbulence: swirling (divergence-free) noise."""
    enable: BoolProperty(name="Turbulence", default=False)
    strength: FloatProperty(name="Strength", description="Acceleration of the swirls, in m/s²", default=1.0,
                            soft_min=0.0, soft_max=20.0)
    swirl_size: FloatProperty(
        name="Swirl Size", description="Size of the largest swirls", default=0.5, min=0.0001, soft_max=5.0,
        subtype='DISTANCE', unit='LENGTH')
    speed: FloatProperty(
        name="Speed", description="How fast the swirls change over time", default=2.0, min=0.0, soft_max=20.0)
    threshold: FloatProperty(
        name="Influence Threshold", description="Only where the density is above this", default=0.01,
        min=0.0, soft_max=1.0, precision=3)
    control_field: EnumProperty(name="Control Field", items=CONTROL_FIELDS, default='NONE',
                                description="Field that scales the strength")
    control_min: FloatProperty(name="Control Range", description="Control field value that gives no effect",
                               default=0.0, soft_min=0.0, soft_max=1.0)
    control_max: FloatProperty(name="Max", description="Control field value (and above) that gives the full "
                               "strength", default=1.0, soft_min=0.0, soft_max=1.0)


def _numbered(items, start=0):
    """Enum items with fixed numbers (their position in `items`, from `start`), so files saved
    with an older list of the same order keep their choice."""
    return [(k, n, d, i + start - (1 if start else 0)) for i, (k, n, d) in enumerate(items)]


class PyroDisturbance(PropertyGroup):
    """Disturbance: random pushes over blocks of voxels that add detail without changing the overall
    motion (block-based, after Houdini's Gas Disturb)."""
    enable: BoolProperty(name="Disturbance", default=False)
    strength: FloatProperty(
        name="Strength", description="Acceleration of the random pushes, in m/s² (the same units as "
        "Turbulence)", default=1.0, soft_min=0.0, soft_max=20.0)
    operation: EnumProperty(
        name="Operation",
        items=(
            ('ADD', "Add", "Add the random forces to the velocity"),
            ('ROTATE', "Rotate", "Turn the velocity towards the random directions without changing its speed. "
             "Strength is how fast, per second"),
        ),
        default='ADD')
    block_scale: FloatProperty(
        name="Block Size", description="Size of the blocks, in voxels (2: twice the voxel size)",
        default=2.0, min=1.0, soft_max=20.0)
    speed: FloatProperty(
        name="Speed", description="How fast the block pattern changes over time", default=5.0, min=0.01,
        soft_max=20.0)
    threshold_field: EnumProperty(
        name="Threshold Field", items=_numbered([i for i in CONTROL_FIELDS if i[0] != 'NONE'] + [('NONE', "None", "Disturb everywhere")]),
        default='DENSITY', description="Field that limits where the disturbance acts. With density (the default), "
        "it acts in the air around the smoke: the smoke moves into disturbed air, which breaks up its edges "
        "without stirring its core")
    threshold: FloatProperty(
        name="Threshold", description="Full disturbance where the threshold field is 0, fading out to none at "
        "this value (and above)", default=0.05, min=0.0, soft_max=1.0, precision=3)
    use_control: BoolProperty(name="Use Control Field", default=False,
                              description="Scale the strength by a field")
    control_field: EnumProperty(name="Control Field", items=_numbered(CONTROL_FIELDS, 1)[1:],
                                default='DENSITY', description="Field that scales the strength")
    control_min: FloatProperty(name="Control Range", description="Control field value that gives no effect",
                               default=0.0, soft_min=0.0, soft_max=1.0)
    control_max: FloatProperty(name="Max", description="Control field value (and above) that gives the full "
                               "strength", default=1.0, soft_min=0.0, soft_max=1.0)


class PyroConfinement(PropertyGroup):
    enable: BoolProperty(name="Confinement", default=False)
    strength: FloatProperty(name="Strength", description="Strengthens the small swirls", default=1.0,
                            soft_min=0.0, soft_max=10.0)


class PyroDrag(PropertyGroup):
    enable: BoolProperty(name="Drag", default=False)
    coefficient: FloatProperty(name="Coefficient", description="How quickly the smoke slows down (per second)",
                               default=0.5, min=0.0, soft_max=10.0)


class PyroViscosity(PropertyGroup):
    enable: BoolProperty(name="Viscosity", default=False)
    strength: FloatProperty(
        name="Strength", description="How thick the gas is: 0 is none, 1 flows like honey (in a scene about "
        "1 m across). Higher smooths out swirls. Looks the same at any voxel size",
        default=0.25, min=0.0, soft_max=1.0, precision=3)


class PyroCombustion(PropertyGroup):
    enable: BoolProperty(
        name="Combustion", default=False,
        description="Burn the fuel from sources: it turns into heat, flames, smoke and expanding gas")
    ignition: FloatProperty(
        name="Ignition Temperature", description="Fuel burns where the temperature is above this. Negative "
        "burns all fuel at once", default=0.5, soft_min=-1.0, soft_max=5.0)
    burn_rate: FloatProperty(
        name="Burn Rate", description="Share of the fuel burned per second (0.9: 90% after one second)",
        default=0.9, min=0.0, max=1.0)
    inefficiency: FloatProperty(
        name="Fuel Inefficiency", description="Share of the burned fuel that is kept. 1 never uses the fuel up",
        default=0.0, min=0.0, max=1.0)
    heat: FloatProperty(
        name="Heat", description="Temperature added per unit of fuel burned", default=2.0, soft_min=0.0,
        soft_max=10.0)
    expansion: FloatProperty(
        name="Expansion", description="Gas released per unit of fuel burned: the fire pushes outward",
        default=1.0, soft_min=0.0, soft_max=10.0)
    smoke: FloatProperty(
        name="Smoke", description="Density added per unit of fuel burned (soot)", default=0.5, soft_min=0.0,
        soft_max=5.0)
    flame_lifespan: FloatProperty(
        name="Flame Lifespan", description="Seconds for a flame to burn out. Longer gives taller flames",
        default=0.5, min=0.001, soft_max=5.0, unit='TIME_ABSOLUTE')


class PyroBoundary(PropertyGroup):
    mode: EnumProperty(
        name="Mode",
        items=(
            ('OPEN', "Open", "The smoke can go anywhere along this axis"),
            ('CLOSED', "Closed", "A wall along this axis that the smoke can't pass"),
        ),
        default='OPEN')
    side: EnumProperty(
        name="Side",
        items=(
            ('BELOW', "Closed Below", "Solid below the value, like a floor"),
            ('ABOVE', "Closed Above", "Solid above the value, like a ceiling"),
        ),
        default='BELOW')
    value: FloatProperty(name="Value", description="Position of the wall along this axis", default=0.0,
                         subtype='DISTANCE', unit='LENGTH')


class PyroRate(PropertyGroup):
    enable: BoolProperty(default=False)
    value: FloatProperty(default=0.1, min=0.0, soft_max=1.0, precision=3, step=1)


_device_items = []


def _devices(self, context):
    """GPUs reported by the solver, then the CPU."""
    from . import engine
    global _device_items
    items = []
    for i, (ident, name) in enumerate(engine.devices()):
        # NVIDIA cards are gpu:N, AMD cards amd:N (numbered from 50 in the menu).
        if ident.startswith(("gpu:", "amd:")):
            items.append((ident, name, "Run the simulation on this graphics card. If the smoke outgrows it, "
                          "the simulation carries on with the processor and the computer's RAM (much slower)",
                          'DESKTOP', int(ident[4:]) + (50 if ident.startswith("amd:") else 0)))
    items.append(('cpu', "CPU", "Run the simulation on the processor (much slower)", 'MEMORY', 100))
    _device_items = items
    return _device_items


class PyroSolver(PropertyGroup):
    # Settings.
    division_size: FloatProperty(
        name="Voxel Size", description="Size of one voxel. Smaller is more detailed and slower", default=0.05,
        min=0.0005, soft_max=0.5, subtype='DISTANCE', unit='LENGTH', precision=4)
    time_scale: FloatProperty(name="Time Scale", description="Speed of the simulation (below 1 is slow motion)",
                              default=1.0, min=0.001, soft_max=4.0)
    substeps: IntProperty(
        name="Substeps", description="Most solver steps per frame. With Adaptive on (Advanced > Substeps), fast "
        "smoke such as explosions automatically gets more steps, up to this many. With Adaptive off, every frame "
        "takes exactly this many", default=1, min=1, soft_max=16)
    use_adaptive_substeps: BoolProperty(
        name="Adaptive", default=True, description="Take more steps per frame only when the smoke moves fast, "
        "up to Substeps")
    min_substeps: IntProperty(name="Min Substeps", description="Fewest solver steps per frame",
                              default=1, min=1, soft_max=16)
    cfl_condition: FloatProperty(
        name="CFL Condition", description="How many voxels the fastest smoke may move in one step before the "
        "frame is split into more steps. Lower is more accurate and slower", default=4.0, min=0.1, soft_max=10.0)
    boundary_x: PointerProperty(type=PyroBoundary)
    boundary_y: PointerProperty(type=PyroBoundary)
    boundary_z: PointerProperty(type=PyroBoundary)

    # Sourcing.
    density_scale: FloatProperty(name="Density", default=1.0, soft_min=0.0, soft_max=10.0)
    temperature_scale: FloatProperty(name="Temperature", default=1.0, soft_min=0.0, soft_max=10.0)
    fuel_scale: FloatProperty(name="Fuel", default=1.0, soft_min=0.0, soft_max=10.0)
    velocity_scale: FloatProperty(name="Velocity", default=1.0, soft_min=0.0, soft_max=10.0)
    pressure_scale: FloatProperty(name="Pressure", default=1.0, soft_min=0.0, soft_max=10.0,
                                  description="Scales the expansion of sources with Pressure (explosions)")

    # Attributes.
    dissipation: PointerProperty(type=PyroRate)
    density_diffusion: PointerProperty(type=PyroRate)
    cooling: PointerProperty(type=PyroRate)
    temperature_diffusion: PointerProperty(type=PyroRate)

    # Forces.
    buoyancy: PointerProperty(type=PyroBuoyancy)
    wind: PointerProperty(type=PyroWind)
    turbulence: PointerProperty(type=PyroTurbulence)
    disturbance: PointerProperty(type=PyroDisturbance)
    confinement: PointerProperty(type=PyroConfinement)
    drag: PointerProperty(type=PyroDrag)
    viscosity: PointerProperty(type=PyroViscosity)

    combustion: PointerProperty(type=PyroCombustion)

    # Cache.
    cache_directory: StringProperty(name="Directory", subtype='DIR_PATH', default="//pyro_cache/")
    cache_type: EnumProperty(
        name="Type",
        items=(
            ('REPLAY', "Replay", "Simulate as the timeline plays"),
            ('BAKE', "Bake", "Simulate the whole frame range to the cache folder"),
        ),
        default='REPLAY',
        update=lambda self, context: _cache_type_update(self, context))
    out_density: BoolProperty(name="Density", default=True)
    out_temperature: BoolProperty(name="Temperature", default=True)
    out_flame: BoolProperty(name="Flame", default=True, description="Written when Combustion is on")
    out_fuel: BoolProperty(name="Fuel", default=False, description="Written when Combustion is on")
    out_color: BoolProperty(name="Color", default=False,
                            description="Smoke color from sources with Color on. Off, color isn't simulated at all")
    out_scatter: BoolProperty(
        name="Scatter", default=False,
        description="Temperature blurred out (15 passes of a radius-2 mean filter), for shading explosions")
    out_velocity: BoolProperty(name="Velocity", default=True, description="Needed for motion blur and for Pyro particles")
    # Kept as trim_velocity so files that already set it keep their choice.
    trim_velocity: BoolProperty(
        name="Mask by Density", default=True,
        description="Save the velocity only where there's smoke or flame: enough for motion blur, with much "
                    "smaller files. Turn off for points carried by the smoke (Pyro Advect Points), which would "
                    "otherwise stop dead where the smoke thins out")

    # Advanced.
    advect_mode: EnumProperty(
        name="Advection Model",
        description="How the smoke is carried along by its velocity",
        items=(
            ('SINGLE', "Single Stage", "Semi-Lagrangian. Fast and stable, but blurs fine detail"),
            ('MACCORMACK', "MacCormack", "Corrects most of the blurring. Best balance of detail and speed"),
            ('BFECC', "BFECC", "Corrects the blurring a little more than MacCormack, at a small extra cost"),
        ),
        default='MACCORMACK')
    trace_mode: EnumProperty(
        name="Trace Mode",
        description="How points are traced back through the velocity field",
        items=(
            ('SINGLE', "Single Step", "One straight step. Fastest, but cuts corners in curving flow"),
            ('TRACE', "Trace", "Straight steps no longer than the CFL distance"),
            ('MIDPOINT', "Midpoint", "Second-order steps: follows curving flow more closely"),
            ('RK3', "RK3", "Third-order Runge-Kutta steps"),
            ('RK4', "RK4", "Fourth-order Runge-Kutta steps. Most accurate and slowest"),
        ),
        default='TRACE')
    limiter: EnumProperty(
        name="Limiter",
        description="What MacCormack and BFECC do where their correction overshoots the values it came from "
        "(which shows as ringing)",
        items=(
            ('REVERT', "Revert", "Fall back to the plain Single Stage result there. Smoothest"),
            ('CLAMP', "Clamp", "Cut the result to the range of the values it came from. Keeps a little more detail"),
        ),
        default='REVERT')
    hourglass: FloatProperty(
        name="Hourglass Filtering", description="Removes voxel-sized noise from the velocity before each pressure "
        "solve, which shows as grid patterns in slow, thin smoke. 1 removes it fully; larger swirls are barely "
        "touched", default=0.5, min=0.0, max=1.0)
    cfl: FloatProperty(
        name="Trace CFL", description="Longest trace step, in voxels. Lower is more accurate and slower "
        "(not used by Single Step)", default=1.5, min=0.1, soft_max=10.0)
    levels: IntProperty(
        name="Levels", default=6, min=1, max=10,
        description="Coarser grids the pressure solver uses to spread corrections quickly. More levels help "
                    "large sims converge in fewer iterations")
    smooth_steps: IntProperty(
        name="Smoothing Steps", default=2, min=1, max=8,
        description="Relaxation passes on each level of the pressure solve. More is slower per iteration but "
                    "can need fewer iterations")
    tolerance: FloatProperty(
        name="Tolerance", default=0.0001, min=1e-7, max=0.1, precision=6,
        description="How exactly the smoke is kept from compressing. Lower keeps more swirl, higher is faster")
    max_iterations: IntProperty(
        name="Max Iterations", default=200, min=1, max=2000,
        description="Upper limit on pressure iterations per step, in case the tolerance isn't reached")
    activation_threshold: FloatProperty(
        name="Value Threshold", default=0.01, min=0.0, soft_max=0.1, precision=3,
        description="Voxels with less density (or fuel and flame) than this are switched off, saving memory "
                    "and time. Lower keeps faint wisps longer")
    margin: IntProperty(
        name="Margin", default=1, min=1, max=4,
        description="Blocks of empty voxels kept around the smoke (16 voxels each), so the air around it can move "
                    "and fast smoke never reaches the edge. Each extra block costs a lot of graphics memory "
                    "(2 needs about 40% more than 1)")
    device: EnumProperty(name="Device", items=_devices, default=0,
                         description="Graphics card or processor the simulation runs on")

    # Bake state (written by the bake, not saved as settings).
    baked_frame: IntProperty(options={'HIDDEN'}, default=-1)
    # Sub-folder of the cache folder holding the bake (add-on only, see engine.bake_dir).
    bake_folder: StringProperty(options={'HIDDEN'})
    status: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})


def _cache_type_update(self, context):
    """Show the baked frames in Bake mode, the replayed frames in Replay mode."""
    from . import engine, replay
    ob = self.id_data
    scene = context.scene
    if self.cache_type == 'BAKE':
        engine.show_frames(ob, engine.bake_dir(ob), scene.frame_start, self.baked_frame)
    else:
        s = replay._sessions.get(ob.albos_pyro.uid)
        engine.show_frames(ob, s.output if s else replay.replay_dir(ob), scene.frame_start,
                           s.done if s else scene.frame_start - 1)


# Fixed values, matching files saved before the Pyro object became a Volume (value 0 was a
# mesh acting as the solver).
_SOLVER_ITEMS = [('SOLVER', "Solver", "Holds the simulation and its settings", 0)]
_MESH_ITEMS = [
    ('SOURCE', "Source", "Emits density, temperature, fuel and velocity", 1),
    ('COLLIDER', "Collider", "Smoke flows around it", 2),
    ('SINK', "Sink", "Removes smoke", 3),
]


def _type_items(self, context):
    ob = self.id_data
    return _SOLVER_ITEMS if getattr(ob, "type", None) == 'VOLUME' else _MESH_ITEMS


class PyroObject(PropertyGroup):
    enabled: BoolProperty(options={'HIDDEN'})
    uid: StringProperty(options={'HIDDEN'})
    type: EnumProperty(name="Type", items=_type_items, default=1)
    solver: PointerProperty(type=PyroSolver)
    # Before the Pyro object became a Volume: the separate object showing the smoke.
    smoke_object: PointerProperty(type=bpy.types.Object, options={'HIDDEN'})

    # Source.
    density: FloatProperty(name="Density", default=1.0, min=0.0, soft_max=10.0)
    temperature: FloatProperty(name="Temperature", default=1.0, soft_min=0.0, soft_max=10.0)
    fuel: FloatProperty(name="Fuel", description="Fuel to burn (needs Combustion on the Pyro object)",
                        default=0.0, min=0.0, soft_max=10.0)
    use_color: BoolProperty(name="Color", default=False, description="Give the emitted smoke a color")
    color: FloatVectorProperty(name="Color", size=3, subtype='COLOR', default=(1.0, 1.0, 1.0), min=0.0,
                               soft_max=1.0)
    pressure: FloatProperty(
        name="Pressure", description="Makes the smoke expand outward from the source (explosions), per second",
        default=0.0, soft_min=-10.0, soft_max=10.0)
    inherit_velocity: FloatProperty(
        name="Inherit Velocity", description="How much of the object's motion passes to the smoke",
        default=1.0, soft_min=0.0, soft_max=2.0)
    use_set_velocity: BoolProperty(name="Set Velocity", default=False,
                                   description="Give the emitted smoke a velocity")
    set_velocity: FloatVectorProperty(name="Velocity", size=3, subtype='VELOCITY', unit='VELOCITY')
    emit_from: EnumProperty(
        name="Emit From",
        items=(
            ('VOLUME', "Volume", "Fill the inside of the mesh (needs a closed mesh)"),
            ('SURFACE', "Surface", "A shell around the surface"),
            ('PARTICLES', "Particles", "A soft ball at every particle"),
            ('POINTS', "Geometry Nodes", "A soft ball at every point this object's Geometry Nodes make (its "
             "point cloud, or else its mesh's vertices). Uses the point attributes radius, velocity, density, "
             "temperature, fuel, pressure and color when they exist, and trail_start (where the point was a "
             "frame ago) for its trail instead of the velocity"),
        ),
        default='VOLUME')
    thickness: FloatProperty(name="Thickness", description="Shell thickness", default=0.05, min=0.0001,
                             soft_max=0.5, subtype='DISTANCE', unit='LENGTH')
    particle_system: StringProperty(name="Particle System", description="Particle system to emit from")
    particle_size: FloatProperty(name="Particle Size", description="Radius of the ball around each particle "
                                 "(or point, when the points have no radius attribute)",
                                 default=0.05, min=0.0001, soft_max=1.0, subtype='DISTANCE', unit='LENGTH')
    trail_length: FloatProperty(
        name="Trail Length", description="Particles (and points with a velocity attribute) emit along the path "
        "they travelled over this many frames (streaks instead of spots). 0 emits only at the particle", default=1.0, min=0.0, soft_max=4.0)
    subframes: IntProperty(
        name="Sampling Substeps", description="Extra emissions at in-between positions along the source's motion "
        "over each frame, so fast sources and particles leave a continuous trail instead of separate puffs",
        default=0, min=0, max=64, soft_max=16)

    # Collider and sink.
    velocity_scale: FloatProperty(name="Velocity Scale", description="How strongly the collider's motion pushes "
                                  "the smoke", default=1.0, soft_min=0.0, soft_max=2.0)
    invert: BoolProperty(name="Invert Sign",
                         description="Act outside the mesh instead of inside (e.g. keep smoke inside a box)")


classes = (
    PyroBuoyancy,
    PyroWind,
    PyroTurbulence,
    PyroDisturbance,
    PyroConfinement,
    PyroDrag,
    PyroViscosity,
    PyroCombustion,
    PyroBoundary,
    PyroRate,
    PyroSolver,
    PyroObject,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.albos_pyro = PointerProperty(type=PyroObject)


def unregister():
    del bpy.types.Object.albos_pyro
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
