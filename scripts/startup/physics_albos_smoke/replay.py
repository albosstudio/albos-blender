# SPDX-License-Identifier: GPL-2.0-or-later
# Albos Pyro: Replay cache type. The smoke simulates as the timeline plays, one frame at a time,
# into a temporary folder. Frames already simulated play back instantly. Only playback (and
# renders) simulate: jumping or scrubbing the timeline just shows what's there. Going back to the
# start frame, or changing a setting, starts the simulation over.

import os
import shutil
import time

import bpy
from bpy.app.handlers import persistent

from . import engine

_sessions = {}  # Solver uid -> engine.Session
_suspended = 0
_busy = False
_run = 0


def suspend(on):
    """Bakes move the frame around; Replay stays out of the way meanwhile."""
    global _suspended
    _suspended += 1 if on else -1


def replay_dir(ob):
    return os.path.join(engine.work_dir(ob), "replay")


def stop(ob):
    s = _sessions.pop(ob.albos_pyro.uid, None)
    if s is not None:
        s.stop()


def stop_all():
    for s in list(_sessions.values()):
        s.stop()
    _sessions.clear()


def _start(ob, scene, depsgraph, allow_static=True):
    stop(ob)
    engine.ensure_uid(ob)
    # Every run gets its own folder. Blender keeps volume files it has read in memory by file
    # name, so reusing the names would show frames from the previous run.
    base = replay_dir(ob)
    shutil.rmtree(base, ignore_errors=True)
    global _run
    _run += 1
    directory = os.path.join(base, f"run_{os.getpid()}_{_run}")
    os.makedirs(directory, exist_ok=True)
    s = engine.Session(ob, scene, directory, False, scene.frame_start, scene.frame_end, preview=True)
    s.static = s.static and allow_static
    _sessions[ob.albos_pyro.uid] = s
    engine.show_frames(ob, directory, scene.frame_start, scene.frame_start - 1)
    return s


def _simulate_to(ob, scene, frame, depsgraph):
    """Simulates up to frame. Frames before the current one need the scene evaluated there."""
    global _busy
    s = _sessions.get(ob.albos_pyro.uid)
    if s is None or s.hash != engine.settings_hash(ob, scene) or s.error:
        s = _start(ob, scene, depsgraph)
    if frame <= s.done:
        return
    current = scene.frame_current
    _busy = True
    try:
        if s.static and not s.matches_scene(depsgraph):
            # Something does change over time after all: start over, frame by frame.
            s = _start(ob, scene, depsgraph, allow_static=False)
        if s.static:
            # Nothing changes over time: the same objects go out for every frame, without moving
            # the timeline. Two frames ahead, so the solver works while Blender draws.
            ahead = min(frame + 2, s.last)
            while s.exported < ahead:
                if s.payload is None:
                    s.export_frame(s.exported + 1, depsgraph)
                else:
                    s.export_copy(s.exported + 1)
            s.wait_for(frame)
        while s.done < frame:
            f = s.done + 1
            if f != current:
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
            else:
                dg = depsgraph
            if s.exported < f:
                s.export_frame(f, dg)
            if not s.wait_for(f):
                break
        if scene.frame_current != current:
            scene.frame_set(current)
    finally:
        _busy = False
    status = ob.albos_pyro.solver
    status.status = s.error or f"Replay: frame {s.done}"
    engine.show_frames(ob, s.output, s.first, s.done)


_rendering = False


def playing():
    """Simulate only while the timeline plays, during renders, or in background (command line)
    runs. Jumping around the timeline doesn't simulate."""
    if _rendering or bpy.app.background:
        return True
    screen = bpy.context.screen or next(iter(bpy.data.screens), None)
    return bool(screen and screen.is_animation_playing)


def hidden(ob):
    """Disabled in viewports (or hidden): Replay pauses, unless a render needs the frames."""
    if _rendering:
        return False
    try:
        return ob.hide_viewport or ob.hide_get()
    except RuntimeError:
        return ob.hide_viewport


@persistent
def on_frame_change(scene, depsgraph):
    if _busy or _suspended:
        return
    for ob in engine.solvers(scene):
        if ob.albos_pyro.solver.cache_type != 'REPLAY' or hidden(ob):
            continue
        f = scene.frame_current
        if f < scene.frame_start or f > scene.frame_end:
            continue
        if f == scene.frame_start:
            # Back at the start: always begin a fresh simulation.
            _start(ob, scene, depsgraph)
        if not playing():
            s = _sessions.get(ob.albos_pyro.uid)
            done = s.done if s is not None and not s.error else scene.frame_start - 1
            if f > done:
                ob.albos_pyro.solver.status = (f"Replay: simulated to frame {done}, press Play to continue"
                                               if done >= scene.frame_start else "Replay: press Play to simulate")
            elif s is not None:
                ob.albos_pyro.solver.status = f"Replay: frame {done}"
            continue
        try:
            _simulate_to(ob, scene, f, depsgraph)
        except Exception as e:
            ob.albos_pyro.solver.status = f"Replay error: {e}"


@persistent
def on_depsgraph_update(scene, depsgraph):
    """A setting changed: the replayed frames are out of date, so drop them."""
    if _busy or _suspended:
        return
    for ob in engine.solvers(scene):
        s = _sessions.get(ob.albos_pyro.uid)
        if s is None or ob.albos_pyro.solver.cache_type != 'REPLAY':
            continue
        if hidden(ob):
            # Frees the GPU; the simulation starts over when the object is shown again.
            stop(ob)
            engine.show_frames(ob, s.output, 1, 0)
            ob.albos_pyro.solver.status = "Replay: paused while disabled in the viewport"
            continue
        if s.hash != engine.settings_hash(ob, scene):
            stop(ob)
            engine.show_frames(ob, s.output, 1, 0)
            ob.albos_pyro.solver.status = "Replay: settings changed, play from the start"


@persistent
def on_load_pre(*_args):
    stop_all()


@persistent
def on_render_start(*_args):
    global _rendering
    _rendering = True


@persistent
def on_render_end(*_args):
    global _rendering
    _rendering = False


_HANDLERS = (
    ("frame_change_post", on_frame_change),
    ("depsgraph_update_post", on_depsgraph_update),
    ("load_pre", on_load_pre),
    ("render_init", on_render_start),
    ("render_complete", on_render_end),
    ("render_cancel", on_render_end),
)


def register():
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)


def unregister():
    stop_all()
    for name, fn in _HANDLERS:
        lst = getattr(bpy.app.handlers, name)
        if fn in lst:
            lst.remove(fn)
