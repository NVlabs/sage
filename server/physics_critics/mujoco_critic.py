# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo critic with convex-decomposition collision. Spec: ``mujoco:<preset or json>``.

The ``simnetpp`` preset follows the stability test described in SimNet++
(arXiv 2612.13621): MuJoCo defaults (2 ms Euler, default friction), CoACD
convex decomposition, 10 s under gravity, unstable if the object moved
>= 5 mm or rotated > 0.01 rad. It runs on the CPU, needs ``pip install mujoco coacd``,
and does not need Isaac Sim.

Use it next to the Isaac critic (``isaac:realistic,mujoco:simnetpp``) to make
sure scenes do not only pass under exact (SDF) collision geometry. Convex
pieces fill shelf compartments and cabinet interiors, so objects inside them
need some clearance.
"""
import json
import os
import time
from dataclasses import asdict, dataclass, fields

import numpy as np

from .base import CriticReport, ObjectResult, PhysicsCritic


@dataclass
class MujocoSettings:
    duration: float = 10.0  # s
    timestep: float = 0.002  # s; falls back to 1 ms if the simulation diverges
    max_displacement: float = 0.005  # m, at the object's pose origin
    max_rotation_rad: float = 0.01
    friction: tuple = None  # None keeps MuJoCo's default (1, 0.005, 0.0001)
    coacd_threshold: float = 0.05  # lower = finer decomposition, slower
    collision: str = "coacd"  # "coacd" or "hull" (single convex hull per object)


PRESETS = {
    "simnetpp": MujocoSettings(),
}


def _load_settings(spec):
    if not spec or spec in PRESETS:
        return spec or "simnetpp", PRESETS.get(spec or "simnetpp")
    with open(spec) as f:
        data = json.load(f)
    base = PRESETS[data.pop("base", "simnetpp")]
    valid = {f.name for f in fields(MujocoSettings)}
    unknown = set(data) - valid
    if unknown:
        raise KeyError(f"Unknown MuJoCo critic settings {sorted(unknown)}; valid: {sorted(valid)}")
    merged = {**asdict(base), **data}
    return os.path.splitext(os.path.basename(spec))[0], MujocoSettings(**merged)


def _pose_matrix(obj):
    from scipy.spatial.transform import Rotation

    r = obj["rotation"]
    T = np.eye(4)
    # SAGE convention: world = T(position) . Rz . Ry . Rx . local
    T[:3, :3] = Rotation.from_euler("ZYX", [r["z"], r["y"], r["x"]], degrees=True).as_matrix()
    T[:3, 3] = [obj["position"]["x"], obj["position"]["y"], obj["position"]["z"]]
    return T


def _object_mesh_path(scene_dir, obj):
    for path in (os.path.join(scene_dir, obj["source"], f"{obj['source_id']}.ply"),
                 os.path.join(scene_dir, "objects", f"{obj['source_id']}.ply")):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"mesh for object {obj['id']} ({obj['source']}/{obj['source_id']}) not found in {scene_dir}")


def _convex_pieces(mesh_path, cache_dir, settings):
    """CoACD pieces of a mesh in its own (local) frame, cached on disk."""
    import trimesh

    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    if settings.collision == "hull":
        h = mesh.convex_hull
        return [(np.asarray(h.vertices, float), np.asarray(h.faces, np.int64))]
    key = os.path.splitext(os.path.basename(mesh_path))[0]
    cache = os.path.join(cache_dir, f"coacd_t{settings.coacd_threshold:g}", f"{key}.npz")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(mesh_path):
        z = np.load(cache, allow_pickle=True)
        return list(zip(z["verts"], z["faces"]))
    import coacd

    coacd.set_log_level("error")
    try:
        parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)),
                                threshold=settings.coacd_threshold, seed=0)
        parts = [(np.asarray(v, float), np.asarray(f, np.int64)) for v, f in parts]
    except Exception:
        h = mesh.convex_hull
        parts = [(np.asarray(h.vertices, float), np.asarray(h.faces, np.int64))]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    va, fa = np.empty(len(parts), object), np.empty(len(parts), object)
    for i, (v, f) in enumerate(parts):
        va[i], fa[i] = v, f
    np.savez(cache, verts=va, faces=fa)
    return parts


def _usable(parts):
    import trimesh

    good = []
    for v, f in parts:
        if len(v) < 4 or len(f) < 4 or (v.max(0) - v.min(0)).min() < 1e-5:
            continue
        try:
            if trimesh.Trimesh(v, f, process=False).convex_hull.volume > 1e-10:
                good.append((v, f))
        except Exception:
            pass
    if not good:  # flat or degenerate mesh: use a thin box around it
        allv = np.vstack([v for v, _ in parts])
        lo, hi = allv.min(0), allv.max(0)
        box = trimesh.creation.box(extents=np.maximum(hi - lo, 2e-3))
        box.apply_translation((lo + hi) / 2)
        good = [(np.asarray(box.vertices), np.asarray(box.faces))]
    return good


def build_model(room, scene_dir, settings, timestep):
    """MuJoCo model of one SAGE room. Returns (model, dynamic object ids)."""
    import mujoco
    import trimesh
    from scipy.spatial.transform import Rotation

    from tex_utils_local import create_floor_mesh, create_wall_mesh, dict_to_room

    spec = mujoco.MjSpec()
    spec.option.timestep = timestep
    spec.memory = 2 ** 30
    world = spec.worldbody
    cache_dir = os.path.join(scene_dir, ".physics_cache")

    def add_geoms(body, name, pieces, mass=None, T=None):
        vols = np.array([trimesh.Trimesh(v, f, process=False).convex_hull.volume for v, f in pieces])
        for i, (v, f) in enumerate(pieces):
            if T is not None:
                v = v @ T[:3, :3].T + T[:3, 3]
            spec.add_mesh(name=f"{name}__m{i}", uservert=np.asarray(v, float).ravel().tolist(),
                          userface=np.asarray(f, np.int32).ravel().tolist())
            g = body.add_geom(name=f"{name}__g{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}__m{i}")
            if mass is not None:
                g.mass = float(mass * vols[i] / vols.sum())
            if settings.friction is not None:
                g.friction = list(settings.friction)

    room_obj = dict_to_room(room)
    arch = [("floor", create_floor_mesh(room_obj))]
    arch += [(f"wall_{i}", create_wall_mesh(w, room_obj)) for i, w in enumerate(room_obj.walls)]
    for name, mesh in arch:
        add_geoms(world, name, [(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64))])

    dynamic = []
    for obj in room["objects"]:
        pieces = _usable(_convex_pieces(_object_mesh_path(scene_dir, obj), cache_dir, settings))
        T = _pose_matrix(obj)
        if obj.get("place_id") == "wall":  # wall-mounted objects are welded
            add_geoms(world, obj["id"], pieces, T=T)
            continue
        q = Rotation.from_matrix(T[:3, :3]).as_quat()  # xyzw
        body = world.add_body(name=obj["id"], pos=T[:3, 3].tolist(), quat=[q[3], q[0], q[1], q[2]])
        body.add_freejoint()
        add_geoms(body, obj["id"], pieces, mass=obj.get("mass") or 1.0)
        dynamic.append(obj["id"])
    return spec.compile(), dynamic


def simulate(model, dynamic, duration):
    """Return {id: (displacement m, rotation rad)} or None if the simulation diverged."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = {o: model.body(o).id for o in dynamic}
    p0 = {o: data.xpos[b].copy() for o, b in ids.items()}
    q0 = {o: data.xquat[b].copy() for o, b in ids.items()}
    for k in range(int(round(duration / model.opt.timestep))):
        mujoco.mj_step(model, data)
        if k % 250 == 0 and (not np.all(np.isfinite(data.qpos))
                             or data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0):
            return None
    out = {}
    for o, b in ids.items():
        qc, qr = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(qc, q0[o])
        mujoco.mju_mulQuat(qr, qc, data.xquat[b])
        angle = float(2 * np.arctan2(np.linalg.norm(qr[1:]), abs(qr[0])))
        out[o] = (float(np.linalg.norm(data.xpos[b] - p0[o])), angle, float(data.xpos[b][2] - p0[o][2]))
    return out


class MujocoCritic(PhysicsCritic):
    def __init__(self, spec: str = "simnetpp"):
        label, self.settings = _load_settings(spec)
        self.name = f"mujoco:{label}"

    def evaluate(self, room_json_path: str, scene_dir: str) -> CriticReport:
        s = self.settings
        with open(room_json_path) as f:
            room = json.load(f)
        t0 = time.time()
        try:
            result = None
            for dt in (s.timestep, 0.001):
                model, dynamic = build_model(room, scene_dir, s, dt)
                result = simulate(model, dynamic, s.duration)
                if result is not None or dt <= 0.001:
                    break
        except Exception as e:  # missing meshes, missing packages, ...
            return CriticReport(self.name, error=f"{type(e).__name__}: {e}")
        if result is None:
            return CriticReport(self.name, error="MuJoCo simulation diverged (even at 1 ms)")

        objects = {}
        for obj_id, (disp, rot, dz) in result.items():
            stable = disp < s.max_displacement and rot <= s.max_rotation_rad
            reason = ""
            if not stable:
                if dz < -0.05:
                    reason = f"fell {-dz * 100:.0f} cm"
                elif rot > np.radians(30):
                    reason = "tipped over"
                elif disp >= s.max_displacement:
                    reason = f"moved {disp * 100:.1f} cm (check it is not intersecting its support or neighbours)"
                else:
                    reason = f"rotated {np.degrees(rot):.1f} deg"
            objects[obj_id] = ObjectResult(stable=stable, displacement=disp,
                                           rotation_deg=float(np.degrees(rot)), reason=reason)
        print(f"[{self.name}] {sum(o.stable for o in objects.values())}/{len(objects)} stable "
              f"in {time.time() - t0:.0f}s")
        return CriticReport(self.name, objects=objects)
