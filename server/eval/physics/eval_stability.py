# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate the physical stability of SAGE layouts under one or more physics protocols.

Runs headless Isaac Sim. For every layout and protocol it builds the scene with
the same code the generation critic uses (``usd_utils.convert_mesh_to_usd``),
runs ``physics_sim.run_stability_test`` and writes:

    <out>/<protocol>/<layout_id>.json   per-object motion, stability and reasons
    <out>/<protocol>/settled/<layout_id>.json   layout with settled poses (if the protocol settles)
    <out>/summary.csv                   one row per (layout, protocol)

Stability ratios are reported over two denominators:
    * ``dynamic``: free bodies only (wall-mounted objects are welded), as SceneSmith / SimNet++ do.
    * ``all_tracked``: every non-architectural object incl. welded wall objects (SAGE v1 eval).

Usage:
    python eval_stability.py --layouts "/data/SAGE-10k/unzipped/*/layout_*.json" \
        --protocols sage_legacy_eval realistic scenesmith_like --out results/stability
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
EXT_DIR = os.path.join(SERVER_DIR, "isaacsim", "isaac.sim.mcp_extension", "isaac_sim_mcp_extension")


def load_extension_modules():
    """Import the extension's physics modules without starting the Kit extension itself."""
    pkg = types.ModuleType("isaac_sim_mcp_extension")
    pkg.__path__ = [EXT_DIR]
    sys.modules.setdefault("isaac_sim_mcp_extension", pkg)
    from isaac_sim_mcp_extension import physics_profiles, physics_sim, usd_utils
    return physics_profiles, physics_sim, usd_utils


ARCH_PREFIXES = ("wall_room_", "window_", "floor_")


def build_stage(layout_path, protocol, usd_utils):
    import omni.usd
    from pxr import UsdGeom
    sys.path.insert(0, SERVER_DIR)
    from tex_utils_local import dict_to_floor_plan, export_layout_to_mesh_dict_list

    with open(layout_path) as f:
        layout = dict_to_floor_plan(json.load(f))
    mesh_info = export_layout_to_mesh_dict_list(layout, os.path.dirname(layout_path))

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))

    objects = {}
    doors, frames = [], []
    for mesh_id, info in mesh_info.items():
        if mesh_id.startswith("door_"):
            (frames if mesh_id.endswith("_frame") else doors).append(mesh_id)
            continue
        mesh = info["mesh"]
        usd_utils.convert_mesh_to_usd(
            stage, f"/World/{mesh_id}", mesh.vertices, mesh.faces, "sdf", info["static"],
            info.get("articulation"), mass=info.get("mass", 1.0), texture=None,
            usd_internal_art_reference_path=f"/World/{mesh_id}", physics_profile=protocol.physics)
        if not mesh_id.startswith(ARCH_PREFIXES):
            objects[mesh_id] = info
    for door_id, frame_id in zip(sorted(doors), sorted(frames)):
        usd_utils.door_frame_to_usd(
            stage, f"/World/{door_id}", f"/World/{frame_id}", mesh_info[door_id]["mesh"],
            mesh_info[frame_id]["mesh"], mesh_info[door_id].get("articulation"), None, None,
            physics_profile=protocol.physics)
    return stage, layout, objects, mesh_info


def settled_layout(layout_path, report, objects, prefix="/World/"):
    """Return the layout dict with settled poses written back (objects that settled cleanly only)."""
    from scipy.spatial.transform import Rotation as R

    with open(layout_path) as f:
        data = json.load(f)
    for room in data["rooms"]:
        for obj in room["objects"]:
            m = report.settle.get(prefix + obj["id"])
            if m is None or not m.stable:
                continue
            t_obj = np.eye(4)
            t_obj[:3, :3] = R.from_euler("xyz", [obj["rotation"][k] for k in "xyz"], degrees=True).as_matrix()
            t_obj[:3, 3] = [obj["position"][k] for k in "xyz"]
            t_new = np.array(m.relative_transform) @ t_obj
            obj["position"] = dict(zip("xyz", map(float, t_new[:3, 3])))
            obj["rotation"] = dict(zip("xyz", map(float, R.from_matrix(t_new[:3, :3]).as_euler("xyz", degrees=True))))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layouts", nargs="+", required=True, help="layout JSON paths or globs")
    parser.add_argument("--protocols", nargs="+", default=["sage_legacy_eval", "realistic"])
    parser.add_argument("--out", default=os.path.join(HERE, "results", "stability"))
    parser.add_argument("--render", action="store_true", help="save before/after renders per layout")
    args = parser.parse_args()

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    import trimesh  # noqa: F401  (after SimulationApp so Kit's python path is set)

    physics_profiles, physics_sim, usd_utils = load_extension_modules()
    layouts = sorted({p for pattern in args.layouts for p in glob.glob(pattern)})
    os.makedirs(args.out, exist_ok=True)
    summary_path = os.path.join(args.out, "summary.csv")
    write_header = not os.path.exists(summary_path)
    summary = open(summary_path, "a", newline="")
    writer = csv.writer(summary)
    if write_header:
        writer.writerow(["layout", "protocol", "n_dynamic", "n_static_objects", "stable_dynamic",
                         "ratio_dynamic", "ratio_all_tracked", "settle_unstable", "seconds"])

    for layout_path in layouts:
        layout_id = os.path.splitext(os.path.basename(layout_path))[0]
        for name in args.protocols:
            out_json = os.path.join(args.out, name, f"{layout_id}.json")
            if os.path.exists(out_json):
                continue
            protocol = physics_profiles.resolve_protocol(name)
            t0 = time.time()
            try:
                stage, layout, objects, mesh_info = build_stage(layout_path, protocol, usd_utils)
                app.update()
                paths = [f"/World/{k}" for k in objects]
                diag = {f"/World/{k}": float((v["mesh"].bounds[1] - v["mesh"].bounds[0]).dot(
                    v["mesh"].bounds[1] - v["mesh"].bounds[0]) ** 0.5) for k, v in objects.items()}
                report = physics_sim.run_stability_test(paths, protocol, bbox_diagonals=diag, stage=stage)
            except Exception as e:  # keep going, record the failure
                import traceback
                traceback.print_exc()
                writer.writerow([layout_id, name, "", "", "", "", "", "", f"error: {e}"])
                summary.flush()
                continue

            per_object = {}
            n_dyn = n_stable = n_static = settle_unstable = 0
            for obj_id, info in objects.items():
                path = f"/World/{obj_id}"
                static = bool(info["static"])
                m = report.test.get(path)
                entry = {"static": static, "mass": info.get("mass")}
                if m is not None:
                    entry.update(m.to_dict())
                    entry["description"] = physics_sim.describe_motion(m)
                    if path in report.settle:
                        s = report.settle[path]
                        # total motion over settle + test, for reporting and rendering
                        entry["total_relative_transform"] = (
                            np.array(m.relative_transform) @ np.array(s.relative_transform)).tolist()
                        entry["origin_position"] = s.initial_position
                        entry["settle"] = {"displacement": s.displacement, "rotation_deg": s.rotation_deg,
                                           "stable": s.stable, "reason": s.reason}
                        settle_unstable += int(not s.stable)
                    if not static:
                        n_dyn += 1
                        n_stable += int(m.stable)
                else:
                    n_static += int(static)
                per_object[obj_id] = entry
            n_static = sum(1 for v in objects.values() if v["static"])
            ratio_dyn = n_stable / n_dyn if n_dyn else float("nan")
            ratio_all = (n_stable + n_static) / (n_dyn + n_static) if (n_dyn + n_static) else float("nan")
            os.makedirs(os.path.dirname(out_json), exist_ok=True)
            with open(out_json, "w") as f:
                json.dump({"layout": layout_path, "protocol": protocol.to_dict(), "ratio_dynamic": ratio_dyn,
                           "ratio_all_tracked": ratio_all, "objects": per_object}, f, indent=1)
            if protocol.settle.enabled and protocol.settle.write_back:
                settled_dir = os.path.join(args.out, name, "settled")
                os.makedirs(settled_dir, exist_ok=True)
                with open(os.path.join(settled_dir, f"{layout_id}.json"), "w") as f:
                    json.dump(settled_layout(layout_path, report, objects), f, indent=1)
            if args.render:
                from render_stability import render_report
                render_report(mesh_info, per_object, os.path.join(args.out, name, "vis", f"{layout_id}.png"),
                              title=f"{layout_id} | {name} | stable {ratio_dyn:.1%} of {n_dyn} free bodies")
            dt = time.time() - t0
            writer.writerow([layout_id, name, n_dyn, n_static, n_stable, f"{ratio_dyn:.4f}", f"{ratio_all:.4f}",
                             settle_unstable, f"{dt:.1f}"])
            summary.flush()
            print(f"[{name}] {layout_id}: {n_stable}/{n_dyn} free bodies stable ({ratio_dyn:.1%}), "
                  f"all-tracked {ratio_all:.1%}, {dt:.0f}s", flush=True)
    summary.close()
    app.close()


if __name__ == "__main__":
    main()
