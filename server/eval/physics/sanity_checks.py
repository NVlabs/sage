# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analytic sanity checks for SAGE physics profiles (run inside Isaac Sim, headless).

Each case has a closed-form expectation, so we can tell whether a profile
behaves like real rigid-body physics:

* incline_20 / incline_30 : a 1 kg box on a slope with mu = 0.5. It must stay
  when tan(theta) < mu (20 deg) and slide when tan(theta) > mu (30 deg).
* topple   : a tall box whose centre of mass is outside its support. It must
  tip over (> 45 deg) within 3 s.
* free_fall: a box dropped from 2 m must fall 0.5 * g * t^2 = 1.10 m in 0.475 s.
* bound_mu0.1_incline_20 / bound_mu1_incline_30: controls proving that a
  bound physics material really changes friction (mu=0.1 must slide on 20 deg,
  mu=1.0 must hold on 30 deg).
* prim_api_low_friction: mu = 0.1 authored the SAGE v1 way (MaterialAPI on
  the collider prim, no material binding) on a 20 deg slope. If PhysX honours
  it, the box slides; if not, PhysX's default (0.5) applies and it stays.

Usage:
    python sanity_checks.py --out results/sanity.json
"""
import argparse
import json
import math
import os
import sys

FRICTION_CASES = {
    "prim_api_low_friction": (0.1, "prim_api"),
    "bound_mu0.1_incline_20": (0.1, "bound_material"),
    "bound_mu1_incline_30": (1.0, "bound_material"),
}

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_DIR = os.path.join(HERE, "..", "..", "isaacsim", "isaac.sim.mcp_extension", "isaac_sim_mcp_extension")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "results", "sanity.json"))
    parser.add_argument("--profiles", nargs="+", default=["realistic", "sage_legacy_eval", "legacy_friction_only",
                                                           "legacy_damping_only", "legacy_velocity_caps_only"])
    args = parser.parse_args()

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    import numpy as np
    import trimesh
    import omni.usd
    from pxr import Gf, UsdGeom, Vt
    sys.path.insert(0, os.path.abspath(EXT_DIR))
    import physics_profiles as pp
    import physics_sim as ps

    def protocol_for(name):
        legacy = pp.get_preset("sage_legacy_eval").physics
        base = pp.get_preset("realistic")
        base.settle.enabled = False
        if name == "legacy_friction_only":
            base.physics.static_friction = base.physics.dynamic_friction = 1e20
            base.physics.material_binding = "prim_api"
        elif name == "legacy_damping_only":
            base.physics.linear_damping = legacy.linear_damping
            base.physics.angular_damping = legacy.angular_damping
        elif name == "legacy_velocity_caps_only":
            base.physics.max_linear_velocity = legacy.max_linear_velocity
            base.physics.max_angular_velocity = legacy.max_angular_velocity
        elif name != "realistic":
            return pp.get_preset(name)
        base.name = name
        return base

    def add_mesh(stage, path, mesh, transform=None):
        if transform is not None:
            mesh = mesh.copy()
            mesh.apply_transform(transform)
        usd_mesh = UsdGeom.Mesh.Define(stage, path)
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
        usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32)))
        usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).ravel()))
        return stage.GetPrimAtPath(path)

    def rot_y(deg):
        return trimesh.transformations.rotation_matrix(math.radians(deg), [0, 1, 0])

    def translate(x, y, z):
        return trimesh.transformations.translation_matrix([x, y, z])

    def build(case, protocol):
        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.Xform.Define(stage, "/World")
        profile = protocol.physics
        ps.ensure_physics_scene(stage, profile)
        ground = trimesh.creation.box([20, 20, 0.2])
        box = trimesh.creation.box([0.2, 0.2, 0.2])
        if case.startswith("incline") or case.startswith("prim_api") or case.startswith("bound_"):
            theta = 30 if case in ("incline_30", "bound_mu1_incline_30") else 20
            if case in FRICTION_CASES:
                import copy
                profile = copy.deepcopy(profile)
                mu, binding = FRICTION_CASES[case]
                profile.static_friction = profile.dynamic_friction = mu
                profile.material_binding = binding
            slope = add_mesh(stage, "/World/slope", ground, rot_y(theta) @ translate(0, 0, -0.1))
            ps.apply_rigid_body_physics(stage, slope, profile, static=True, collision_approximation="convexHull")
            # box resting on the slope surface (1 mm gap)
            obj = add_mesh(stage, "/World/obj", box, rot_y(theta) @ translate(0, 0, 0.101))
            ps.apply_rigid_body_physics(stage, obj, profile, static=False, mass=1.0,
                                        collision_approximation="convexHull")
        else:
            floor = add_mesh(stage, "/World/floor", ground, translate(0, 0, -0.1))
            ps.apply_rigid_body_physics(stage, floor, profile, static=True, collision_approximation="convexHull")
            if case == "topple":
                tall = trimesh.creation.box([0.1, 0.1, 1.0])
                # pivot on the +x bottom edge, tilted 20 deg: CoM is outside the support
                tf = translate(0.05, 0, 0) @ rot_y(20) @ translate(-0.05, 0, 0.5)
                obj = add_mesh(stage, "/World/obj", tall, tf)
            else:  # free_fall
                obj = add_mesh(stage, "/World/obj", box, translate(0, 0, 2.0))
            ps.apply_rigid_body_physics(stage, obj, profile, static=False, mass=1.0,
                                        collision_approximation="convexHull")
        return stage

    def expected(case):
        return {
            "bound_mu0.1_incline_20": "bound physics material mu=0.1 on 20 deg: must slide (> 20 cm)",
            "bound_mu1_incline_30": "bound physics material mu=1.0 on 30 deg: must stay (< 1 cm)",
            "incline_20": "stays (tan20=0.36 < mu=0.5): displacement < 1 cm after 2 s",
            "incline_30": "slides (tan30=0.58 > mu=0.5): displacement > 20 cm after 2 s",
            "topple": "tips over: rotation > 45 deg within 3 s",
            "free_fall": "falls 1.10 m in 0.475 s (0.5*g*t^2)",
            "prim_api_low_friction": "slides if prim-level MaterialAPI (mu=0.1) is honoured; stays if ignored",
        }[case]

    durations = {"bound_mu0.1_incline_20": 2.0, "bound_mu1_incline_30": 2.0, "incline_20": 2.0, "incline_30": 2.0, "topple": 3.0, "free_fall": 0.475,
                 "prim_api_low_friction": 2.0}

    results = []
    for name in args.profiles:
        for case in durations:
            protocol = protocol_for(name)
            protocol.criterion.duration = durations[case]
            stage = build(case, protocol)
            app.update()
            report = ps.run_stability_test(["/World/obj"], protocol, stage=stage)
            m = report.test["/World/obj"]
            dz = m.final_position[2] - m.initial_position[2]
            if case == "bound_mu0.1_incline_20":
                ok = m.displacement > 0.2
            elif case == "bound_mu1_incline_30":
                ok = m.displacement < 0.01
            elif case == "incline_20":
                ok = m.displacement < 0.01
            elif case == "incline_30":
                ok = m.displacement > 0.2
            elif case == "topple":
                ok = m.rotation_deg > 45
            elif case == "free_fall":
                ok = abs(-dz - 0.5 * 9.81 * 0.475 ** 2) < 0.05
            else:
                ok = None  # informational
            row = dict(profile=name, case=case, expected=expected(case), pass_=ok,
                       displacement_m=round(m.displacement, 4), rotation_deg=round(m.rotation_deg, 2),
                       dz_m=round(dz, 4))
            results.append(row)
            print(json.dumps(row), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    app.close()


if __name__ == "__main__":
    main()
