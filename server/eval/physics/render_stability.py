# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quick-look renders of a stability report: top view and two side views (meters, z-up).

Each object is drawn as the 2D convex hull of its projected vertices (fast and
good enough to check poses, units and which objects moved):
    light gray  floor / walls          gray  welded (wall-mounted) objects
    blue        stable free bodies     red   unstable free bodies
    red dashed  simulated final pose of unstable objects, arrow = displacement
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

VIEWS = [("top (x-y)", 0, 1, 2), ("front (x-z)", 0, 2, 1), ("side (y-z)", 1, 2, 0)]


def _hull(points2d):
    try:
        return points2d[ConvexHull(points2d).vertices]
    except Exception:
        return None


def _transform(vertices, relative_transform):
    t = np.asarray(relative_transform)
    return vertices @ t[:3, :3].T + t[:3, 3]


def render_report(mesh_info, per_object, out_png, title=""):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    items = []
    for mesh_id, info in mesh_info.items():
        v = np.asarray(info["mesh"].vertices)
        if len(v) > 4000:
            v = v[np.random.default_rng(0).choice(len(v), 4000, replace=False)]
        rec = per_object.get(mesh_id)
        if rec is None:
            kind = "arch"
        elif rec.get("static"):
            kind = "static"
        elif rec.get("stable", True):
            kind = "stable"
        else:
            kind = "unstable"
        items.append((mesh_id, v, kind, rec))
    style = {"arch": dict(fc=(0.85, 0.85, 0.85, 0.25), ec="none", z=0),
             "static": dict(fc=(0.5, 0.5, 0.5, 0.6), ec="k", z=1),
             "stable": dict(fc=(0.2, 0.45, 0.9, 0.55), ec="k", z=2),
             "unstable": dict(fc=(0.9, 0.15, 0.15, 0.75), ec="k", z=3)}
    for ax, (name, a, b, depth) in zip(axes, VIEWS):
        # painter's order: far first. Top view looks down -z, front view looks along +y, side along -x.
        sign = {2: 1, 1: -1, 0: 1}[depth]
        order = sorted(items, key=lambda it: sign * it[1][:, depth].mean())
        for mesh_id, v, kind, rec in order:
            hull = _hull(v[:, [a, b]])
            if hull is None:
                continue
            st = style[kind]
            ax.add_patch(Polygon(hull, closed=True, fc=st["fc"], ec=st["ec"], lw=0.3, zorder=st["z"]))
            if kind == "unstable" and rec.get("relative_transform"):
                total = rec.get("total_relative_transform", rec["relative_transform"])
                v1 = _transform(v, total)
                hull1 = _hull(v1[:, [a, b]])
                if hull1 is not None:
                    ax.add_patch(Polygon(hull1, closed=True, fill=False, ec="red", ls="--", lw=1.0, zorder=4))
                # body-frame origin moves by the total transform; draw from mesh centre for readability
                c0 = v.mean(0)
                p0 = c0
                p1 = _transform(c0[None], total)[0]
                ax.annotate("", xy=(p1[a], p1[b]), xytext=(p0[a], p0[b]), zorder=5,
                            arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2))
        all_v = np.concatenate([it[1] for it in items])
        lo, hi = all_v.min(0), all_v.max(0)
        ax.set_xlim(lo[a] - 0.2, hi[a] + 0.2)
        ax.set_ylim(lo[b] - 0.2, hi[b] + 0.2)
        ax.set_aspect("equal")
        ax.set_xlabel("xyz"[a] + " [m]")
        ax.set_ylabel("xyz"[b] + " [m]")
        ax.set_title(name)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png
