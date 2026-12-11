# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score saved SAGE layouts with any physics critic(s) from ``physics_critics``.

    python eval/physics/eval_critics.py --critic mujoco:simnetpp --out results/critics \
        path/to/layout_a.json path/to/layout_b.json

The layout's folder must hold the object meshes (``<dir>/<source>/<id>.ply``, or
``<dir>/objects/<id>.ply`` for SAGE-10k). ``isaac:*`` critics need the Isaac Sim MCP
extension running; for standalone Isaac runs use ``eval_stability.py`` instead.
Writes ``<out>/<layout>.json`` per layout and ``<out>/summary.csv``.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from physics_critics import combine, configure, get_critics  # noqa: E402


def evaluate_layout(layout_path, critics, require):
    with open(layout_path) as f:
        layout = json.load(f)
    scene_dir = os.path.dirname(os.path.abspath(layout_path))
    rooms = {}
    for room in layout["rooms"]:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(room, f)
        try:
            reports = [c.evaluate(f.name, scene_dir) for c in critics]
        finally:
            os.unlink(f.name)
        free = [o["id"] for o in room["objects"] if o.get("place_id") != "wall"]
        combined = combine(reports, require)
        rooms[room["id"]] = {
            "n_free": len(free),
            "unstable": combined.get("unstable_objects", []),
            "status": combined["status"],
            "message": combined.get("message", ""),
            "per_critic": {r.critic: {"error": r.error,
                                      "objects": {k: asdict(v) for k, v in r.objects.items()}} for r in reports},
        }
    return rooms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--critic", default=None, help="critic spec (default: $SAGE_PHYSICS_CRITIC or isaac:realistic)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = configure(args.critic)
    critics = get_critics()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for path in args.layouts:
        name = os.path.splitext(os.path.basename(path))[0]
        t0 = time.time()
        rooms = evaluate_layout(path, critics, cfg["require"])
        with open(os.path.join(args.out, f"{name}.json"), "w") as f:
            json.dump({"layout": os.path.abspath(path), "critics": cfg["critics"],
                       "require": cfg["require"], "rooms": rooms}, f, indent=1)
        n = sum(r["n_free"] for r in rooms.values())
        ok = all(r["status"] == "success" for r in rooms.values())
        stable = n - sum(len(r["unstable"]) for r in rooms.values())
        rows.append({"layout": name, "critics": "+".join(cfg["critics"]), "n_free": n,
                     "stable": stable if ok else "", "ratio": f"{stable / n:.4f}" if ok and n else "",
                     "error": "" if ok else "; ".join(r["message"] for r in rooms.values() if r["message"]),
                     "seconds": round(time.time() - t0, 1)})
        print(f"{name}: {rows[-1]['stable']}/{n} free bodies stable ({rows[-1]['ratio'] or rows[-1]['error']})")
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
