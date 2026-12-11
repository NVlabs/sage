# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aggregate eval_stability.py results: pooled / per-scene stability and failure modes per protocol.

Usage:
    python aggregate.py results/stability            # prints a markdown table
    python aggregate.py results/stability --json out.json
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np


def failure_mode(entry):
    if entry.get("stable", True):
        return None
    if entry.get("settle") and not entry["settle"]["stable"]:
        prefix = "settle:"
    else:
        prefix = ""
    desc = entry.get("description", "")
    for key in ("fell", "tipped", "slid"):
        if desc.startswith(key):
            return prefix + key
    return prefix + "drift"


def aggregate(root):
    rows = {}
    for proto_dir in sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)):
        files = sorted(glob.glob(os.path.join(proto_dir, "*.json")))
        if not files:
            continue
        pooled_stable = pooled_total = 0
        per_scene, modes = [], Counter()
        settle_disp = []
        for f in files:
            data = json.load(open(f))
            dyn = [e for e in data["objects"].values() if not e.get("static") and "stable" in e]
            if not dyn:
                continue
            s = sum(e["stable"] for e in dyn)
            pooled_stable += s
            pooled_total += len(dyn)
            per_scene.append(s / len(dyn))
            modes.update(m for m in map(failure_mode, dyn) if m)
            settle_disp += [e["settle"]["displacement"] for e in dyn if e.get("settle")]
        rows[os.path.basename(proto_dir)] = {
            "scenes": len(per_scene),
            "objects": pooled_total,
            "pooled_stability": pooled_stable / pooled_total if pooled_total else float("nan"),
            "scene_mean_stability": float(np.mean(per_scene)) if per_scene else float("nan"),
            "scene_median_stability": float(np.median(per_scene)) if per_scene else float("nan"),
            "failure_modes": dict(modes.most_common()),
            "median_settle_displacement_mm": float(np.median(settle_disp) * 1000) if settle_disp else None,
        }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--json")
    args = parser.parse_args()
    rows = aggregate(args.root)
    print("| protocol | scenes | free bodies | pooled stable | scene mean | scene median | failure modes |")
    print("|---|---|---|---|---|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {r['scenes']} | {r['objects']} | {r['pooled_stability']:.1%} | "
              f"{r['scene_mean_stability']:.1%} | {r['scene_median_stability']:.1%} | {r['failure_modes']} |")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
