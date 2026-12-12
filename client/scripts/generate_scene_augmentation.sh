#!/usr/bin/env bash
# Regenerate a room around the task-relevant objects of an existing robot-task layout.
# Usage: scripts/generate_scene_augmentation.sh <layout_id>
set -e
cd "$(dirname "$0")/.."
layout_id=${1:?usage: $0 <layout_id>}

python generate.py scene-aug \
    --base_layout ../server/results/${layout_id}/${layout_id}.json \
    --from_task_required_objects
