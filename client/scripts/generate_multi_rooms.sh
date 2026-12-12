#!/usr/bin/env bash
# Generate multi-room layouts from prompt files in prompts/multi_room/.
# Prerequisites: see generate_from_room_desc.sh.
set -e
cd "$(dirname "$0")/.."

python generate.py prompt-file --prompt prompts/multi_room/craft.txt
