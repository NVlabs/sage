#!/usr/bin/env bash
# Generate single rooms from text descriptions.
# Prerequisites: scripts/start_isaac_sim.sh is running; TRELLIS/FLUX servers are up;
# the agent model is configured (configs/models.json, e.g. ANTHROPIC_API_KEY set).
set -e
cd "$(dirname "$0")/.."

python generate.py room --room_desc "A bedroom."
python generate.py room --room_desc "A medium-sized kitchen."
python generate.py room --room_desc "A medium-sized rusty, dusty, and abandoned restroom."
python generate.py room --room_desc "A medium-sized van gogh the starry night style bedroom."
python generate.py room --room_desc "A living room with a coffee table holding a small toy rubik cube, a student desk positioned away from the coffee table, and a round table with a coke can positioned away from both other tables"
