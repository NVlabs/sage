#!/usr/bin/env bash
# Generate rooms for robot manipulation tasks (also parses the task and checks robot feasibility).
# Prerequisites: see generate_from_room_desc.sh.
set -e
cd "$(dirname "$0")/.."

python generate.py robot-task --room_type "living room" --robot_type "franka arm" \
    --task_description "In a living room with a coffee table holding a small toy rubik cube and a plate, a student desk positioned away from the coffee table, and a round table with a coke can positioned away from both other tables, the robot must pick up the toy rubik cube from the coffee table and place it on the plate on the same coffee table."

python generate.py robot-task --room_type "living room" --robot_type "mobile franka" \
    --task_description "In a living room with a coffee table holding a small toy rubik cube, a student desk positioned away from the coffee table, and a round table with a coke can positioned away from both other tables, the robot must pick up the toy rubik cube from the coffee table and place it on the student desk, then navigate to the round table to pick up the coke can and place it on the coffee table."

python generate.py robot-task --room_type "bedroom" --robot_type "mobile franka" \
    --task_description "In a bedroom, the robot must pick up the water bottle from the nightstand and place it on the desk."

python generate.py robot-task --room_type "office" --robot_type "mobile franka" \
    --task_description "In an office with a desk holding a coffee mug and document folder with an office chair in front, a bookshelf with a stapler against the wall, a filing cabinet with a tape dispenser positioned away from the desk and bookshelf, and a side table near the desk, the robot must pick up the coffee mug from the desk and place it on the side table."
