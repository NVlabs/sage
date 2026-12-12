#!/usr/bin/env bash
# Start headless Isaac Sim with the SAGE MCP extension, restarting it if it crashes.
# Run it in its own terminal (or in the background) before any generation script.
cd "$(dirname "$0")/.."
while true; do
    echo "Starting Isaac Sim at $(date)..."
    ./isaac_sim_conda.sh --no-window omni.isaac.sim --enable isaac.sim.mcp_extension
    echo "Isaac Sim exited at $(date), restarting..."
    sleep 5
done
