# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mesh export for a layout stored in any directory (physics critics and evaluation).

Unlike ``tex_utils`` (which reads ``server/results/<layout_id>/``), these functions take the
layout directory, also accept the SAGE-10k release layout (``objects/<id>.ply``), add ceilings,
and mark wall-mounted objects static (welded) with their mass. Everything else is shared with
``tex_utils``.
"""

import numpy as np
import trimesh

from constants import RESULTS_DIR
from models import FloorPlan, Room
from tex_utils import (  # noqa: F401  (shared helpers, re-exported)
    dict_to_room,
    dict_to_wall,
    dict_to_door,
    dict_to_window,
    dict_to_object,
    apply_object_transform,
    apply_object_transform_return_transform,
    apply_object_transform_direct,
    create_floor_mesh,
    create_room_meshes_with_openings,
    create_wall_mesh,
    create_door_mesh,
    create_door_frame_mesh,
    create_window_mesh,
    create_door_opening_mesh,
    create_window_opening_mesh,
    get_door_unique_id,
    get_window_unique_id,
    create_floor_mesh_tex_coords,
    create_wall_mesh_tex_coords,
    _simple_planar_uv_mapping,
    get_textured_object_mesh,
    get_textured_object_mesh_from_layout_id,
    get_textured_object_mesh_from_object,
)


def dict_to_floor_plan(layout_data: dict) -> FloorPlan:
    """
    Convert a dictionary (from JSON) back to a FloorPlan object.
    
    Args:
        layout_data: Dictionary containing the floor plan data
        
    Returns:
        FloorPlan object reconstructed from the dictionary
        
    Raises:
        ValueError: If the data structure is invalid or incomplete
    """
    try:
        # Convert rooms
        rooms = []
        for room_data in layout_data["rooms"]:
            room = dict_to_room(room_data)
            rooms.append(room)
        
        # Create FloorPlan object
        floor_plan = FloorPlan(
            id=layout_data["id"],
            rooms=rooms,
            total_area=layout_data["total_area"],
            building_style=layout_data["building_style"],
            description=layout_data["description"],
            created_from_text=layout_data["created_from_text"]
        )
        
        return floor_plan
        
    except KeyError as e:
        raise ValueError(f"Missing required field in layout data: {e}")
    except Exception as e:
        raise ValueError(f"Error converting layout data: {e}")

def create_ceiling_mesh(room: Room) -> trimesh.Trimesh:
    """Create a ceiling mesh for a room."""
    pos = room.position
    dims = room.dimensions
    
    # Create floor as a thin box
    ceiling_thickness = 0.1
    ceiling_box = trimesh.creation.box(
        extents=[dims.width, dims.length, ceiling_thickness],
        transform=trimesh.transformations.translation_matrix([
            pos.x + dims.width/2,
            pos.y + dims.length/2,
            pos.z + dims.height + ceiling_thickness/2
        ])
    )

    return ceiling_box

def export_layout_to_mesh_dict_list(layout: FloorPlan, layout_dir: str):
    """
    Export a FloorPlan object to a mesh file using trimesh.
    Creates gray boxes for walls/floors, red boxes for doors, blue boxes for windows,
    and includes actual object meshes with their transforms.
    Uses boolean operations to cut door/window openings in walls.
    
    Args:
        layout: FloorPlan object to export
    """
    import os
    import pickle

    def get_object_mesh(source, source_id):
        # Generation layout: <layout_dir>/<source>/<id>.ply; SAGE-10k release: <layout_dir>/objects/<id>.ply
        for object_save_path in (f"{layout_dir}/{source}/{source_id}.ply", f"{layout_dir}/objects/{source_id}.ply"):
            if os.path.exists(object_save_path):
                return trimesh.load(object_save_path, process=False)
        return None
        
    def get_object_mesh_texture(source, source_id):
        tex_coords_save_path = f"{layout_dir}/{source}/{source_id}_tex_coords.pkl"
        texture_map_path = f"{layout_dir}/{source}/{source_id}_texture.png"
        if os.path.exists(tex_coords_save_path):
            with open(tex_coords_save_path, "rb") as f:
                tex_coords = pickle.load(f)
            return {
                "vts": tex_coords["vts"],
                "fts": tex_coords["fts"],
                "texture_map_path": texture_map_path
            }
        else:
            return None
    
    mesh_info_dict = {}

    # Collections for different mesh types
    floor_meshes = []
    wall_meshes = []
    door_meshes = []
    window_meshes = []
    object_meshes = []
    
    # Track processed bidirectional doors/windows to avoid duplicates
    processed_doors = set()
    processed_windows = set()
    
    # Process each room
    for room in layout.rooms:
        # Create floor mesh
        floor_mesh = create_floor_mesh(room)
        floor_mesh_texture_map_path = f"{layout_dir}/materials/{room.floor_material}.png"
        # TODO: generate tex coords for floor mesh
        floor_mesh_tex_coords = create_floor_mesh_tex_coords(floor_mesh)
        # floor_meshes.append(floor_mesh)

        mesh_info_dict[f"floor_{room.id}"] = {
            "mesh": floor_mesh,
            "static": True,
            "texture": {
                "vts": floor_mesh_tex_coords["vts"],
                "fts": floor_mesh_tex_coords["fts"],
                "texture_map_path": floor_mesh_texture_map_path
            }
        }
        
        # Create wall meshes with door/window cutouts
        room_wall_meshes, room_door_meshes, room_window_meshes, room_wall_ids, room_door_ids, room_window_ids = create_room_meshes_with_openings(
            room, processed_doors, processed_windows
        )
        
        # wall_meshes.extend(room_wall_meshes)
        # door_meshes.extend(room_door_meshes)
        # window_meshes.extend(room_window_meshes)

        wall_mesh_texture_map_path = f"{layout_dir}/materials/{room.walls[0].material}.png"

        for wall_id, wall_mesh in zip(room_wall_ids, room_wall_meshes):
            # TODO: generate tex coords for wall mesh
            wall_mesh_tex_coords = create_wall_mesh_tex_coords(wall_mesh)
            mesh_info_dict[f"{wall_id}"] = {
                "mesh": wall_mesh,
                "static": True,
                "texture": {
                    "vts": wall_mesh_tex_coords["vts"],
                    "fts": wall_mesh_tex_coords["fts"],
                    "texture_map_path": wall_mesh_texture_map_path
                }
            }

        for window_id, window_mesh in zip(room_window_ids, room_window_meshes):
            # window_mesh_tex_coords = create_window_mesh_tex_coords(window_mesh)

            window_mesh_texture_map_path = f"{layout_dir}/materials/{window_id}_texture.png"
            window_mesh_tex_coords_save_path = f"{layout_dir}/materials/{window_id}_tex_coords.pkl"
            with open(window_mesh_tex_coords_save_path, "rb") as f:
                window_mesh_tex_coords = pickle.load(f)

            mesh_info_dict[f"{window_id}"] = {
                "mesh": window_mesh,
                "static": True,
                "texture": {
                    "vts": window_mesh_tex_coords["vts"],
                    "fts": window_mesh_tex_coords["fts"],
                    "texture_map_path": window_mesh_texture_map_path
                }
            }

        ceiling_mesh = create_ceiling_mesh(room)
        ceiling_mesh_texture_map_path = f"{layout_dir}/materials/{room.walls[0].material}.png"
        # TODO: generate tex coords for floor mesh
        ceiling_mesh_tex_coords = create_wall_mesh_tex_coords(ceiling_mesh)

        mesh_info_dict[f"floor_{room.id}_ceiling"] = {
            "mesh": ceiling_mesh,
            "static": True,
            "texture": {
                "vts": ceiling_mesh_tex_coords["vts"],
                "fts": ceiling_mesh_tex_coords["fts"],
                "texture_map_path": ceiling_mesh_texture_map_path
            }
        }
            
    # Process each room
    for room in layout.rooms:
        # Create object meshes with transforms
        for obj in room.objects:
            obj_mesh = get_object_mesh(obj.source, obj.source_id)
            if obj_mesh is not None:
                # Apply transforms to the object mesh
                transformed_mesh = apply_object_transform(obj_mesh, obj)
                texture_info = get_object_mesh_texture(obj.source, obj.source_id)

                mesh_info_dict[obj.id] = {
                    "mesh": transformed_mesh,
                    "static": obj.place_id == "wall",  # wall-mounted objects are welded
                    "texture": texture_info,
                    "mass": getattr(obj, "mass", 1.0),
                }


    door_center_list = []

    for room in layout.rooms:
        wall_map = {wall.id: wall for wall in room.walls}

        # Add doors - position them at the inner room boundary
        for door in room.doors:

            if door.opening:
                continue

            # Get the wall this door is on
            wall = wall_map.get(door.wall_id)
            assert wall is not None, f"Wall {door.wall_id} not found"

            start_point = wall.start_point
            end_point = wall.end_point
            
            position_on_wall = door.position_on_wall
            door_center_x = start_point.x + (end_point.x - start_point.x) * position_on_wall
            door_center_y = start_point.y + (end_point.y - start_point.y) * position_on_wall

            duplicate_door = False
            for door_center_prev_x, door_center_prev_y in door_center_list:
                if abs(door_center_x - door_center_prev_x) < 0.01 and abs(door_center_y - door_center_prev_y) < 0.01:
                    duplicate_door = True
                    break
            
            if duplicate_door:
                continue

            door_center_list.append((door_center_x, door_center_y))
            
            thickness_scale = 0.99
            size_scale = 0.99

            door_width_original = door.width
            door_thickness = wall.thickness * thickness_scale

            delta_s = 0.5 * (1 - size_scale) * door_width_original
            delta_r_min = max(0, ((0.5 * door_thickness) ** 2 - delta_s ** 2) / (2 * delta_s))
            delta_r = delta_r_min * 1.1

            door_size_offset_calculated = (size_scale - 1) * door_width_original
            door_mesh = create_door_mesh(wall, door, size_scale=1.0, thickness_scale=thickness_scale, door_size_offset=door_size_offset_calculated)
            door_frame_mesh = create_door_frame_mesh(wall, door, size_scale=1.0, thickness_scale=1.05, frame_width=0.05)


            # Calculate door position on wall
            start = np.array([wall.start_point.x, wall.start_point.y, 0])
            end = np.array([wall.end_point.x, wall.end_point.y, 0])
            wall_vector = end - start
            wall_vector_norm = wall_vector / np.linalg.norm(wall_vector)
            
            # Position along the wall
            door_center_point = start + wall_vector * door.position_on_wall
            door_start_point = door_center_point - wall_vector_norm * door.width / 2

            door_rotate_axis_point_lower = door_start_point + wall_vector_norm * (delta_s + delta_r)
            door_rotate_axis_point_lower[2] = 0.
            door_rotate_axis_point_upper = door_start_point + wall_vector_norm * (delta_s + delta_r)
            door_rotate_axis_point_upper[2] = door.height

            door_mesh_texture_map_path = f"{layout_dir}/materials/{door.door_material}_texture.png"

            door_mesh_tex_coords_save_path = f"{layout_dir}/materials/{door.door_material}_tex_coords.pkl"
            with open(door_mesh_tex_coords_save_path, "rb") as f:
                door_mesh_tex_coords = pickle.load(f)

            texture_info = {
                "vts": door_mesh_tex_coords["vts"],
                "fts": door_mesh_tex_coords["fts"],
                "texture_map_path": door_mesh_texture_map_path
            }


            mesh_info_dict[f"{door.id}"] = {
                "mesh": door_mesh,
                "static": False,
                "articulation": (door_rotate_axis_point_lower, door_rotate_axis_point_upper),
                "texture": texture_info
            }

            # Add door frame mesh to the dictionary
            # Use door-specific frame texture based on door material
            door_frame_texture_map_path = f"{layout_dir}/materials/{door.door_material}_frame_texture.png"
            door_frame_tex_coords_save_path = f"{layout_dir}/materials/{door.door_material}_frame_tex_coords.pkl"
            
            # Check if door frame texture files exist, if not use door material as fallback
            if not os.path.exists(door_frame_tex_coords_save_path):
                door_frame_texture_map_path = door_mesh_texture_map_path
                door_frame_tex_coords_save_path = door_mesh_tex_coords_save_path
            
            with open(door_frame_tex_coords_save_path, "rb") as f:
                door_frame_tex_coords = pickle.load(f)

            door_frame_texture_info = {
                "vts": door_frame_tex_coords["vts"],
                "fts": door_frame_tex_coords["fts"],
                "texture_map_path": door_frame_texture_map_path
            }

            mesh_info_dict[f"{door.id}_frame"] = {
                "mesh": door_frame_mesh,
                "static": True,  # Door frame is static, doesn't move with door
                "texture": door_frame_texture_info
            }


    return mesh_info_dict

def export_single_room_layout_to_mesh_dict_list(layout: FloorPlan, room_id: str):
    """
    Export a FloorPlan object to a mesh file using trimesh.
    Creates gray boxes for walls/floors, red boxes for doors, blue boxes for windows,
    and includes actual object meshes with their transforms.
    Uses boolean operations to cut door/window openings in walls.
    
    Args:
        layout: FloorPlan object to export
    """
    import os
    import pickle

    layout_save_dir = RESULTS_DIR
    
    def get_object_mesh(source, source_id, layout_id):
        object_save_path = f"{layout_save_dir}/{layout_id}/{source}/{source_id}.ply"
        if os.path.exists(object_save_path):
            return trimesh.load(object_save_path)
        else:
            return None
        
    def get_object_mesh_texture(source, source_id, layout_id):
        tex_coords_save_path = f"{layout_save_dir}/{layout_id}/{source}/{source_id}_tex_coords.pkl"
        texture_map_path = f"{layout_save_dir}/{layout_id}/{source}/{source_id}_texture.png"
        if os.path.exists(tex_coords_save_path):
            with open(tex_coords_save_path, "rb") as f:
                tex_coords = pickle.load(f)
            return {
                "vts": tex_coords["vts"],
                "fts": tex_coords["fts"],
                "texture_map_path": texture_map_path
            }
        else:
            return None
    
    mesh_info_dict = {}

    
    # Track processed bidirectional doors/windows to avoid duplicates
    processed_doors = set()
    processed_windows = set()
    
    # Process each room
    all_rooms = layout.rooms
    room = next(room for room in all_rooms if room.id == room_id)
    
    # Create floor mesh
    floor_mesh = create_floor_mesh(room)
    floor_mesh_texture_map_path = f"{layout_save_dir}/{layout.id}/materials/{room.floor_material}.png"
    # TODO: generate tex coords for floor mesh
    floor_mesh_tex_coords = create_floor_mesh_tex_coords(floor_mesh)
    # floor_meshes.append(floor_mesh)

    mesh_info_dict[f"floor_{room.id}"] = {
        "mesh": floor_mesh,
        "static": True,
        "texture": {
            "vts": floor_mesh_tex_coords["vts"],
            "fts": floor_mesh_tex_coords["fts"],
            "texture_map_path": floor_mesh_texture_map_path
        }
    }
    
    # Create wall meshes with door/window cutouts
    room_wall_meshes, room_door_meshes, room_window_meshes, room_wall_ids, room_door_ids, room_window_ids = create_room_meshes_with_openings(
        room, processed_doors, processed_windows
    )
    
    # wall_meshes.extend(room_wall_meshes)
    # door_meshes.extend(room_door_meshes)
    # window_meshes.extend(room_window_meshes)

    wall_mesh_texture_map_path = f"{layout_save_dir}/{layout.id}/materials/{room.walls[0].material}.png"

    for wall_id, wall_mesh in zip(room_wall_ids, room_wall_meshes):
        # TODO: generate tex coords for wall mesh
        wall_mesh_tex_coords = create_wall_mesh_tex_coords(wall_mesh)
        mesh_info_dict[f"{wall_id}"] = {
            "mesh": wall_mesh,
            "static": True,
            "texture": {
                "vts": wall_mesh_tex_coords["vts"],
                "fts": wall_mesh_tex_coords["fts"],
                "texture_map_path": wall_mesh_texture_map_path
            }
        }

    for window_id, window_mesh in zip(room_window_ids, room_window_meshes):
        # window_mesh_tex_coords = create_window_mesh_tex_coords(window_mesh)

        window_mesh_texture_map_path = f"{layout_save_dir}/{layout.id}/materials/{window_id}_texture.png"
        window_mesh_tex_coords_save_path = f"{layout_save_dir}/{layout.id}/materials/{window_id}_tex_coords.pkl"
        with open(window_mesh_tex_coords_save_path, "rb") as f:
            window_mesh_tex_coords = pickle.load(f)

        mesh_info_dict[f"{window_id}"] = {
            "mesh": window_mesh,
            "static": True,
            "texture": {
                "vts": window_mesh_tex_coords["vts"],
                "fts": window_mesh_tex_coords["fts"],
                "texture_map_path": window_mesh_texture_map_path
            }
        }

    # Process each room
    # Create object meshes with transforms
    for obj in room.objects:
        obj_mesh = get_object_mesh(obj.source, obj.source_id, layout.id)
        if obj_mesh is not None:
            # Apply transforms to the object mesh
            transformed_mesh = apply_object_transform(obj_mesh, obj)
            texture_info = get_object_mesh_texture(obj.source, obj.source_id, layout.id)

            mesh_info_dict[obj.id] = {
                "mesh": transformed_mesh,
                "static": obj.place_id == "wall",  # wall-mounted objects are welded
                "texture": texture_info,
                "mass": getattr(obj, "mass", 1.0),
            }


    door_center_list = []


    wall_map = {wall.id: wall for wall in room.walls}

    # Add doors - position them at the inner room boundary
    for door in room.doors:

            if door.opening:
                continue

            # Get the wall this door is on
            wall = wall_map.get(door.wall_id)
            assert wall is not None, f"Wall {door.wall_id} not found"

            start_point = wall.start_point
            end_point = wall.end_point
            
            position_on_wall = door.position_on_wall
            door_center_x = start_point.x + (end_point.x - start_point.x) * position_on_wall
            door_center_y = start_point.y + (end_point.y - start_point.y) * position_on_wall

            duplicate_door = False
            for door_center_prev_x, door_center_prev_y in door_center_list:
                if abs(door_center_x - door_center_prev_x) < 0.01 and abs(door_center_y - door_center_prev_y) < 0.01:
                    duplicate_door = True
                    break
            
            if duplicate_door:
                continue

            door_center_list.append((door_center_x, door_center_y))
            
            thickness_scale = 0.95
            size_scale = 0.95

            door_width_original = door.width
            door_thickness = wall.thickness * thickness_scale

            delta_s = 0.5 * (1 - size_scale) * door_width_original
            delta_r_min = max(0, ((0.5 * door_thickness) ** 2 - delta_s ** 2) / (2 * delta_s))
            delta_r = delta_r_min * 1.1

            door_size_offset_calculated = (size_scale - 1) * door_width_original
            door_mesh = create_door_mesh(wall, door, size_scale=1.0, thickness_scale=thickness_scale, door_size_offset=door_size_offset_calculated)
            door_frame_mesh = create_door_frame_mesh(wall, door, size_scale=1.0, thickness_scale=1.05, frame_width=0.05)

            # Calculate door position on wall
            start = np.array([wall.start_point.x, wall.start_point.y, 0])
            end = np.array([wall.end_point.x, wall.end_point.y, 0])
            wall_vector = end - start
            wall_vector_norm = wall_vector / np.linalg.norm(wall_vector)
            
            # Position along the wall
            door_center_point = start + wall_vector * door.position_on_wall
            door_start_point = door_center_point - wall_vector_norm * door.width / 2

            door_rotate_axis_point_lower = door_start_point + wall_vector_norm * (delta_s + delta_r)
            door_rotate_axis_point_lower[2] = 0.
            door_rotate_axis_point_upper = door_start_point + wall_vector_norm * (delta_s + delta_r)
            door_rotate_axis_point_upper[2] = door.height

            # print("door_rotate_axis_point_lower: ", door_rotate_axis_point_lower)
            # print("door_rotate_axis_point_upper: ", door_rotate_axis_point_upper)

            # print("wall start: ", wall.start_point)
            # print("wall end: ", wall.end_point)
            # print("wall vector: ", wall_vector)
            # print("wall vector norm: ", wall_vector_norm)
            # print("door center point: ", door_center_point)
            # print("door start point: ", door_start_point)
            # print("door width: ", door.width)


            door_mesh_texture_map_path = f"{layout_save_dir}/{layout.id}/materials/{door.door_material}_texture.png"

            door_mesh_tex_coords_save_path = f"{layout_save_dir}/{layout.id}/materials/{door.door_material}_tex_coords.pkl"
            with open(door_mesh_tex_coords_save_path, "rb") as f:
                door_mesh_tex_coords = pickle.load(f)

            texture_info = {
                "vts": door_mesh_tex_coords["vts"],
                "fts": door_mesh_tex_coords["fts"],
                "texture_map_path": door_mesh_texture_map_path
            }


            mesh_info_dict[f"{door.id}"] = {
                "mesh": door_mesh,
                "static": False,
                "articulation": (door_rotate_axis_point_lower, door_rotate_axis_point_upper),
                "texture": texture_info
            }

            # Add door frame mesh to the dictionary
            # Use door-specific frame texture based on door material
            door_frame_texture_map_path = f"{layout_save_dir}/{layout.id}/materials/{door.door_material}_frame_texture.png"
            door_frame_tex_coords_save_path = f"{layout_save_dir}/{layout.id}/materials/{door.door_material}_frame_tex_coords.pkl"
            
            # Check if door frame texture files exist, if not use door material as fallback
            if not os.path.exists(door_frame_tex_coords_save_path):
                door_frame_texture_map_path = door_mesh_texture_map_path
                door_frame_tex_coords_save_path = door_mesh_tex_coords_save_path
            
            with open(door_frame_tex_coords_save_path, "rb") as f:
                door_frame_tex_coords = pickle.load(f)

            door_frame_texture_info = {
                "vts": door_frame_tex_coords["vts"],
                "fts": door_frame_tex_coords["fts"],
                "texture_map_path": door_frame_texture_map_path
            }

            mesh_info_dict[f"{door.id}_frame"] = {
                "mesh": door_frame_mesh,
                "static": True,  # Door frame is static, doesn't move with door
                "texture": door_frame_texture_info
            }


    return mesh_info_dict
