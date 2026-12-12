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
"""SAGE layout MCP server. Scene augmentation: regenerate a room around objects kept from a base layout.

Shared code and state live in layout_core.py; this file holds what differs."""
import layout_core as core
from layout_core import *  # noqa: F401,F403  (shared code; keeps this module's public names)
from layout_core import mcp


def generate_scene_requirements(input_text: str, required_object_descriptions: str) -> str:
    """
    Generate scene requirements from text description using Claude Sonnet 4.
    """

    print(f"Generating scene requirements for the layout input {input_text}...", file=sys.stderr)

    scene_requirements = ""
    ar_total_iterations = 1
    all_object_proposals = []
    room_size = ""
    room_type = ""
    style = ""
    overall_reasoning = []
    
            
    # Build required objects section if provided
    required_objects_section = ""
    if required_object_descriptions and required_object_descriptions.strip():
        required_objects_section = f"""
REQUIRED OBJECTS (MANDATORY - MUST BE INCLUDED FIRST):
{required_object_descriptions.strip()}

These objects are REQUIRED and must be placed at the TOP of your object proposals with HIGH priority (9-10).
Ensure ALL required objects are included before adding any additional objects.

"""

    prompt = f"""You are an interior design expert. Based on the room description, generate comprehensive scene requirements.

ROOM DESCRIPTION: {input_text}

{required_objects_section}TASK: Generate initial scene requirements following the room description and including:
1. Room size description (e.g., large-sized, medium-sized, compact)
2. Explicit decoration style (should be style similar to modern and bright)
3. Object placement proposals listed by the importance from high to low with at least 20 diverse types of objects covering:
   - **[CRITICAL]** ALL required objects listed above MUST be included FIRST at the top of proposals (if any required objects are specified)
   - After required objects, add:
   - Essential furniture (placed on floor)
   - Background objects (placed on floor or wall)
   - Decorative/functional objects (placed on top of furniture surfaces)
   - Balanced number of object proposals on floor and wall and on top of furniture surfaces.
   - Increase the number of object & number of object proposals according to the room size to make the room more complete, diverse and occupied.
   (e.g. when the room is large sized, you need to propose more objects types and quantity accordingly than normally needed.)
   - Object type proposals should not be odd or unrealistic or uncommon or weird. should be believable, and common daily objects make the room feel lived-in. Rich of daily furniture and objects.
   - Object proposals should include the necessary furniture and setup for the specified function.
   - Object proposals should include all necessary large and small items. Has rich details. Each shelf is full of objects (>5) inside. Each supporter (e.g. table, desk, and shelf) has small objects on it.

Object proposals should add the realism, functionality, completeness and diversity to the room.

OBJECT RESTRICTIONS:
DO NOT propose: doors, windows (does not belong to the objects to be proposed)
Do NOT propose: rugs, mats, carpets, curtains, blankets, ceiling-hanging objects, ceiling objects. (already installed)

Object Quantity Rule:
If need to place multiple objects of the same type, the quantity should be the number of objects to place.
This is critical when you need to place multiple objects of the same type.
E.g. A large-sized room typically needs multiple objects with the same type.
E.g. You may also want to place multiple objects of the same type to add diversity to the room.
For example:
i. if you want to place 12 chairs, the quantity should be 12.
ii. if you want to place 6 tables, the quantity should be 6.

Object Type Rule:
- It should be one single word that best describes the object without underscore and spaces.
- Compound Word is NOT PERMITTED. Only single word that we can find in dictionary is allowed.

Object Placement Rule:
Format: a string of "floor|wall|estimated_object_name".
- "floor": Objects resting on ground (furniture against walls, in corners, beside other floor objects, or on open floor)
- "wall": Objects physically mounted/attached to wall above floor level (paintings, shelves, wall-mounted TVs)
- "estimated_object_name": Objects placed on top of another object's surface (lamp on table, vase on cabinet, book on shelf)
"estimated_object_name" means the object type/name that will support the object to be placed. (e.g., "lamp on table" → placement: "table")

REQUIRED JSON RESPONSE:
```json
{{
    "holistic_reasoning": "Brief reasoning for the scene requirements and design choices",
    "room_type": "room type (e.g., living room, bedroom, office, kitchen, dining room, etc.)",
    "room_size": "size description, expressed in meters (e.g., 3.6m x 4.0m), the size should be reasonable and believable for placing the following objects, ensuring the room won't be too sparse or too crowded.",
    "style": "explicit decoration style (e.g., modern and bright; for common household room, the style should be modern and bright always)",
    "object_proposals_reasoning": {{
        "object_types_reasoning": "Reasoning for the selected object types and their relevance to the room function and style; formatted as a list of object types and their relevance to the room function and style",
        "object_quantity_reasoning": "Analysis of object quantities considering room size, possible object sizes, and balance between sparsity and cluttering. Evaluate whether the proposed quantities would result in an overly sparse or overly cluttered room; formatted as firstly recall the room size you just estimated, and then analyze the possible object sizes (give actual sizes of every proposed object type in meters) and the number of objects to place, and then analyze the balance between sparsity and cluttering, and then propose a list of object quantities and their relevance to the room size and possible object sizes",
        "object_importance_reasoning": "Ranking of objects from high to low importance. This ranking will be used as the sequence for the following object proposals. Explain the priority order based on functional necessity and design impact; formatted as a list of object types and their importance ranking"
    }},
    "object_proposals": [
        {{
            "object_type": "single word object type (one single word that best describes the object without underscore and spaces. compound word not allowed)",
            "object_short_description": "the full name of the object (less than 20 characters. may contain multiple words, e.g. "A wooden office chair", "A glass coffee table", "A ceramic table lamp")",
            "object_placement": "floor|wall|estimated_object_name",
            "object_quantity": number of objects(e.g. 1, 2, 3, 5, 8, 10, etc.),
        }}
    ]
}}
```

[IMPORTANT FOR THE RESPONSE]
- If required objects are specified, they MUST appear FIRST in object_proposals (at the very top)
- After required objects, object_proposals should be sorted by the sequence in object_importance_reasoning, from high to low importance.
- Ensure all required objects (if any) are included before adding additional objects

Generate at least 20 diverse object proposals (including all required objects if specified)."""

    # Call VLM
    try:
        response = call_vlm(
            vlm_type="text",
            max_tokens=20000,
            temperature=0.3,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        
        response_text = response.content[0].text.strip()
        
        # Extract JSON from response
        response_text = extract_json_from_response(response_text)
        if not response_text:
            print(f"⚠️ Warning: Could not extract JSON from response", file=sys.stderr)
            assert False, "Could not extract JSON from response"
        
        # Parse JSON
        result = json.loads(response_text)
        
        # Store reasoning
        if "holistic_reasoning" in result:
            overall_reasoning.append(result["holistic_reasoning"])
        
        room_size = result.get("room_size", "medium-sized")
        room_type = result.get("room_type", "room")
        style = result.get("style", "modern")
        
        # Collect object proposals
        proposals = result.get("object_proposals", [])
        all_object_proposals.extend(proposals)
        
        print(f"{len(proposals)} object proposals generated", file=sys.stderr)
        
    except Exception as e:
        print(f"⚠️ Warning: Failed to generate scene requirements: {e}", file=sys.stderr)
        

    # Transform the collected data into a natural language paragraph
    # Ensure room_type has a fallback value
    if not room_type:
        room_type = core.current_layout.rooms[0].room_type if core.current_layout and core.current_layout.rooms else "room"
    if not room_size:
        room_size = "medium-sized"
    if not style:
        style = "modern"
    
    if not all_object_proposals:
        scene_requirements = f"The scene requires a {room_size} {room_type} with basic furniture and decorations in {style} style."
    else:
        # Group objects by placement type
        floor_objects = [p for p in all_object_proposals if p.get("object_placement") == "floor"]
        wall_objects = [p for p in all_object_proposals if p.get("object_placement") == "wall"]
        ontop_objects = [p for p in all_object_proposals if p.get("object_placement") not in ["floor", "wall"]]
        
        # Construct the comprehensive paragraph with natural language
        scene_requirements = f"The scene requires a {room_size} {room_type} designed in {style} style. "
        
        # Add floor-placed objects with complete details
        if floor_objects:
            scene_requirements += f"The room should include {len(floor_objects)} floor-placed furniture and background objects: "
            for idx, obj in enumerate(floor_objects):
                obj_type = obj.get('object_type', 'object')
                obj_short_description = obj.get('object_short_description', 'object')
                obj_qty = obj.get('object_quantity', 1)
                
                # Format with quantity if > 1
                if obj_qty > 1:
                    obj_desc = f"{obj_qty} {obj_short_description}s"
                else:
                    obj_desc = f"{obj_short_description}"
                
                # Include guidance if available, otherwise use basic description
                scene_requirements += f"{obj_desc} placed on floor"
                
                # Add proper punctuation
                if idx < len(floor_objects) - 1:
                    scene_requirements += "; "
                else:
                    scene_requirements += ". "
        
        # Add wall-mounted objects with complete details
        if wall_objects:
            scene_requirements += f"Wall decorations consist of {len(wall_objects)} items: "
            for idx, obj in enumerate(wall_objects):
                obj_type = obj.get('object_type', 'object')
                obj_short_description = obj.get('object_short_description', 'object')
                obj_qty = obj.get('object_quantity', 1)
                
                if obj_qty > 1:
                    obj_desc = f"{obj_qty} {obj_short_description}s"
                else:
                    obj_desc = f"{obj_short_description}"
                
                scene_requirements += f"{obj_desc} mounted on wall"
                
                if idx < len(wall_objects) - 1:
                    scene_requirements += "; "
                else:
                    scene_requirements += ". "
        
        # Add objects placed on furniture surfaces with complete details
        if ontop_objects:
            scene_requirements += f"Furniture surfaces should be decorated with {len(ontop_objects)} functional and decorative objects: "
            for idx, obj in enumerate(ontop_objects):
                obj_type = obj.get('object_type', 'object')
                obj_short_description = obj.get('object_short_description', 'object')
                obj_qty = obj.get('object_quantity', 1)
                obj_placement = obj.get('object_placement', 'surface')
                
                if obj_qty > 1:
                    obj_desc = f"{obj_qty} {obj_short_description}s"
                else:
                    obj_desc = f"{obj_short_description}"
                
                scene_requirements += f"{obj_desc} placed on {obj_placement}"
                
                if idx < len(ontop_objects) - 1:
                    scene_requirements += "; "
                else:
                    scene_requirements += ". "
        
        # Add furniture surface requirements
        scene_requirements += f"Each furniture surface such as tables, desks, shelves, and cabinets should have at least 2 or more decorative or functional objects placed on top to create a lived-in, realistic environment. "
        
        # Add constraints
        scene_requirements += f"Important constraints: Do not add rugs, mats, carpets, curtains, blankets, ceiling-hanging objects, or ceiling objects to the scene as these are either already installed or restricted. "
        
        # Add minimum required objects count
        scene_requirements += f"The complete scene must contain a minimum of {len(all_object_proposals)} objects total following the placement proposals described above to achieve a complete, diverse, and realistic room environment."
        
        scene_requirements += f"Must ensure that: "
        scene_requirements += f"i. The layout (position, rotation, and size) is believable, and common daily objects make the room feel lived-in. Rich of daily furniture and objects."
        scene_requirements += f"ii. Contains the necessary furniture and setup for the specified function."
        scene_requirements += f"iii. Each objects is in **reasonable size**, neatly placed, objects of the same category are well aglined, relationships are reasonable (e.g., chairs face desks), sufficient space exists for walking, and **orientations must** be correct. "
        scene_requirements += f"iv. All necessary large and small items are present. Has rich details. Each shelf is full of objects (>5) inside. Each supporter (e.g. table, desk, and shelf) has small objects on it. The room feels done."

        scene_requirements += f"Must avoid that: "
        scene_requirements += f"i. Unusual objects or strange placements make the room unrealistic."
        scene_requirements += f"ii. Missing key objects or contains mismatched furniture (e.g., no bed in a bedroom)."
        scene_requirements += f"iii. Floating objects, crowded floor, **abnormal size**, objects with collision, incorrect **orientation**, or large items placed oddly (e.g., sofa not against the wall). Large empty space. Blocker in front of furniture."
        scene_requirements += f"iv. Room is sparse or empty, lacks decor or key elements."

    print(f"✅ Scene requirements generated: {len(scene_requirements)} characters, {len(all_object_proposals)} object proposals", file=sys.stderr)
    return scene_requirements


async def generate_room_layout(input_text: str, required_object_descriptions: str) -> str:
    """

    Start generating room layout with this tool! 
    It can generate a room floor plan with walls, doors, and windows.
    After that, you can start placing objects.
    Generate a complete room layout from text description.
    This combines room structure generation, validation, correction, door/window placement with integrity checks.
    
    Args:
        input_text: Natural language description of the desired room scene, this should be as detailed as possible, 
        including the room size, room type, room style, and all the objects with detailed description to be placed in the room, etc.
        required_object_descriptions: A string that lists all required object descriptions, including the object type, description, quantity, and placement.

    Returns:
        JSON string containing the generated layout information and the scene object proposals
    """
    
    try:
        scene_requirements = generate_scene_requirements(input_text, required_object_descriptions)
        input_text = f"{input_text}; {scene_requirements[:scene_requirements.find('style.')+len('style.')]}"
        processing_text = input_text

        # Stage 1: Generate room structure
        room_structure_result = await generate_room_structure(processing_text)
        room_structure_data = json.loads(room_structure_result)
        
        if not room_structure_data.get("success"):
            return room_structure_result  # Return the error from room structure generation
        
        # Stage 2: Validate room structure
        # validation_result_raw = await validate_current_layout()
        # validation_data = json.loads(validation_result_raw)
        
        # Stage 3.5: Select materials for every room
        print("🏗️ Stage 3.5: Selecting materials for floors and walls...", file=sys.stderr)
        try:
            core.current_layout = await select_materials_for_rooms(core.current_layout)
            print(f"✅ Materials selected for {len(core.current_layout.rooms)} rooms", file=sys.stderr)
        except Exception as e:
            print(f"⚠️ Material selection failed: {e}. Using default materials.", file=sys.stderr)
        
        # Pre-Stage 4 Check: Remove any existing doors/windows from room structure
        doors_windows_removed = []
        for room in core.current_layout.rooms:
            if room.doors or room.windows:
                doors_windows_removed.append({
                    "room": room.room_type,
                    "doors_removed": len(room.doors),
                    "windows_removed": len(room.windows)
                })
                # Clear doors and windows
                room.doors = []
                room.windows = []
        
        # Stage 4: Add doors and windows

        # save a copy of the current layout
        current_layout_copy = copy.deepcopy(core.current_layout)

        total_attempts = 0

        while True:

            core.current_layout = copy.deepcopy(current_layout_copy)

            print("🏗️ Stage 4: Adding doors and windows...", file=sys.stderr)
            doors_windows_result = await add_doors_windows()
            doors_windows_data = json.loads(doors_windows_result)
            
            # Extract debug information from doors/windows stage
            doors_windows_debug_info = doors_windows_data.get("debug_info", {})
            
            if not doors_windows_data.get("success"):
                return doors_windows_result  # Return the error from doors/windows addition
            
            # Post-Stage 4 Check: Verify door/window integrity
            # Convert current layout to room data format for integrity check
            print("🔍 Post-Stage 4 Check: Verifying door/window integrity...", file=sys.stderr)
            rooms_data_for_check = []
            for room in core.current_layout.rooms:
                room_data = {
                    "room_type": room.room_type,
                    "position": {
                        "x": room.position.x,
                        "y": room.position.y,
                        "z": room.position.z
                    },
                    "dimensions": {
                        "width": room.dimensions.width,
                        "length": room.dimensions.length,
                        "height": room.dimensions.height
                    },
                    "doors": [],
                    "windows": []
                }
                
                # Include door data
                for door in room.doors:
                    door_data = {
                        "width": door.width,
                        "height": door.height,
                        "position_on_wall": door.position_on_wall,
                        "wall_side": extract_wall_side_from_id(door.wall_id),
                        "door_type": door.door_type
                    }
                    room_data["doors"].append(door_data)
                
                # Include window data
                for window in room.windows:
                    window_data = {
                        "width": window.width,
                        "height": window.height,
                        "position_on_wall": window.position_on_wall,
                        "wall_side": extract_wall_side_from_id(window.wall_id),
                        "sill_height": window.sill_height,
                        "window_type": window.window_type
                    }
                    room_data["windows"].append(window_data)
                
                rooms_data_for_check.append(room_data)
            
            # Check door/window integrity
            print("🔍 Post-Stage 4 Check: Checking door/window integrity...", file=sys.stderr)
            door_window_integrity = check_door_window_integrity(rooms_data_for_check)


            if door_window_integrity["valid"]:
                break

            print(f"Door/window integrity issues found: {door_window_integrity['total_issues']} issues. Attempting regeneration...", file=sys.stderr)
            print("Debug info ofdoor_window_integrity: ", door_window_integrity, file=sys.stderr)

            total_attempts += 1
            if total_attempts > 3:
                return json.dumps({
                    "success": False,
                    "error": "Failed to add doors and windows after 3 attempts",
                    "suggestions": "Please try to regenerate the layout with a different description using 'clear_layout()' and 'generate_room_layout()'",
                })

        # TODO save layout
        output_path = os.path.join(RESULTS_DIR, core.current_layout.id)
        os.makedirs(output_path, exist_ok=True)
        export_layout_to_json(core.current_layout, os.path.join(output_path, f"{core.current_layout.id}.json"))
        
        # record the number of calls for each room
        for room in core.current_layout.rooms:
            room_num_calls[room.id] = 0
        
        core.policy_analysis["scene_requirements"] = scene_requirements
        core.current_layout.policy_analysis = core.policy_analysis
        
        # Prepare final summary
        summary = {
            "success": True,
            "layout_id": core.current_layout.id,
            "num_rooms": len(core.current_layout.rooms),
            "layout_type": "single_room" if len(core.current_layout.rooms) == 1 else "multi_room",
            "total_area": core.current_layout.total_area,
            "rooms": [
                {
                    "id": room.id, 
                    "type": room.room_type, 
                    "area": room.dimensions.width * room.dimensions.length,
                    "dimensions": f"{room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m",
                    # "doors": len(room.doors),
                    # "windows": len(room.windows),
                    # "floor_material": room.floor_material,
                    # "wall_material": room.walls[0].material if room.walls else "drywall"
                } for room in core.current_layout.rooms
            ],
            "scene_recommendations": core.policy_analysis["scene_requirements"],
        }
        
        return json.dumps(summary, indent=2)
        
    except Exception as e:
        return json.dumps({
            "success": False, 
            "error": f"Enhanced staged layout generation failed: {str(e)}"
        })


async def place_objects_in_room(ctx: Context, room_id: str = "", placement_conditions: str = "", pre_generated_object_info_dict_path: Optional[str] = None):
    """
    OPERATION MODES:
    1. ADD MODE: Add multiple new objects while keeping existing ones
       - Triggered by: "add furniture", "place additional items", "include more objects"
       - Combines existing objects with new recommendations
    
    2. REMOVE MODE: Remove specific objects from the room
       - Triggered by: "remove the sofa", "delete old furniture", "get rid of clutter"
       - Uses AI analysis to identify which objects to remove based on conditions
       - If there is an object id, then you could use the object id to remove the object
    
    3. REPLACE MODE: Replace all objects with a completely new furniture set
       - Triggered by: "design the room", "furnish with modern style", general room descriptions
       - Clears existing objects and places an entirely new set

    WHEN NOT TO USE:
    - Adding/moving just one specific object (use add_one_object_with_condition_in_room)
    - Moving existing objects (use move_one_object_with_condition_in_room)
    - Precise single-object placement requirements
    - wanted to reorganize the existing furniture, not replace it with completely new items

    After the operation, it uses semantic and physics critic to analyze the room design quality and get improvement suggestions.
    
    Args:
        room_id: The ID of the room to furnish/modify
        placement_conditions: Text describing the operation and requirements:
                             
        ADD EXAMPLES:
        - "add essential furniture for a teenager"
        - "place additional seating and storage"
        - "include modern workspace items"
        Usage Guidelines:
        1. [Important]: Please include the object type, quantity, location (i. placed on floor, wall, or other object; ii. other relative relationship between the objects)
        Preferred relative relationship with other objects: near/far, in front/side/left/right/around, center aligned, face to/face same as, on top of, above. (other relationships are hard to parse in the tool)
        2. [Important]: Please include the object shape, size, color, material, style, finish, etc. in the description if applicable.
        3. [Important]: When adding multiple objects, please briefly mention the spatial relative relationship between the objects in the description.
        4. [Important]: When refer to existing objects, mention exact object id if applicable. e.g. "add lamp on table_001", "add sofa on the floor near the couch_002", etc.

        REMOVE EXAMPLES: 
        - "remove all the old furniture"
        - "delete the sofa and coffee table"
        - "get rid of clutter and unnecessary items"
        
        REPLACE EXAMPLES:
        - "design a modern minimalist bedroom"
        - "furnish as a cozy living room"
        - "create a professional home office"
        - "budget-friendly student apartment setup"

        pre_generated_object_info_dict_path: The path to the dictionary of pre-generated object information.
        default value is None, which means no pre-generated objects are provided.

        It is only used when you are given the pre-generated object information dictionary path in advance by the user.
        It will add the pre-generated objects to the room and keep the existing objects.
        Warning: Only set this input parameter when you are given pre-generated objects to place, specified by the json file in the pre_generated_object_info_dict_path input parameter.

        
    Returns:
        JSON string containing:
        - List of objects placed/removed/replaced
        - Operation type performed (add/remove/replace)
        - Summary of changes made to the room
        - Details about object selection and placement reasoning
    """
    
    print(f"🔧 Starting place_objects_in_room for room: {room_id}", file=sys.stderr)
    print(f"📝 Placement conditions: {placement_conditions}", file=sys.stderr)
    
    if core.current_layout is None:
        print("❌ No layout found - layout generation required", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": "No layout has been generated yet. Use 'generate_room_layout()' first."
        })
    
    if not room_id:
        print("❌ Room ID parameter missing", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": "room_id parameter is required"
        })
    
    # Find the room in the current layout
    print(f"🔍 Finding room in the current layout: {room_id}", file=sys.stderr)
    room = next((r for r in core.current_layout.rooms if r.id == room_id), None)
    if room is None:
        available_rooms = [{"id": r.id, "type": r.room_type} for r in core.current_layout.rooms]
        print(f"❌ Room {room_id} not found. Available rooms: {[r['id'] for r in available_rooms]}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Room with ID '{room_id}' not found",
            "available_rooms": available_rooms
        })

    # Load objects to place
    converted_objects = []  # Initialize to ensure it's always defined
    objects_to_place_list = []
    object_id_mapping = {}  # Map old IDs to new IDs for relationships
    if pre_generated_object_info_dict_path is not None:
        try:
            with open(pre_generated_object_info_dict_path, "r") as f:
                objects_to_place_dict = json.load(f)
            layout_id_to_loaded = objects_to_place_dict["id"]
            original_layout_dir = os.path.join(RESULTS_DIR, layout_id_to_loaded)
            usage_log_dir = os.path.join(original_layout_dir, "selected_objects_usage_log")
            record_file_path = os.path.join(usage_log_dir, f"{core.current_layout.id}.json")

            if not os.path.exists(record_file_path):
            
                objects_to_place_list = objects_to_place_dict["selected_objects"]
                print(f"✅ Loaded {len(objects_to_place_list)} objects to place", file=sys.stderr)

                # log the usage to original layout dir
                os.makedirs(usage_log_dir, exist_ok=True)
                with open(record_file_path, "w") as f:
                    json.dump({
                        "timestamp": str(datetime.now().strftime('%Y%m%d_%H%M%S')),
                        "layout_id": core.current_layout.id,
                        "objects_to_place_list": objects_to_place_list
                    }, f, indent=4)

            else:

                objects_to_place_list = []
        except Exception as e:
            print(f"❌ Failed to load objects_to_place_dict from {pre_generated_object_info_dict_path}: {str(e)}", file=sys.stderr)
            return json.dumps({
                "success": False,
                "error": f"Failed to load objects_to_place_dict from {pre_generated_object_info_dict_path}: {str(e)}"
            })
    
    # Convert JSON objects to Object instances with new IDs
    pre_generated_objects_prompt = ""
    if len(objects_to_place_list) > 0:
        converted_objects = []
        object_id_mapping = {}  # Map old IDs to new IDs for relationships
        updated_place_id_object_ids = []
        
        for obj_data in objects_to_place_list:
            # Generate new unique object ID
            new_object_id = f"{room.id}_{obj_data['type']}_{str(uuid.uuid4())[:8]}"
            object_id_mapping[obj_data['id']] = new_object_id
            
            # Create Object instance
            obj = Object(
                id=new_object_id,
                room_id=room.id,  # Update to current room
                type=obj_data['type'],
                description=obj_data['description'],
                position=Point3D(
                    x=0.0,
                    y=0.0, 
                    z=0.0
                ),
                rotation=Euler(
                    x=0.0,
                    y=0.0,
                    z=0.0
                ),
                dimensions=Dimensions(
                    width=obj_data['dimensions']['width'],
                    length=obj_data['dimensions']['length'],
                    height=obj_data['dimensions']['height']
                ),
                source=obj_data['source'],
                source_id=obj_data['source_id'],
                place_id=obj_data['place_id'],  # Will update this based on Claude's guidance
                place_guidance=obj_data['place_guidance'],
                mass=obj_data['mass']
            )
            
            converted_objects.append(obj)

            # copy the object mesh into the current layout
            old_object_mesh_path_glob = os.path.join(RESULTS_DIR, layout_id_to_loaded, obj_data['source'], f"*{obj_data['source_id']}*")
            new_object_mesh_dir = os.path.join(RESULTS_DIR, core.current_layout.id, obj_data['source'])
            os.makedirs(new_object_mesh_dir, exist_ok=True)
            for old_object_mesh_path in glob.glob(old_object_mesh_path_glob):
                shutil.copy(old_object_mesh_path, new_object_mesh_dir)
        
        print(f"✅ Converted {len(converted_objects)} objects to Object instances", file=sys.stderr)

        # update the object_id_mapping to record_file_path
        with open(record_file_path, "r") as f:
            record_data = json.load(f)
            record_data["object_id_mapping"] = object_id_mapping
        with open(record_file_path, "w") as f:
            json.dump(record_data, f, indent=4)
        
        # Update place_id relationships using the new object ID mapping
        for obj in converted_objects:
            if obj.place_id in object_id_mapping:
                obj.place_id = object_id_mapping[obj.place_id]
                print(f"🔗 Updated place_id for {obj.type} ({obj.id}) to reference {obj.place_id}", file=sys.stderr)
                updated_place_id_object_ids.append(obj.id)
            elif obj.place_id in ["floor", "wall"]:
                updated_place_id_object_ids.append(obj.id)

        # Create pre_generated_objects_prompt to inform LLM about existing pregenerated objects
        pre_generated_objects_prompt = f"""
[IMPORTANT] [OBJECT EXCLUDED RULES]:
In the above recommendation object list, you should not recommend the objects that in this following pregenerated object list:
PREGENERATED OBJECTS ALREADY INCLUDED (DO NOT RECOMMEND THESE AGAIN):
The following objects have already been prepared for placement in the room:
{chr(10).join([f"  - {obj.type}: {obj.description} ({obj.dimensions.width:.1f}×{obj.dimensions.length:.1f}×{obj.dimensions.height:.1f}m)" for obj in converted_objects])}

IMPORTANT: Do NOT recommend any of the above object types again. Only recommend NEW objects that are mentioned in the placement conditions but NOT in the pregenerated list above.
"""
        print(f"📋 Created prompt for {len(converted_objects)} pregenerated objects to avoid duplicate recommendations", file=sys.stderr)
    
    # Prepare room info before the try block so it's available for both pregenerated object placement and new object recommendation
    room_info = {
        "room_type": room.room_type,
        "dimensions": {
            "width": room.dimensions.width,
            "length": room.dimensions.length,
            "height": room.dimensions.height
        },
        "area": room.dimensions.width * room.dimensions.length,
        "doors": [
            {
                "position_on_wall": door.position_on_wall,
                "width": door.width,
                "height": door.height,
                "wall_side": extract_wall_side_from_id(door.wall_id),
                "door_type": door.door_type,
                "opens_inward": door.opens_inward
            } for door in room.doors
        ],
        "windows": [
            {
                "position_on_wall": window.position_on_wall,
                "width": window.width,
                "height": window.height,
                "wall_side": extract_wall_side_from_id(window.wall_id),
                "sill_height": window.sill_height,
                "window_type": window.window_type
            } for window in room.windows
        ],
        "existing_objects": [
            {
                "id": obj.id,
                "type": obj.type,
                "position": {
                    "x": obj.position.x,
                    "y": obj.position.y,
                    "z": obj.position.z
                },
                "dimensions": {
                    "width": obj.dimensions.width,
                    "length": obj.dimensions.length,
                    "height": obj.dimensions.height
                }
            } for obj in room.objects
        ],
        "floor_material": room.floor_material,
        "ceiling_height": room.ceiling_height
    }
    
    # Update place_id for pregenerated objects based on placement conditions
    if len(objects_to_place_list) > 0 and placement_conditions and placement_conditions.strip():
        print(f"🔍 Analyzing placement locations for {len(converted_objects)} pregenerated objects...", file=sys.stderr)
        
        # Prepare room info with pregenerated objects
        room_info["objects_to_place"] = [
            {
                "id": obj.id,
                "type": obj.type,
                "description": obj.description,
                "dimensions": {
                    "width": obj.dimensions.width,
                    "length": obj.dimensions.length,
                    "height": obj.dimensions.height
                },
                "current_place_id": obj.place_id
            } for obj in converted_objects if obj.id not in updated_place_id_object_ids
        ]
        
        # Create prompt for Claude to analyze placement locations
        placement_update_prompt = f"""Based on these placement conditions:

{placement_conditions.strip()}

Analyze and suggest placement locations for pregenerated objects in {room.room_type} ({room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m × {room.dimensions.height:.1f}m)

Room Context:
- Existing Objects: {chr(10).join([f"  {i+1}. {obj['type']} (ID: {obj['id']}) - {obj['dimensions']['width']:.1f}×{obj['dimensions']['length']:.1f}×{obj['dimensions']['height']:.1f}m at ({obj['position']['x']:.1f},{obj['position']['y']:.1f},{obj['position']['z']:.1f})" for i, obj in enumerate(room_info['existing_objects'])]) if room.objects else "None"}

Objects to Place:
{chr(10).join([f"  {i+1}. {obj['type']} (ID: {obj['id']}) - {obj['description']} - {obj['dimensions']['width']:.1f}×{obj['dimensions']['length']:.1f}×{obj['dimensions']['height']:.1f}m - Currently set to place on: {obj['current_place_id']}" for i, obj in enumerate(room_info['objects_to_place'])])}

PLACEMENT TARGET RULES:
- "floor": placing on the ground/floor (includes against walls, in corners, or anywhere on floor surface)
- "wall": ONLY for objects that are attached/mounted directly on the wall (like wall shelves, paintings, wall-mounted TVs)
- "object_id": placing onto/on top of a specific existing object (use exact object ID)

TASK: For each object to place, determine the best placement location based on the conditions.

CRITICAL RULES:
1. STRICTLY use ONLY the object IDs listed in the "Objects to Place" section above. NO other objects are allowed in placement_updates.
2. DO NOT modify or change the object IDs from the "Objects to Place" list - use them EXACTLY as provided.

Return JSON with format:
```json
{{
    "placement_updates": [
        {{
            "object_id": "exact_object_id_to_place",
            "new_place_id": "floor|wall|existing_object_id",
            "reasoning": "Why this placement location is best for the given conditions"
        }}
    ]
}}
```

Focus on following the placement conditions while ensuring logical placement."""

        # Call Claude API to get placement updates
        try:
            response = call_vlm(
                vlm_type="text",
                max_tokens=4000,
                temperature=0.1,
                messages=[
                    {
                        "role": "user",
                        "content": placement_update_prompt
                    }
                ]
            )
            
            response_text = response.content[0].text.strip()
            print(f"✅ Claude API response for placement updates received ({len(response_text)} characters)", file=sys.stderr)
            
            # Parse Claude's response
            try:
                response_text = extract_json_from_response(response_text)
                if not response_text:
                    raise ValueError("Could not extract JSON content from Claude response")
                
                claude_guidance = json.loads(response_text)
                
                # Update place_id for objects based on Claude's guidance
                if "placement_updates" in claude_guidance:
                    for update in claude_guidance["placement_updates"]:
                        obj_id = update.get("object_id")
                        new_place_id = update.get("new_place_id")
                        reasoning = update.get("reasoning", "")
                        
                        # Find the object and update its place_id
                        for obj in converted_objects:
                            if obj.id == obj_id:
                                old_place_id = obj.place_id
                                obj.place_id = new_place_id
                                print(f"🔄 Updated place_id for {obj.type} ({obj.id}): {old_place_id} → {new_place_id}", file=sys.stderr)
                                print(f"   Reasoning: {reasoning}", file=sys.stderr)
                                break
                    
                    print(f"✅ Updated placement locations for {len(claude_guidance['placement_updates'])} pregenerated objects", file=sys.stderr)
                else:
                    print("⚠️ No placement_updates found in Claude's response", file=sys.stderr)
                    
            except (json.JSONDecodeError, ValueError) as e:
                print(f"⚠️ Failed to parse placement update response: {str(e)}", file=sys.stderr)
                print("   Keeping original place_id values for pregenerated objects", file=sys.stderr)
                
        except Exception as e:
            print(f"⚠️ Failed to get placement updates from Claude: {str(e)}", file=sys.stderr)
            print("   Keeping original place_id values for pregenerated objects", file=sys.stderr)
        
    try:
        print(f"✅ Room found: {room.room_type} with {len(room.objects)} existing objects", file=sys.stderr)
        
        # Check if API key is available
        print("🔑 API key validated - preparing room information for Claude", file=sys.stderr)
        
        # Analyze placement conditions to determine operation type (add/remove/replace)
        print("🔍 Analyzing placement conditions to determine operation type...", file=sys.stderr)
        operation_analysis = await analyze_placement_operation(room, placement_conditions)
        print(f"📊 Operation analysis complete - Type: {operation_analysis['operation_type']}", file=sys.stderr)
        
        # Skip Claude API call for removal operations since no objects need to be recommended
        if operation_analysis["operation_type"] == "remove":
            print("🗑️ Skipping Claude API call for removal operation - no object recommendations needed", file=sys.stderr)
            claude_recommendations = {}
        else:
            # Create prompt for Claude
            prompt = f""" Based ONLY on these conditions:

{placement_conditions.strip()}

Place objects based on the conditions for {room.room_type} ({room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m × {room.dimensions.height:.1f}m)

Room Context:
- Existing Objects: {chr(10).join([f"  {i+1}. {obj['type']} (ID: {obj['id']}) - {obj['dimensions']['width']:.1f}×{obj['dimensions']['length']:.1f}×{obj['dimensions']['height']:.1f}m at ({obj['position']['x']:.1f},{obj['position']['y']:.1f},{obj['position']['z']:.1f})" for i, obj in enumerate(room_info['existing_objects'])]) if room.objects else "None"}
- Doors/Windows: {len(room.doors)} doors, {len(room.windows)} windows

CRITICAL: Only recommend objects mentioned in the conditions above. Do NOT add extra objects that are not mentioned in the conditions.

PLACEMENT TARGET RULES:
- "floor": placing on the ground/floor (includes against walls, in corners, or anywhere on floor surface)
- "wall": ONLY for objects that are attached/mounted directly on the wall, above the floor (like wall shelves, paintings, wall-mounted TVs, all above the floor)
- "object_id": placing onto/on top of a specific existing object

EXAMPLES:
- "add table against the wall" → "floor" (table sits on floor, positioned near wall)
- "add sofa to corner" → "floor" (sofa sits on floor in corner)
- "add chair next to / beside / left of / right of / in front of / other positions near the table" → "floor" (chair sits on floor next to table)
- "add picture on wall" → "wall" (picture is mounted on wall and above the floor)
- "add lamp on table" → use table's object_id (lamp goes on top of table)
- "add picture on wall region that on top of the bed" → "wall" (picture is mounted on wall region that on top of the bed, and above the floor)

Note: You need to ensure that the placement location is reasonable and logical. e.g. chair is not placed on top of the table, but next to the table **on floor**.

OBJECT RESTRICTIONS:
DO NOT recommend: rugs, mats, carpets (or other floor coverings), windows, doors, curtains, hanging-on-ceiling objects (like hanging top lights), ceiling objects (already installed)

Object Name Rule:
- It should be one single word that best describes the object without underscore and spaces.
- Compound Word is NOT PERMITTED. Only single word that we can find in dictionary is allowed.

Object Description Rule:
- Start with the full name of the object (e.g. "A wooden office chair", "A glass coffee table", "A ceramic table lamp")
- Focus on the physical characteristics of the object, including object shape 
(important since it will be used to generate the 3D model, so please include the shape of the object in the description clearly, 
e.g. rectangular, square, circular, oval, triangular, cubic, cylindrical, spherical, conical, curved, angular, straight-edged,
and elongated, oblong, squat, slender, chunky, low-slung, compact, sprawling, towering, leggy, bulky, streamlined, narrow, wide, deep, shallow, stocky, lanky, flat, oversized), 
color, finish, style, material, etc.
- If you are describing a wall mounted **thin** object including but not limited to paintings, posters, tv screens, clocks, mirrors, artworks, etc., you must add adjective "single piece of", "thin" and "upright" in the description.
e.g. "A single piece of thin and upright painting with ...", "A single piece of thin and upright tv screen with ...", "A single piece of thin and upright clock with ...", etc.
- Use your imagination to come up with at least one unique physical feature of the object. This should distinguish the object from other object with the same type.
- Do not include the size of the object in the description. e.g. width is xx cm, height is xx cm, etc. are all not allowed in object description.
- Do not include the usage of the object in the description, including what is it for, where to place the object, etc.
The presence of other object names in the description would lead to the failure of 3D model generation. 
(e.g. if you describe a "cushion" on the sofa, you can't say "cushion on the sofa", or "cushion colored with sofa's color", etc. in the description. Focus only on the object itself and its physical characteristics.)

Object Size Rule:
You need to specify the size of the object in a list of three numbers, 
sequence as length, width, height, in the format of [length_cm, width_cm, height_cm].
You should consider the object size relative to the room size and the existing objects in the room.
E.g. if the object is surrounded by a lot of objects, maybe the size should be larger than normal accordingly.

Object Quantity Rule:
If need to place multiple objects, the quantity should be the number of objects to place.

Object Variance Type Rule:
if object quantity is larger than 1, you need to specify the variance type.
- "same": multiple objects share the **same** geometric shape and size and **the same** texture, color, style, material, etc.
This usually happens in the design of large and repetitive and symmetric objects like restaurant tables, chairs, and office tables, etc.
- "varied": For the remaining situations, the objects have **different** geometric shapes and sizes, and **different** texture, color, style, material, etc.
This usually happens in the design of other diverse objects like decorative objects, paintings, plants, vases, small objects including but not limited to books, cups, plates, etc.

For example:
i. if you want to place 6 same size chairs, the quantity should be 6 and the variance type should be "same".
ii. if you want to place 6 different chairs, the quantity should be 6 and the variance type should be "varied".

Object Location Rule:
The object location can be one of the following:
- "floor": placing on the ground/floor (includes against walls, in corners, beside / next to other floor objects, or anywhere on floor surface)
- "wall": ONLY for objects that are attached/mounted directly on the wall, and above the floor (like wall shelves, paintings, wall-mounted TVs, all above the floor)
- "object_id": placing **only onto/on top of** a specific existing object (the object_id is the id of the existing object in the room) (if it's not on top of, you can't use this location)
- "estimated_object_name": placing **only onto/on top of** some specific object without knowing the exact object id, you can use an estimated the object name here (e.g. table, sofa, bed, etc.). (only used when placing onto/on top of the estimated object name, if it's not onto/on top of, but next to or near or etc., you can only use floor or wall, can't use this location either)
Don't use "floor" or "wall" as fallback, This is not accurate and not allowed.

Object Place Guidance Rule:
You need to ensure:
- Each objects is neatly placed, 
- Objects of the same category are well aglined.
- Relationships are reasonable (e.g., chairs face desks)
- Sufficient space exists for walking when considering object placement on floor.
- Orientations must be correct. 

Return JSON with format:
```json
{{
    "objectname (one single word that best describes the object without underscore and spaces. compound word not allowed)": {{
        "description": "Start with the full name of the object (may contain multiple words, e.g. "A wooden office chair", "A glass coffee table", "A ceramic table lamp"), then the physical characteristics of the objectname (e.g. including shape, size, color, material, etc.)",
        "location": "floor|wall|existing_object_id|estimated_object_name", 
        "size": [length_cm, width_cm, height_cm],
        "quantity": number,
        "variance_type": "same|varied",
        "place_guidance": "Placement instructions"
    }}
}}
```

{pre_generated_objects_prompt}

"""
            
            # Initialize Claude client and make API call
            print("🤖 Calling Claude API for object recommendations...", file=sys.stderr)
            
            response = call_vlm(
                vlm_type="text",
                max_tokens=8000,
                temperature=0.1,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            response_text = response.content[0].text.strip()
            await ctx.info(f"✅ Claude API response received ({len(response_text)} characters)")
            
            # Handle markdown code blocks if present
            response_text = extract_json_from_response(response_text)
            if not response_text:
                raise ValueError("Could not extract JSON content from Claude response")
                
            
            # Try to parse the response as JSON dictionary
            try:
                claude_recommendations = json.loads(response_text)
                # Ensure it's a dictionary
                if not isinstance(claude_recommendations, dict):
                    claude_recommendations = {}
                else:
                    # Validate and clean the dictionary structure
                    validated_recommendations = {}
                    for object_name, object_data in claude_recommendations.items():
                        if isinstance(object_data, dict):
                            quantity = int(object_data.get("quantity", 1))
                            variance_type = str(object_data.get("variance_type", "same")).lower()

                            # Validate variance_type
                            if variance_type not in ["same", "varied"]:
                                variance_type = "varied"

                            # Validate quantity (positive integer)
                            if quantity < 1:
                                quantity = 1

                            # Validate location field
                            location = str(object_data.get("location", "floor")).lower()
                            if location not in ["floor", "wall"]:
                                # Check if it's a valid existing object ID
                                existing_object_ids = [obj.id for obj in room.objects]
                                if location not in existing_object_ids:
                                    # Invalid location, use invalid
                                    location = "invalid"
                                # If it's a valid object ID, keep it as is

                            if quantity > 1 and variance_type == "varied":
                                for object_cnt_i in range(quantity):
                                    # Validate required fields and provide defaults
                                    validated_object = {
                                        "description": str(object_data.get("description", f"A {object_name} for the room")),
                                        "location": location,
                                        "size": object_data.get("size", [100, 50, 75]),  # default size in cm
                                        "quantity": 1,
                                        "variance_type": "same",
                                        "place_guidance": str(object_data.get("place_guidance", f"Standard placement for {object_name}"))
                                    }
                                    
                                    validated_recommendations[str(object_name).lower().replace(" ", "_")+f"_{object_cnt_i+1}"] = validated_object
                            else:
                                validated_object = {
                                    "description": str(object_data.get("description", f"A {object_name} for the room")),
                                    "location": location,
                                    "size": object_data.get("size", [100, 50, 75]),  # default size in cm
                                    "quantity": quantity,
                                    "variance_type": "same",
                                    "place_guidance": str(object_data.get("place_guidance", f"Standard placement for {object_name}"))
                                }
                                
                                validated_recommendations[str(object_name).lower().replace(" ", "_")] = validated_object
                        else:
                            # If object_data is not a dict, create a default structure
                            continue
                    
                    claude_recommendations = validated_recommendations

            except json.JSONDecodeError as e:
                # If JSON parsing failed, return error 
                return json.dumps({
                    "success": False,
                    "error": f"Could not parse JSON content from Claude response: {str(e)}",
                    "room_id": room_id
                })

            except json.JSONDecodeError as e:
                # If JSON parsing failed, return error 
                return json.dumps({
                    "success": False,
                    "error": f"Could not parse JSON content from Claude response: {str(e)}",
                    "room_id": room_id
                })

        # Operation analysis was already completed earlier in the function
        
        # Initialize variables for tracking operations
        selected_objects = []
        updated_recommendation_list = []
        removal_result = None
        
        # Handle different operation types
        if operation_analysis["operation_type"] == "remove":
            print("🗑️ Executing REMOVE operation...", file=sys.stderr)
            # Remove objects from the room
            removal_result = await handle_object_removal(room, core.current_layout, operation_analysis)
            print(f"✅ Remove operation complete - {len(removal_result['removed_objects'])} objects removed", file=sys.stderr)
            # Update the room object in current_layout
            for layout_room in core.current_layout.rooms:
                if layout_room.id == room.id:
                    layout_room.objects = removal_result["remaining_objects"]
                    break
            room.objects = removal_result["remaining_objects"]
            # For remove-only operations, remaining objects plus pregenerated objects are what we need to place
            all_objects_to_place = room.objects.copy() + converted_objects
            if len(converted_objects) > 0:
                print(f"📦 Including {len(converted_objects)} pregenerated objects in placement after removal", file=sys.stderr)
        
        # For add and replace operations, select new objects
        if operation_analysis["operation_type"] in ["add", "replace"]:
            print(f"🔧 Executing {operation_analysis['operation_type'].upper()} operation...", file=sys.stderr)
            # Determine which objects to keep (for add operations)
            objects_to_keep = []
            if operation_analysis["operation_type"] == "add":
                objects_to_keep = room.objects.copy()
                print(f"📦 ADD mode - keeping {len(objects_to_keep)} existing objects", file=sys.stderr)
            
            # Select new objects from recommendations
            print("🎯 Selecting new objects from Claude recommendations...", file=sys.stderr)

            # Limit the number of keys in claude_recommendations up to 5
            # if len(claude_recommendations) > 15:
            #     claude_recommendations = {k: v for k, v in claude_recommendations.items() if k in list(claude_recommendations.keys())[:15]}
            
            # print(f"claude_recommendations: {claude_recommendations}", file=sys.stderr)
            selected_objects, updated_recommendation_list = select_objects(claude_recommendations, room, room.objects, core.current_layout)
            print(f"✅ Object selection complete - {len(selected_objects)} new objects selected", file=sys.stderr)

            # Combine with existing objects and pregenerated objects for add operations
            all_objects_to_place = objects_to_keep + converted_objects + selected_objects
            if len(converted_objects) > 0:
                print(f"📦 Including {len(converted_objects)} pregenerated objects in placement", file=sys.stderr)
        elif operation_analysis["operation_type"] == "remove" and not room.objects:
            # If all objects were removed, no objects to place
            all_objects_to_place = []
            # Still include pregenerated objects if any
            if len(converted_objects) > 0:
                all_objects_to_place = converted_objects
                print(f"📦 Including {len(converted_objects)} pregenerated objects in placement after removal", file=sys.stderr)

        # Calculate summary statistics
        total_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list)
        floor_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list if obj_data["location"] == "floor")
        wall_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list if obj_data["location"] == "wall")
        existing_object_ids = [obj.id for obj in room.objects]
        on_object_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list if obj_data["location"] in existing_object_ids)
        
        print(f"existing_object_ids before placement: {existing_object_ids}", file=sys.stderr)

        # Place all objects (existing + new) using the DFS solver
        if all_objects_to_place:
            print(f"🎯 Placing {len(all_objects_to_place)} objects using DFS solver...", file=sys.stderr)
            print(f"all_objects_to_place: ", all_objects_to_place, file=sys.stderr)
            placed_objects, core.current_layout, claude_placement_interactions = place_objects(all_objects_to_place, room, core.current_layout)
            print(f"✅ Object placement complete - {len(placed_objects)} objects successfully placed", file=sys.stderr)
        else:
            print("⚠️ No objects to place", file=sys.stderr)
            placed_objects = []
            claude_placement_interactions = {"no_objects_to_place": True}

        # Update final object counts after all operations
        final_room_objects = []
        for layout_room in core.current_layout.rooms:
            if layout_room.id == room.id:
                final_room_objects = layout_room.objects
                break
        
        print(f"💾 Saving updated layout with {len(final_room_objects)} objects in room", file=sys.stderr)
        
        # Ensure output directory exists
        output_path = Path(RESULTS_DIR) / f"{core.current_layout.id}"
        os.makedirs(str(output_path), exist_ok=True)
        export_layout_to_json(core.current_layout, output_path / f"{core.current_layout.id}.json")

        # Prepare final response
        final_floor_objects = [obj for obj in final_room_objects if obj.place_id == 'floor']
        floor_area_occupied = sum(obj.dimensions.width * obj.dimensions.length for obj in final_floor_objects)
        floor_occupied_ratio = floor_area_occupied / (room.dimensions.width * room.dimensions.length)
        room_num_calls[room_id] += 1
        result = {
            "success": True,
            "room_id": room_id,
            # "occupied_area_ratio": f"The floor of the room is occupied by {len(final_floor_objects)} objects, which takes up {floor_occupied_ratio:.1%} of the floor area." + \
            #     f"Keep adding objects (**especially objects placed on floor**) if the ratio is less than {occupancy_ratio}%." if floor_occupied_ratio < occupancy_ratio / 100 else "Please focus more on adding decorated or functional objects on top of floor/wall objects and furniture now instead of adding more floor objects.",
            # "scene_recommendations": policy_analysis["scene_requirements"],
        }

        if "placed_objects" in claude_placement_interactions:
            result["placed_objects"] = get_object_description_list(claude_placement_interactions["placed_objects"])

        if "failed_to_be_placed_objects" in claude_placement_interactions:
            result["failed_to_be_placed_objects"] = get_failed_placements_description(claude_placement_interactions["failed_to_be_placed_objects"])
        
        result["all_objects"] = get_object_description_list(final_room_objects)

        # Add operation-specific information
        if operation_analysis["operation_type"] == "remove" and removal_result:
            result["removal_info"] = {
                "objects_removed": len(removal_result["removed_objects"]),
                "objects_remaining": len(removal_result["remaining_objects"]),
                "removal_message": removal_result["message"],
                "removed_object_details": [
                    {"id": obj.id, "type": obj.type, "description": getattr(obj, 'description', 'N/A')}
                    for obj in removal_result["removed_objects"]
                ]
            }
        # elif operation_analysis["operation_type"] == "add":
        #     result["add_info"] = {
        #         "existing_objects_kept": len([obj for obj in all_objects_to_place if obj not in selected_objects]),
        #         "new_objects_added": len(selected_objects),
        #         "total_objects_after": len(final_room_objects)
        #     }
        
        # Add physics critic result
        if PHYSICS_CRITIC_ENABLED:
            try:
                print("🔍 Running physics critic analysis...", file=sys.stderr)
                physics_critic_result = await room_physics_critic(room_id)
                physics_critic_result = json.loads(physics_critic_result)
                result["physics_critic_info"] = physics_critic_result
                print("✅ Physics critic analysis complete", file=sys.stderr)
            except Exception as e:
                print(f"⚠️ Physics critic analysis failed: {str(e)}", file=sys.stderr)
                result["physics_critic_info"] = "Failed to do physics critic analysis"

        # Add semantic critic result
        if SEMANTIC_CRITIC_ENABLED:
            try:
                print("🔍 Running semantic critic analysis...", file=sys.stderr)
                # assert False, "TODO: add semantic critic"
                semantic_critic_result = await room_semantic_critic(
                    room_id, 
                    current_action_condition=placement_conditions.strip(),
                    propose_modifications=True
                )
                semantic_critic_result = json.loads(semantic_critic_result)
                result["semantic_critic_info"] = semantic_critic_result
                print("✅ Semantic critic analysis complete", file=sys.stderr)
            except Exception as e:
                print(f"⚠️ Semantic critic analysis failed: {str(e)}", file=sys.stderr)
                result["semantic_critic_info"] = "Failed to do semantic critic analysis"

        
        

        # Create room visualization
        try:
            print("🎨 Creating room visualization...", file=sys.stderr)
            from visualizer import RoomVisualizer
            import tempfile
            
            # Get the updated room from current_layout
            updated_room = next((r for r in core.current_layout.rooms if r.id == room_id), None)
            if updated_room:
                visualizer = RoomVisualizer(updated_room)
                
                # Create a temporary file for the visualization
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                    temp_path = tmp_file.name
                
                # Generate visualization (no display, just save)
                visualizer.visualize_2d(save_path=temp_path, show=False)
                
                # Read the image file and create Image object
                # with open(temp_path, 'rb') as img_file:
                #     image_data = img_file.read()
                
                # Clean up temporary file
                os.unlink(temp_path)
                
                # # Create Image object for MCP
                # room_image = Image(data=image_data, format="png")
                
                print("✅ Room visualization created successfully", file=sys.stderr)
                return json.dumps(result, indent=2)
            else:
                print("⚠️ Could not find updated room for visualization", file=sys.stderr)
                return json.dumps(result, indent=2)
                
        except Exception as viz_error:
            # If visualization fails, still return the result without image
            print(f"⚠️ Room visualization failed: {str(viz_error)}", file=sys.stderr)
            result["visualization_error"] = f"Failed to create room visualization: {str(viz_error)}"
            return json.dumps(result, indent=2)
        
    except LLMError as e:
        print(f"❌ Anthropic API error: {str(e)}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Anthropic API error: {str(e)}",
            "room_id": room_id
        })
    except Exception as e:
        print(f"❌ Object placement recommendation failed: {str(e)}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Object placement recommendation failed: {str(e)}",
            "room_id": room_id
        })


# Shared code calls these by name: make it use this server's versions.
core.generate_scene_requirements = generate_scene_requirements
core.generate_room_layout = generate_room_layout
core.place_objects_in_room = place_objects_in_room

# MCP tools of this server: the shared ones, with these changes.
core.set_tool(generate_room_layout)
core.set_tool(place_objects_in_room)
core.order_tools(['generate_room_layout', 'get_current_layout', 'get_room_details', 'list_rooms', 'get_layout_from_json', 'place_objects_in_room', 'get_layout_save_dir', 'get_room_information', 'move_one_object_with_condition_in_room'])


if __name__ == "__main__":
    # Clients should prefer server/mcp_stdio.py, which keeps stdout clean for the protocol.
    mcp.run(transport="stdio")
