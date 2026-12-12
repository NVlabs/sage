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
"""SAGE layout MCP server. Robot-task scenes: parses the task, sizes the room for the robot, checks reachability.

Shared code and state live in layout_core.py; this file holds what differs."""
import layout_core as core
from layout_core import *  # noqa: F401,F403  (shared code; keeps this module's public names)
from layout_core import mcp

occupancy_ratio: float = 20
core.occupancy_ratio = occupancy_ratio  # shared code reads it from layout_core


async def select_materials_for_rooms(floor_plan: FloorPlan) -> FloorPlan:
    """
    Select appropriate materials for floors and walls in all rooms of the floor plan.
    
    Args:
        floor_plan: The floor plan with rooms to select materials for
        
    Returns:
        Updated floor plan with materials assigned to rooms and walls
    """
    try:
        from floor_plan_materials.room_material import HOLODECK_BASE_DATA_DIR
        # Initialize MaterialSelector
        clip_model, clip_preprocess, clip_tokenizer = get_clip_models()
        material_selector = MaterialSelector(clip_model, clip_preprocess, clip_tokenizer)
        
        # Get material descriptions from Claude for each room
        material_descriptions = await get_material_descriptions_from_claude(floor_plan)

        layout_id = core.current_layout.id
        material_save_dir = os.path.join(RESULTS_DIR, layout_id, "materials")
        os.makedirs(material_save_dir, exist_ok=True)
        
        
        # Match materials using MaterialSelector
        for room in floor_plan.rooms:
            room_id = room.id
            room_type = room.room_type
            
            if room_id in material_descriptions:
                floor_data = material_descriptions[room_id]['floor']
                wall_data = material_descriptions[room_id]['wall']
                
                # Extract description and color palette
                floor_description = floor_data.get('description', floor_data) if isinstance(floor_data, dict) else floor_data
                wall_description = wall_data.get('description', wall_data) if isinstance(wall_data, dict) else wall_data
                from PIL import Image as PILImage

                def repeat_texture(texture_map_pil, times):
                    for _ in range(times):
                        texture_map_pil_np = np.array(texture_map_pil).astype(np.float32) / 255.0
                        texture_map_pil_np = texture_map_pil_np[int(0.1 * texture_map_pil_np.shape[0]):int(0.9 * texture_map_pil_np.shape[0]), int(0.1 * texture_map_pil_np.shape[1]):int(0.9 * texture_map_pil_np.shape[1])]
                        texture_map_pil_np = np.concatenate([texture_map_pil_np, texture_map_pil_np], axis=0)
                        texture_map_pil_np = np.concatenate([texture_map_pil_np, texture_map_pil_np], axis=1)
                        texture_map_pil = PILImage.fromarray(np.clip(texture_map_pil_np * 255, 0, 255).astype(np.uint8))
                    return texture_map_pil


                if True:
                    floor_texture_map_pil = material_generate_from_prompt([floor_description])[0]
                    floor_texture_map_pil = repeat_texture(floor_texture_map_pil, 2)
                    room.floor_material = room_id + "_floor"

                    floor_material_save_path = os.path.join(material_save_dir, f"{room.floor_material}.png")
                    floor_texture_map_pil.save(floor_material_save_path)

                    wall_texture_map_pil = material_generate_from_prompt([wall_description])[0]
                    wall_texture_map_pil = repeat_texture(wall_texture_map_pil, 2)
                    wall_material = room_id + "_wall"

                    wall_material_save_path = os.path.join(material_save_dir, f"{wall_material}.png")
                    wall_texture_map_pil.save(wall_material_save_path)

                else:

                    floor_texture_map_pil = generate_image_from_prompt("A uniform, flat UV texture image of "+floor_description)
                    floor_texture_map_pil = repeat_texture(floor_texture_map_pil, 2)
                    room.floor_material = room_id + "_floor"

                    floor_material_save_path = os.path.join(material_save_dir, f"{room.floor_material}.png")
                    floor_texture_map_pil.save(floor_material_save_path)

                    wall_texture_map_pil = generate_image_from_prompt("A uniform, flat UV texture image of "+wall_description)
                    wall_texture_map_pil = repeat_texture(wall_texture_map_pil, 2)
                    wall_material = room_id + "_wall"

                    wall_material_save_path = os.path.join(material_save_dir, f"{wall_material}.png")
                    wall_texture_map_pil.save(wall_material_save_path)
                
                # Set wall material for all walls in this room
                for wall in room.walls:
                    wall.material = wall_material

        
        return floor_plan
        
    except Exception as e:
        print(f"Warning: Material selection failed: {e}. Using default materials.", file=sys.stderr)
        # Use default materials if material selection fails
        for room in floor_plan.rooms:
            room.floor_material = "hardwood"
            for wall in room.walls:
                wall.material = "drywall"
        return floor_plan


async def parse_robot_policy_requirements_for_scene_generation(
    policy_requirement: str,
    additional_generation_info: str,
) -> str:
    """
    Parse robot policy requirements and extract structured scene generation information.

    Args:
        policy_requirement: Core robot policy task description
    
        Examples:
        1. help me train a franka arm policy to pick up a cup from a table and place it on a bowl on the table.
        2. help me train a franka arm policy to pick up an apple from a table and place it in a bowl on the table, and then pick up a cup from the table and place it on the same bowl on the table.
        3. help me train a franka arm policy to pick up a pear and place it in a bowl on the table, and then pick up another pear from the table and place it on the same bowl on the table.
        4. help me train a mobile franka arm policy to navigate to the table and pick up an apple from the table and then navigate to a desk and then place the apple on the desk.
        
        You must include the detailed description of the task definition in the policy_requirement parameter.
        Follow the examples above to format the policy_requirement parameter.

        additional_generation_info: Scene generation context including room size, object specs, style, 
                                    background objects, placement rules, and constraints. CRITICAL for complete scene requirements.
    
        IMPORTANT: The `additional_generation_info` parameter is CRITICAL for complete scene generation.
        It contains essential scene generation context beyond the basic policy task, including:
        - Room size (e.g., "large-sized living room")
        - Object sizes/heights (e.g., "medium-height coffee table")
        - Decoration style (e.g., "modern style", "classic style")
        - Background objects requirements (e.g., objects besides the minimum required objects)

        Return:

        The output should be a JSON string containing the following fields:
        - Room type: the type of the room that the robot will be in.
        - Minimum required objects: a list of the minimum required objects that robot will need to interact with, formatted as a list of object info dicts, with keys of `object_type`, `quantity`, `placement_guidance` (on floor, wall, or a specific object).
        - Scene requirements: a paragraph summarizing the scene generation goals including room type and required objects.
        - Task decomposition: whether the task can be represented as a list of basic atomic tasks (1. pick; 2. place; 3. navigate;), if so, the list of atomic tasks the robot will need to perform.
        - Generalization: whether the task need to be generalized to:
        1. unseen object configurations (same object but different positions, we call it `pose` generalization, common in `pick` and `place` tasks);
        2. unseen but same category objects (same object category but different geometry, we call it `type` generalization, common in `pick` and `place` tasks);
        3. unseen scene layouts (same minimum required objects but different room layouts, e.g. different background objects, we call it `scene` generalization, common in `navigate` tasks);

    Args:
        policy_requirement: Core robot policy task description
        additional_generation_info: Scene generation context including room size, object specs, style, 
                                    background objects, placement rules, and constraints. CRITICAL for complete scene requirements.
    """
    try:
        # Validate input
        if not policy_requirement or not policy_requirement.strip():
            return json.dumps({
                "success": False,
                "error": "Policy requirement cannot be empty"
            })
        
        # Check if API key is available
        # Create analysis prompt for Claude
        additional_info_section = ""
        if additional_generation_info and additional_generation_info.strip():
            additional_info_section = f"""

ADDITIONAL GENERATION INFORMATION FROM CLIENT:
{additional_generation_info.strip()}

Consider this additional information when generating the scene requirements.
"""
        
        analysis_prompt = f"""You are a robotics expert analyzing robot policy training requirements. Parse the following robot policy requirement and extract structured information.

ROBOT POLICY REQUIREMENT:
{policy_requirement.strip()}{additional_info_section}

ANALYSIS TASK:
Extract and structure the following information:

1. ROBOT TYPE: Identify the type of robot from the requirement text
   - "franka": Stationary Franka arm (no navigation capability)
   - "mobile_franka": Mobile Franka arm (has navigation capability)
   - Look for keywords: "mobile" indicates mobile_franka, otherwise franka

2. ROOM TYPE: Determine the most appropriate room type where this robot task would be performed
   - Consider the objects and activities mentioned
   - Choose from: kitchen, living_room, bedroom, office, dining_room, laboratory, workshop, warehouse, etc.

3. MINIMUM REQUIRED OBJECTS: List all objects the robot needs to interact with
   - ONLY include objects that are interacted by the robot, such as objects to manipulate (pick/place targets) and support objects (tables, surfaces)
   - Do not include objects that are not interacted by the robot, even though they are mentioned in the policy requirement, such as background objects, decoration objects, etc.
   - For each object specify: type, minimum quantity needed, placement guidance
   - Placement guidance: "floor" (on ground), "wall" (wall-mounted), or specific object name
   - Background objects not included. Here we only consider the objects that are mentioned in the policy requirement.

4. SCENE REQUIREMENTS: Write a comprehensive paragraph describing ALL scene generation goals
   - Focus ONLY on scene generation requirements, NOT on robot task execution details
   - MUST incorporate ALL information from "ADDITIONAL GENERATION INFORMATION FROM CLIENT" if provided:
     * Room size (e.g., large-sized, medium-sized) and explicit decoration style
     * Object size/height specifications (e.g., medium-height, tall)
     * Object placement proposals: Other multiple background objects and furniture (placed on floor or attached to wall) as well as decorated or functional objects on top of them according to the room type and size. 
     Come up with as many as possible object placement proposals. Give a list of at least 20 objects. 
    Never propose addition of rugs, mats, curtains, blanket, ceiling-hanging objects (already installed), and never propose addition of robot (either franka or mobile franka) in the scene.
     * Objects-per-surface rules (e.g., "2+ objects on each furniture surface")
     * Wall decorations and any constraints (e.g., "no rugs/mats/curtains/ceiling-hanging objects/ceiling objects")
   - List all minimum required objects with quantities and placement guidance
   - Describe spatial relationships and environmental constraints
   - This paragraph will be used by the semantic critic to verify ALL requirements are met
   - Write declaratively stating what the scene MUST contain, not what the robot will do
   - Example: "The scene requires a [size] [room_type] in [style] style with [required objects with sizes]. 
   Object placement proposals of background furniture and decorated or functional objects on top of them (You need to come up with as many as possible object placement proposals. Give a list of at least 20 objects.). 
   Each furniture surface needs [N+] objects. [Constraints]."

5. TASK DECOMPOSITION: Break down into atomic robot actions
   - Use only these atomic actions: "pick", "place", "navigate"
   - List the sequence of atomic tasks
   - Be specific about what is picked/placed and where
   - You can't repeat the same action twice consecutively. for example, you can only pick or place one object at a time. when you need to pick another object, you need to place the first object first.

6. GENERALIZATION REQUIREMENTS: Determine what types of generalization are needed
   - POSE generalization: Same objects, different positions (common for pick/place)
   - TYPE generalization: Same category, different geometry (e.g., different cup shapes)
   - SCENE generalization: Same objects, different room layouts (common for navigation)

7. PLACEMENT GUIDANCE: Specify the correct placement location for each object
   - Every object must have a placement location that falls into one of three categories:
   
   (i) "floor" - Objects that rest on the ground surface
       This includes furniture and items positioned:
       * Against walls (e.g., sofa against the wall)
       * In corners (e.g., bookshelf in the corner)
       * Beside or near other floor objects (e.g., chair beside the table, lamp next to the bed)
       * Anywhere on the open floor surface
       NOTE: The key characteristic is that the object's base is in direct contact with the floor
   
   (ii) "wall" - Objects physically mounted or attached to a wall surface above floor level
       This applies ONLY to wall-mounted items such as:
       * Paintings, mirrors, or picture frames hung on walls
       * Wall-mounted shelves or cabinets
       * Wall-mounted TVs or monitors
       NOTE: Wall placement means the object is attached to the vertical wall surface, not resting on the floor near a wall
   
   (iii) "object_id" or "estimated_object_name" - Objects placed on top of another object's surface
       Use this for items that sit on furniture or other objects:
       * "object_id" when referencing a specific existing object (e.g., "table_001")
       * "estimated_object_name" when the exact id is unknown or the supporting object is yet to be placed
       Examples: lamp on a table, vase on a cabinet, book on a shelf
       
   CRITICAL DISTINCTIONS:
   - Spatial relationships matter: "on" vs. "beside/next to/in front of/behind"
     * "Lamp ON the table" → use table's object_id (lamp sits on table surface)
     * "Chair BESIDE the table" → use "floor" (chair sits on floor, happens to be near table)
   - Be precise: Don't default to "floor" or "wall" when the object should clearly be on another object's surface
   - Think about physical support: What is directly supporting the object's weight?


OUTPUT FORMAT (JSON) You need to return json string with ```json at the beginning and ``` at the end:
```json
{{
    "success": true,
    "robot_type": "franka|mobile_franka",
    "room_type": "room_type_name",
    "minimum_required_objects": [
        {{
            "object_type": "object_name",
            "quantity": number,
            "placement_guidance": "floor|wall|specific_object_name"
        }}
    ],
    "task_decomposition": [
        {{
            "step": number,
            "action": "pick|place|navigate",
            "target_object": "object_name",
            "location": "location_description"
        }}
    ],
    "scene_requirements": "requirements for the scene",
    "generalization": {{
        "pose_generalization": {{
            "required": true|false,
            "reason": "explanation"
        }},
        "type_generalization": {{
            "required": true|false,
            "reason": "explanation"
        }},
        "scene_generalization": {{
            "required": true|false,
            "reason": "explanation"
        }}
    }}
}}
```

EXAMPLES:

Input: "train a franka arm to pick up a cup from a table and place it on a bowl in a kitchen with a refrigerator, microwave, and some potted plants"
Output: 
```json
{{
    "success": true,
    "robot_type": "franka",
    "room_type": "kitchen",
    "minimum_required_objects": [
        {{"object_type": "table", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "cup", "quantity": 1, "placement_guidance": "table"}},
        {{"object_type": "bowl", "quantity": 1, "placement_guidance": "table"}}
    ],
    "task_decomposition": [
        {{"step": 1, "action": "pick", "target_object": "cup", "location": "from table"}},
        {{"step": 2, "action": "place", "target_object": "cup", "location": "on bowl"}}
    ],
    "scene_requirements": "The scene requires a kitchen environment containing one table positioned on the floor. On this table surface, there must be at least one cup and one bowl placed within reachable distances from each other. The table should provide sufficient surface area to accommodate both objects with reasonable spacing. The bowl should be stable enough to serve as a placement target for the cup.",
    "generalization": {{
        "pose_generalization": {{"required": true, "reason": "Cup and bowl positions will vary on table"}},
        "type_generalization": {{"required": true, "reason": "Different cup and bowl shapes/sizes"}},
        "scene_generalization": {{"required": false, "reason": "Simple tabletop task, room layout less critical"}}
    }}
}}
```

Input: "train a mobile franka arm policy to navigate to the kitchen table and pick up an apple from the table and then navigate to a desk and place the apple on the desk. The room has cabinets, a stove, and some chairs for decoration"
Output: 
```json
{{
    "success": true,
    "robot_type": "mobile_franka",
    "room_type": "kitchen",
    "minimum_required_objects": [
        {{"object_type": "table", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "desk", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "apple", "quantity": 1, "placement_guidance": "table"}}
    ],
    "task_decomposition": [
        {{"step": 1, "action": "navigate", "target_object": "table", "location": "to kitchen table"}},
        {{"step": 2, "action": "pick", "target_object": "apple", "location": "from table"}},
        {{"step": 3, "action": "navigate", "target_object": "desk", "location": "to desk"}},
        {{"step": 4, "action": "place", "target_object": "apple", "location": "on desk"}}
    ],
    "scene_requirements": "The scene requires a kitchen environment containing one table and one desk, both positioned on the floor with sufficient separation to enable navigation between them. The table must have at least one apple placed on its surface within reachable height. The desk should provide a clear surface area suitable for object placement. There must be navigable floor space between the table and desk to allow mobile robot movement, with paths free of obstacles that would impede navigation.",
    "generalization": {{
        "pose_generalization": {{"required": true, "reason": "Apple position on table and final position on desk will vary"}},
        "type_generalization": {{"required": true, "reason": "Different apple shapes/sizes and different table/desk types"}},
        "scene_generalization": {{"required": true, "reason": "Navigation requires adapting to different room layouts and obstacle configurations"}}
    }}
}}
```

Input: "train a mobile franka robot to navigate to a coffee table, pick a rubik cube, navigate to a desk, place it, then navigate to a side table, pick a toy car, navigate to a shelf, and place it. The living room also has a sofa, TV stand, bookcase, and decorative lamps"
Additional Info: "Generate a large-sized living room in modern style. Use medium-height furniture. Add background furniture for 15% floor occupancy. Each furniture surface needs 2+ small objects. No rugs/mats/curtains."
Output:
```json
{{
    "success": true,
    "robot_type": "mobile_franka",
    "room_type": "living_room",
    "minimum_required_objects": [
        {{"object_type": "coffee_table", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "desk", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "side_table", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "shelf", "quantity": 1, "placement_guidance": "floor"}},
        {{"object_type": "rubik_cube", "quantity": 1, "placement_guidance": "coffee_table"}},
        {{"object_type": "toy_car", "quantity": 1, "placement_guidance": "side_table"}}
    ],
    "task_decomposition": [
        {{"step": 1, "action": "navigate", "target_object": "coffee_table", "location": "to coffee table"}},
        {{"step": 2, "action": "pick", "target_object": "rubik_cube", "location": "from coffee table"}},
        {{"step": 3, "action": "navigate", "target_object": "desk", "location": "to desk"}},
        {{"step": 4, "action": "place", "target_object": "rubik_cube", "location": "on desk"}},
        {{"step": 5, "action": "navigate", "target_object": "side_table", "location": "to side table"}},
        {{"step": 6, "action": "pick", "target_object": "toy_car", "location": "from side table"}},
        {{"step": 7, "action": "navigate", "target_object": "shelf", "location": "to shelf"}},
        {{"step": 8, "action": "place", "target_object": "toy_car", "location": "on shelf"}}
    ],
    "scene_requirements": "The scene requires a large-sized living room in modern style containing one medium-height coffee table, one medium-height desk, one medium-height side table, and one medium-height shelf, all positioned on the floor with sufficient separation for navigation. One rubik cube must be placed on the coffee table surface and one toy car must be placed on the side table surface. Background furniture must be added to achieve 15% floor occupancy for scene diversity. Each furniture surface (including coffee table, desk, side table, shelf, and any background furniture) must have at least 2 small objects placed on top to enrich the scene. The room must exclude rugs, mats, and curtains. Navigable floor space between furniture must be maintained for mobile robot movement.",
    "generalization": {{
        "pose_generalization": {{"required": true, "reason": "Object positions on source furniture and final positions on destination furniture will vary"}},
        "type_generalization": {{"required": true, "reason": "Different furniture types and multiple object shapes (rubik cube and toy car)"}},
        "scene_generalization": {{"required": true, "reason": "Navigation requires adapting to different room layouts with varying background furniture and multiple navigation paths"}}
    }}
}}
```

Analyze the given requirement now:"""

        # Call Claude API
        response = call_vlm(
            vlm_type="text",
            max_tokens=8000,
            temperature=0.1,
            messages=[
                {
                    "role": "user",
                    "content": analysis_prompt
                }
            ]
        )
        
        response_text = response.content[0].text.strip()
        
        # Parse JSON response
        try:
            # Handle markdown code blocks if present
            response_text = extract_json_from_response(response_text)
            if not response_text:
                raise ValueError("Could not extract JSON content from Claude response")
            
            analysis_result = json.loads(response_text)

            print("analysis_result: ", analysis_result, file=sys.stderr)
            
            # Validate the response structure
            required_fields = ["robot_type", "room_type", "minimum_required_objects", "scene_requirements", "task_decomposition", "generalization"]
            missing_fields = [field for field in required_fields if field not in analysis_result]
            
            if missing_fields:
                return json.dumps({
                    "success": False,
                    "error": f"Missing required fields in analysis: {missing_fields}",
                    "partial_result": analysis_result,
                })
            
            # Validate robot_type field
            if analysis_result.get("robot_type") not in ["franka", "mobile_franka"]:
                # Try to infer from the original requirement text
                if "mobile" in policy_requirement.lower():
                    analysis_result["robot_type"] = "mobile_franka"
                else:
                    analysis_result["robot_type"] = "franka"
            
            
            # Add success flag if not present
            analysis_result["success"] = True

            # get a more comprehensive scene requirements
            analysis_result["scene_requirements"] = generate_scene_requirements(analysis_result["scene_requirements"])
            
            core.policy_analysis = analysis_result
            
            return json.dumps(analysis_result, indent=4)
            
        except json.JSONDecodeError as e:
            return json.dumps({
                "success": False,
                "error": f"Failed to parse Claude's response as JSON: {str(e)}",
                "raw_response": response_text[:500] + "..." if len(response_text) > 500 else response_text
            })
        
    except LLMError as e:
        return json.dumps({
            "success": False,
            "error": f"Anthropic API error: {str(e)}"
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Unexpected error in robot policy analysis: {str(e)}"
        })


async def generate_room_layout(input_text: str) -> str:
    """

    Start generating room layout with this tool! 
    It can generate a room floor plan with walls, doors, and windows.
    After that, you can start placing objects.
    Generate a complete room layout from text description.
    This combines room structure generation, validation, correction, door/window placement with integrity checks.
    
    Args:
        input_text: Natural language description of the desired room scene, this should be as detailed as possible, 
        including the room size, room type, room style, and all the objects with detailed description to be placed in the room, etc.
        
    Returns:
        JSON string containing the generated layout information and the scene object proposals
    """

    try:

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

        # record the number of calls for each room
        for room in core.current_layout.rooms:
            room_num_calls[room.id] = 0

        core.current_layout.policy_analysis = core.policy_analysis

        # save layout
        output_path = os.path.join(RESULTS_DIR, core.current_layout.id)
        os.makedirs(output_path, exist_ok=True)
        export_layout_to_json(core.current_layout, os.path.join(output_path, f"{core.current_layout.id}.json"))
        
        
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


async def clear_layout() -> str:
    """
    Clear the current room layout.
    
    Returns:
        Confirmation message
    """
    core.current_layout = None
    return json.dumps({"success": True, "message": "Layout cleared"})


async def robot_task_feasibility_correction_for_room(room_id: str = "") -> str:
    """

    After generating scene with objects inside the room, we still need to check whether the robot can theoretically complete the task in the room.
    Here we adjust the placement of objects to make the task feasible.
    
    Note: In this step, no more objects can be added.
    So you need to ensure all required objects have been added into the scene before calling this tool. 

    For example:
    
    1. if the robot is franka arm for pick and place task, then all objects must be reachable by the franka arm. If not, we will adjust the objects placement.
    2. if the robot is mobile franka for mobile pick and place task, then besides reachability, we also need to consider whether a collision-free path exists for the mobile robot to move inside the room. If not, we need to remove or adjust the location of the objects.

    Args:
        room_id: The ID of the room to analyze

    Return:
        JSON string containing the correction result

    """
    
    # Call the standalone implementation
    result = await robot_task_feasibility_correction_for_room_standalone(
        layout=core.current_layout,
        room_id=room_id
    )
    
    return result


async def room_semantic_critic(
    room_id: str = "", 
    current_action_condition: str = "", 
    propose_modifications: bool = True, 
    max_recommendations: int = 1, 
    stop_scene_generation_threshold: float = 4.0
) -> str:
    """
    Analyze whether the room is designed well semantically.

    The tool will first render the room from four top views.

    Then it will use Claude to analyze the room from:

    1. Whether each object is placed in a reasonable location (relative to the room and other objects).

    2. Whether each object is oriented in a reasonable direction (relative to the room and other objects).

    3. Whether the room is too crowded or too empty (remove unnecessary objects if the room is too crowded, add objects if the room is too empty).

    After the analysis, it will return recommendations based on:
    - All object addition analysis (minimum required objects, object combos, and background objects) - no limit applied
    - Top modification operations (REMOVE, REPLACE, MOVE) - limited by max_recommendations
    
    The function returns all object addition suggestions and the highest-scoring max_recommendations 
    modification actions, then sorts them all by priority/score for final output.

    Args:
        room_id: The ID of the room to analyze
        current_action_condition: Optional context about the current object placement action being performed
        propose_modifications: If True, return modification suggestions (REMOVE/REPLACE/MOVE). If False, exclude them
        max_recommendations: Maximum number of modification recommendations to return (default: 2)
                           For example, if max_recommendations=2, you'll get:
                           - All object addition analysis items (minimum required + object combos + background objects)
                           - Top 2 REMOVE/REPLACE/MOVE operations (only if propose_modifications=True)
                           - All items sorted by priority/score
        stop_scene_generation_threshold: Threshold for stopping the scene generation process (default: 4.0)
                           For example, if the semantic analysis scores of all issues are below or equal to this threshold, it is okay to send the stop_scene_generation signal to the scene generation process.

    Returns:
        JSON string containing the analysis result with recommendations sorted by score

    """
    
    if core.current_layout is None:
        return json.dumps({
            "success": False,
            "error": "No layout has been generated yet. Use 'generate_room_layout()' first."
        })
    
    if not room_id:
        return json.dumps({
            "success": False,
            "error": "room_id parameter is required"
        })
    
    # Find the room in the current layout
    room = next((r for r in core.current_layout.rooms if r.id == room_id), None)
    if room is None:
        available_rooms = [{"id": r.id, "type": r.room_type} for r in core.current_layout.rooms]
        return json.dumps({
            "success": False,
            "error": f"Room with ID '{room_id}' not found",
            "available_rooms": available_rooms
        })

    # Extract scene requirements if available
    scene_requirements = ""
    try:
        if hasattr(core.current_layout, 'policy_analysis') and core.current_layout.policy_analysis:
            scene_requirements = core.current_layout.policy_analysis.get("scene_requirements", "")
    except Exception as e:
        print(f"⚠️ Could not extract scene requirements: {e}", file=sys.stderr)
        scene_requirements = ""

    # Map minimum required objects in policy analysis to actual object ids
    minimum_required_object_ids = []
    
    if hasattr(core.current_layout, 'policy_analysis') and core.current_layout.policy_analysis:
        try:
            policy_analysis = core.current_layout.policy_analysis
            minimum_required_objects = policy_analysis.get("minimum_required_objects", [])
            robot_type = policy_analysis.get("robot_type", "")
            room_type_from_policy = policy_analysis.get("room_type", "")
            task_decomposition = policy_analysis.get("task_decomposition", [])
            
            if minimum_required_objects:
                print(f"🔍 Mapping minimum required objects from policy analysis to room objects...", file=sys.stderr)
                
                # Prepare room objects information
                room_objects_info = []
                for obj in room.objects:
                    room_objects_info.append({
                        "id": obj.id,
                        "type": obj.type,
                        "description": obj.description,
                        "dimensions": {
                            "width": f"{obj.dimensions.width:.2f}m",
                            "length": f"{obj.dimensions.length:.2f}m",
                            "height": f"{obj.dimensions.height:.2f}m"
                        },
                        "place_id": obj.place_id
                    })
                
                # Create matching prompt for LLM (simplified version from robot_task_feasibility_correction_for_room)
                matching_prompt = f"""You are a robotics task planning expert. Match the required objects from the robot policy analysis to the actual objects present in the room.

ROBOT TASK CONTEXT:
- Robot Type: {robot_type}
- Room Type: {room_type_from_policy}

POLICY ANALYSIS - REQUIRED OBJECTS:
{json.dumps(minimum_required_objects, indent=2)}

TASK DECOMPOSITION (for context):
{json.dumps(task_decomposition, indent=2)}

ACTUAL ROOM OBJECTS:
{json.dumps(room_objects_info, indent=2)}

TASK:
Create a precise mapping from each required object in the policy analysis to the most appropriate actual object(s) in the room.

MATCHING CRITERIA:
1. Match by object type similarity (e.g., "table" matches "table", "coffee_table", "dining_table", etc.)
2. Consider the placement guidance as well. The inter object relationship should be considered mapped well.
3. Respect required quantity - map to exact number of room objects
4. Consider object dimensions and descriptions for semantic appropriateness
5. Prioritize objects that make sense for the robot task context
6. If multiple objects of same type exist, select the most task-appropriate ones

OUTPUT FORMAT (JSON):
```json
{{
    "mappings": [
        {{
            "required_object_type": "object_type from minimum_required_objects",
            "required_quantity": number,
            "required_placement_guidance": "placement guidance from policy",
            "matched_object_ids": ["room_object_id_1", "room_object_id_2"],
            "matched_object_types": ["actual_type_1", "actual_type_2"],
            "match_confidence": "high|medium|low",
            "match_reasoning": "Brief explanation of why these objects were matched"
        }}
    ],
    "unmatched_requirements": [
        {{
            "object_type": "required object type",
            "quantity": number,
            "reason": "Why no suitable match was found in the room"
        }}
    ],
    "summary": {{
        "total_required_objects": number,
        "successfully_matched": number,
        "unmatched_count": number,
        "overall_confidence": "high|medium|low"
    }}
}}
```

Be strict - only match objects that are semantically appropriate for the robot task."""

                # Call OpenAI LLM for matching
                try:
                    response = call_vlm(
                        vlm_type="text",
                        max_tokens=4000,
                        temperature=0.1,
                        messages=[
                            {
                                "role": "user",
                                "content": matching_prompt
                            }
                        ]
                    )
                    
                    response_text = response.content[0].text.strip()
                    
                    # Parse the LLM response
                    response_text = extract_json_from_response(response_text)
                    if response_text:
                        matching_result = json.loads(response_text)
                        print(f"📊 Object matching result: {json.dumps(matching_result, indent=2)}", file=sys.stderr)
                        
                        # Extract all matched object IDs
                        for mapping in matching_result.get("mappings", []):
                            matched_ids = mapping.get("matched_object_ids", [])
                            minimum_required_object_ids.extend(matched_ids)
                        
                        print(f"✅ Identified {len(minimum_required_object_ids)} minimum required objects: {minimum_required_object_ids}", file=sys.stderr)
                    else:
                        print(f"⚠️ Could not extract JSON from LLM response for object matching", file=sys.stderr)
                        
                except json.JSONDecodeError as e:
                    print(f"⚠️ Failed to parse LLM matching response: {str(e)}", file=sys.stderr)
                except Exception as e:
                    print(f"⚠️ Error during object matching: {str(e)}", file=sys.stderr)
        except Exception as e:
            print(f"⚠️ Error extracting policy analysis for object mapping: {str(e)}", file=sys.stderr)
    
    
    try:
        # Import the rendering function and visualizer
        from room_render import render_room_four_top_view, render_room_four_edges_view, render_room_top_orthogonal_view
        from visualizer import RoomVisualizer
        import base64
        import io
        import tempfile
        from PIL import Image as PILImage
        
        # Step 1: Render the room from four top views
        try:
            all_rgb = render_room_four_edges_view(core.current_layout, room_id, resolution=1920)
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": f"Failed to render room views: {str(e)}",
                "room_id": room_id
            })
        
        # Create vis directory for debugging
        vis_dir = f"{SERVER_ROOT_DIR}/vis"
        os.makedirs(vis_dir, exist_ok=True)

        # Step 1.5: Generate annotated top-down orthogonal view
        try:
            top_down_rgb = render_room_top_orthogonal_view(core.current_layout, room_id, resolution=1024)
            top_down_rgb = np.clip(top_down_rgb * 255, 0, 255).astype(np.uint8)
            
            # Annotate with object bounding boxes and arrows (copy annotation logic from eval_appearance.py)
            top_down_rgb = annotate_top_down_view_with_objects(top_down_rgb, room)
            
            # Save for debugging
            top_down_debug_path = os.path.join(vis_dir, f"{room_id}_top_down_annotated.png")
            PILImage.fromarray(top_down_rgb).save(top_down_debug_path)
            
            # Convert to base64
            buffer = io.BytesIO()
            PILImage.fromarray(top_down_rgb).save(buffer, format='PNG')
            top_down_image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            
            print(f"✅ Annotated top-down view created: {top_down_debug_path}", file=sys.stderr)
            
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": f"Failed to create annotated top-down view: {str(e)}",
                "room_id": room_id
            })
        
        # Convert RGB arrays to base64 encoded images for Claude and save for debugging
        image_data_list = []
        saved_image_paths = [top_down_debug_path]
        
        for i, rgb_array in enumerate(all_rgb):
            try:
                # Convert RGB array to PIL Image (assuming rgb_array is in [0,1] range)
                rgb_uint8 = (rgb_array * 255).astype(np.uint8)
                pil_image = PILImage.fromarray(rgb_uint8, 'RGB')
                
                # Save rendered view for debugging
                debug_path = os.path.join(vis_dir, f"{room_id}_rendered_view_{i+1}.png")
                pil_image.save(debug_path)
                saved_image_paths.append(debug_path)
                
                # Convert to base64
                buffer = io.BytesIO()
                pil_image.save(buffer, format='PNG')
                image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                image_data_list.append(image_base64)
                
            except Exception as e:
                return json.dumps({
                    "success": False,
                    "error": f"Failed to process rendered view {i}: {str(e)}",
                    "room_id": room_id
                })
        
        # Step 2: Prepare room information for Claude
        room_description = get_room_description(room)

        # Step 3: Create prompt for Claude analysis
        final_floor_objects = [obj for obj in room.objects if obj.place_id == 'floor']
        floor_area_occupied = sum(obj.dimensions.width * obj.dimensions.length for obj in final_floor_objects)
        floor_occupied_ratio = floor_area_occupied / (room.dimensions.width * room.dimensions.length)

        if floor_occupied_ratio < occupancy_ratio / 100:
            background_objects_floor_and_wall_description = f"**more functional objects (key and essential objects for the functionality of the room), more auxiliary objects (e.g. storage places, lighting, etc.) or more decorated objects (e.g. plants, vase, etc.) placed on floor and wall** that are necessary for the completeness and diversity in the current room types (The current room is too sparse and empty, which hurts the layout quality and the room is too sparse and empty.) and "
        else:
            background_objects_floor_and_wall_description = ""

        user_demand_section = f"User Preferences: {core.current_layout.created_from_text};\n"
        scene_requirements_section = ""
        if scene_requirements:
            scene_requirements_section = f"""
SCENE GENERATION RECOMMENDATIONS:
{scene_requirements}

This is the primary goal for scene generation. Your analysis should prioritize ensuring that the room meets these requirements.
"""
        
        current_action_section = ""
        if current_action_condition:
            current_action_section = f"""
CURRENT ACTION CONTEXT:
{current_action_condition}

This describes the current object placement action being performed. Consider this context when evaluating the room layout.
"""
        
        prompt = f"""You are an expert interior designer. Analyze this room design for semantic correctness and provide actionable improvement suggestions.

IMAGES PROVIDED:
1. First image: Annotated top-down orthogonal view with object bounding boxes (blue), facing directions (yellow arrows), and coordinate axes

2. Next 4 images: Four perspective rendered views from different angles
   - Use these for visual realism, aesthetics, and overall room atmosphere assessment

{user_demand_section}

ROOM INFORMATION:
{room_description}

Step 1:
ROOM Analysis Summary: 
Firstly, based on the given images and room information, provide detailed reasoning on how to improve the room quality.
You need to analyze from the following aspects: realism, functionality, layout, and completion.
Provide the detailed problem causes, and your suggestions for each aspect.

Step 2:
Object Addition Analysis (At most 5-8 object addition analysis recommendations; Propose the most important;): 
Second, you need to think about whether we need to add more objects to the current room based on the analysis.
You need to first provide your detailed reasoning on whether we need to add more objects to the current room.
You need to ensure the completeness and diversity of the room, but also avoid being too crowded and cluttered.
[IMPORTANT] You can stop proposing new floor or wall objects if the room is already crowded. sufficient space for walking is critical.

If you think we need to add more objects to the current room, then you need to propose the objects to add.
Consider the addition in the following aspects:

First aspect:
- other background objects (including {background_objects_floor_and_wall_description} objects on top of the furniture surfaces placed at the same time)
which are necessary for the completeness in the current room types.

Second aspect:
- object combos with the current objects in the room 
(1. chair beside (or small decorated objects on top of) the table/desk, sofa in front of table, etc.)
(2. [IMPORTANT] Each shelf is full of small objects (>5) inside. 
AND [IMPORTANT] Each supporter (e.g. table, desk, and shelf) has small objects on it. 
small objects example: Pen, pencil, eraser, paperclip, stapler, scissors, ruler, tape, key, coin, button, remote control, phone charger, earbuds, watch, glasses, comb, hairbrush, lighter, candle, book, notebook, magazine, cup, mug, plate, spoon, fork, pillow, blanket, sock, shoe, etc.
[IMPORTANT] You can propose any reasonable small objects listed above on the shelf, table, desk, and other supporter objects you can think of.
[IMPORTANT] It's essentially important to ensure each shelf (bookshelf, shelf, wallshelf, etc.) is full of small objects (>5) inside. and each supporter (e.g. table, desk, and shelf) has small objects on it.
(Don't propose placing those small objects or similar small objects directly on floor. It will hurt the layout quality of the room.)
Check room information for the detailed objects on top of them. 
If no objects on top of supporter objects, you need to propose small objects on top of them.
so that objects won't seem isolated and the scene is more consistent.

Notes: 
- balancing the number of object addition analysis recommendations (types and quantity) placed on floor and wall and on top of furniture surfaces.
[IMPORTANT] if room is too sparse with too many empty spaces, you need to propose more objects placed on floor to make the room more complete and diverse.
- make the room avoid being sparse or empty, lacks decor or key elements.
- don't propose unusual objects or strange placements that make the room unrealistic. propose common daily objects make the room feel lived-in. Rich of daily furniture and objects.
- don't over propose objects that make the room too crowded. ensure sufficient space exists for walking. 
- You can stop proposing new floor or wall objects if the room is already crowded. sufficient space for walking is critical.
OBJECT RESTRICTIONS:
DO NOT recommend: rugs, mats, carpets, windows, doors, curtains, ceiling-hanging objects, ceiling objects (already installed)
Placement locations allowed: ONLY "floor", "wall", or exact object id in the list (e.g. table_001, sofa_002, etc.) (**on top of** the existing object ID in the room, use exact object id in the room, e.g. table_001, sofa_002, etc.) (no "ceiling" or other invalid locations allowed)

Step 3:
Object Adjustment Analysis (At most 1-2 object adjustment analysis recommendations; Propose the most important;):
Fourthly, you need to think about whether we need to adjust the existing objects in the current room based on the analysis.
Adjust the room to ensure that:
- objects are neatly placed, objects of the same category are well ailgned, relationships are reasonable (e.g., chairs face desks), sufficient space exists for walking, and **orientations must** be correct.
- avoid the situation that: crowded floor, **abnormal size**, objects with collision, incorrect **orientation**, or large items placed oddly (e.g., sofa not against the wall). Large empty space. Blocker in front of furniture.
You are allowed to adjust the existing objects in the current room by the following operations:
OPERATIONS AVAILABLE:
- MOVE: Relocate and rotate existing object (specify object ID)
- REMOVE: Remove problematic object (specify object ID)  
- REPLACE: Replace object with new one (specify object ID)
Priority GUIDE (0-10):
- 9-10: Critical issues affecting safety, functionality, or severe spatial problems (e.g., missing essential furniture)
- 7-8: Major issues affecting usability or comfort (e.g., missing extra objects which can greatly add diversity to the room (including objects on top of some furniture surfaces), missing important functional items)
- 5-6: Moderate issues affecting aesthetics or minor functionality (e.g., missing some objects which can minimally add diversity to the room, suboptimal orientation and object placement, missing comfort items)
- 3-4: Minor improvements for better layout (e.g., aesthetic enhancements, additional decorative items)
- 1-2: Optional nice-to-have suggestions (e.g., minor decorative additions)
- 0: No issue or lowest priority suggestion
TOLORENCE:
- Objects with reasonable sizes are not considered as issues, even they might be a little bit inconsistent.

Now here is the format for json response return.

REQUIRED JSON RESPONSE FORMAT:
```json
{{
    "analysis_summary": {{
        "detailed_reasoning": "Based on the scene current state, provide detailed reasoning on how to improve the room quality.",
        "overall_room_rating": "excellent|good|fair|poor",
    }},
    "object_addition_analysis": {{
        "detailed_reasoning": "Based on the room analysis summary, provide detailed reasoning on whether we need to add more objects to the current room.",
        "object_combos_analysis": [
            {{
                "object_id": "exact_object_id_in_the_list",
                "possible_object_combos": [
                    {{
                        "new_object_type": "new_object_type_1",
                        "new_object_quantity": "exact_number_of_objects_to_place",
                        "new_object_placement_location": "only one of the following: floor | wall | exact object id in the list (e.g. table_001, sofa_002, etc.)",
                        "new_object_placement_guidance": "placement_guidance",
                        "new_object_priority": "priority_score (0-10, where 10 is most critical/important, 0 is least)",
                    }},
                    {{
                        "new_object_type": "new_object_type_2",
                        "new_object_quantity": "exact_number_of_objects_to_place",
                        "new_object_placement_location": "only one of the following: floor | wall | exact object id in the list (e.g. table_001, sofa_002, etc.)",
                        "new_object_placement_guidance": "placement_guidance",
                        "new_object_priority": "priority_score (0-10, where 10 is most critical/important, 0 is least)",
                    }}
                ],
                "priority": "priority_score (0-10, where 10 is most critical/important, 0 is least)",
            }}
        ],
        "background_objects_analysis": [
            {{
                "new_background_object_type": "new_background_object_type",
                "new_background_object_quantity": "exact_number_of_objects_to_place",
                "new_background_object_placement_location": "only one of the following: floor | wall | exact object id in the list (e.g. table_001, sofa_002, etc.)",
                "new_background_object_placement_guidance": "placement_guidance",
                "priority": "priority_score (0-10, where 10 is most critical/important, 0 is least)",
            }}
        ]
    }},
    "object_existing_analysis": [
        {{
            "object_id": "exact object id in the list (e.g. table_001, sofa_002, etc.)",
            "object_type": "object_type",
            "issues_found": [
                {{
                    "criteria": "placement|orientation",
                    "score": number (0-10, where 10 is most critical/important, 0 is least),
                    "issue_description": "Problem description",
                    "suggested_operation": {{
                        "type": "MOVE|REMOVE|REPLACE",
                        "target_object_id": "object_id_if_applicable",
                        "condition": "Positioning description",
                        "reasoning": "Why this fixes the issue"
                    }}
                }}
            ]
        }}
    ]
}}
```

Response Length Constraints:
At most 8-10 object addition analysis recommendations.
At most 1-2 object adjustment analysis recommendations.

"""

        # Step 4: Call Claude API with images
        
        # Prepare messages with images
        content = [{"type": "text", "text": prompt}]
        
        # Add the annotated top-down view first (most important for layout analysis)
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": top_down_image_base64
            }
        })
        
        # Add the four rendered images
        for i, image_base64 in enumerate(image_data_list):
            content.append({
                "type": "image", 
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image_base64
                }
            })
        
        
        total_images = 1 + len(image_data_list)  # 1 annotated top-down + 4 rendered views
        
        response = call_vlm(
            vlm_type="vision",
            max_tokens=12000,
            temperature=0.4,
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ]
        )
        
        response_text = response.content[0].text.strip()
        
        # Step 5: Parse Claude's response
        try:
            # Handle markdown code blocks if present
            response_text = extract_json_from_response(response_text)
            if not response_text:
                raise ValueError("Could not extract JSON content from Claude response")
            
            
            claude_analysis = json.loads(response_text)
            
        except json.JSONDecodeError as e:
            return json.dumps({
                "success": False,
                "error": f"Failed to parse Claude's analysis response as JSON: {str(e)}",
                "raw_response": response_text[:500] + "..." if len(response_text) > 500 else response_text,
                "room_id": room_id
            })
        
        # Step 6: Prepare final analysis result
        result = {
            "success": True,
            "room_id": room_id,
            "room_type": room.room_type,
            "notice": "[IMPORTANT] You need to keep calling tools to improve the room quality!!! Follow the following next step instructions to improve the room quality!!! You can combine the following object addition actions into one call to place_objects_in_room(room_id, [action1] [action2] [action3] ... ) if necessary.",
            "next_step": {
                "actions": []  # Single list sorted by score
            },
        }

        modification_actions = []

        highest_priority_adjust = -1

        
        # Extract recommendations from Claude's analysis
        if "object_existing_analysis" in claude_analysis:
            for obj_analysis in claude_analysis["object_existing_analysis"]:
                obj_id = obj_analysis.get("object_id", "unknown")
                if obj_id in minimum_required_object_ids:
                    continue
                obj_type = obj_analysis.get("object_type", "unknown")
                
                for issue in obj_analysis.get("issues_found", []):
                    score = int(issue.get("score", 5))  # Default to medium score

                    issue_description = issue.get("issue_description", "")
                    suggested_operation = issue.get("suggested_operation", {})
                    
                    # Compose suggestion from suggested_operation fields
                    op_type = suggested_operation.get("type", "")
                    target_id = suggested_operation.get("target_object_id", "")
                    condition = suggested_operation.get("condition", "")
                    
                    # Build suggestion sentence from operation details
                    suggestion_parts = []
                    # if op_type:
                    #     suggestion_parts.append(f"{op_type.lower()}")
                    # if target_id:
                    #     suggestion_parts.append(f"target object {target_id}")
                    if condition:
                        suggestion_parts.append(f"({condition})")
                    
                    suggestion = " ".join(suggestion_parts) if suggestion_parts else "consider addressing this issue"
                    
                    # Formulate a sentence from the obj analysis issue
                    action_sentence = f"Priority: {score}; {issue_description} for object {obj_id} ({obj_type}). Suggestion: {suggestion}."
                    
                    recommendation = {
                        "action": action_sentence
                    }
                    if int(score) > int(highest_priority_adjust):
                        highest_priority_adjust = int(score)
                        modification_actions = [recommendation]
        
        # Add object addition analysis (new format)
        # Process each category separately, sort by priority, and limit to 2 per category
        combo_actions = []
        bg_actions = []
        highest_priority_add = -1
        
        if "object_addition_analysis" in claude_analysis:
            addition_analysis = claude_analysis["object_addition_analysis"]
            # Process object_combos_analysis
            if "object_combos_analysis" in addition_analysis:
                for combo_item in addition_analysis["object_combos_analysis"]:
                    priority = int(combo_item.get("priority", 5))  # Default to medium priority
                    highest_priority_add = max(highest_priority_add, priority)
                    
                    combo_action = {
                    }
                    combo_action_str = ""
                    if len(combo_item.get("possible_object_combos", [])) > 0:
                        for object_combo_dict in combo_item.get("possible_object_combos", []):

                            new_object_type = object_combo_dict.get('new_object_type', '')
                            new_object_quantity = object_combo_dict.get('new_object_quantity', '')
                            new_object_placement_location = object_combo_dict.get('new_object_placement_location', '')
                            new_object_placement_guidance = object_combo_dict.get('new_object_placement_guidance', '')
                            new_object_priority = object_combo_dict.get('new_object_priority', '')
                            
                            combo_action_str += f"ADD {new_object_quantity} {new_object_type} on {new_object_placement_location} ({new_object_placement_guidance}); \n"

                    combo_action = {
                        "action": combo_action_str,
                    }    
                    combo_actions.append(combo_action)
            
            # Process background_objects_analysis
            if "background_objects_analysis" in addition_analysis:
                for bg_item in addition_analysis["background_objects_analysis"]:
                    priority = int(bg_item.get("priority", 5))  # Default to medium priority
                    highest_priority_add = max(highest_priority_add, priority)

                    new_background_object_type = bg_item.get("new_background_object_type", "")
                    new_background_object_quantity = bg_item.get("new_background_object_quantity", "")
                    new_background_object_placement_location = bg_item.get("new_background_object_placement_location", "")
                    new_background_object_placement_guidance = bg_item.get("new_background_object_placement_guidance", "")
                    priority = int(bg_item.get("priority", 5))  # Default to medium priority

                    bg_action_str = f"ADD {new_background_object_quantity} {new_background_object_type} on {new_background_object_placement_location} ({new_background_object_placement_guidance}); "
                    
                    bg_action = {
                        "action": bg_action_str,
                    }
                    
                    bg_actions.append(bg_action)
        
        # Sort each category by priority (descending - highest priority first) and take top 2
        combo_actions.sort(key=lambda x: x.get("priority", 0), reverse=True)
        bg_actions.sort(key=lambda x: x.get("priority", 0), reverse=True)
        
        # Take at most 2 from each category
        combo_actions = combo_actions
        bg_actions = bg_actions
        
        object_addition_actions = combo_actions + bg_actions
        object_addition_actions = {
            "actions": "Priority: "+str(highest_priority_add)+"; "+" ".join([action["action"] for action in object_addition_actions])
        }
        
        # Separate modification actions (REMOVE/REPLACE/MOVE) from existing analysis
        top_modifications = modification_actions[:max_recommendations] if max_recommendations > 0 else modification_actions
        
        # Combine object addition actions (all) with limited modification actions
        if propose_modifications:
            # Return all object additions + limited modifications
            # result["next_step"]["actions"] = [object_addition_actions] + top_modifications
            if int(highest_priority_adjust) > int(highest_priority_add):
                result["next_step"]["actions"] = top_modifications
            else:
                result["next_step"]["actions"] = [object_addition_actions]
        else:
            # Return only object additions
            result["next_step"]["actions"] = object_addition_actions
        
        

        return json.dumps(result, indent=2)
        
    except ImportError as e:
        return json.dumps({
            "success": False,
            "error": f"Missing required modules for room rendering: {str(e)}. Make sure nvdiffrast_rendering modules are available.",
            "room_id": room_id
        })
    except LLMError as e:
        return json.dumps({
            "success": False,
            "error": f"Anthropic API error during analysis: {str(e)}",
            "room_id": room_id
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Unexpected error in room semantic analysis: {str(e)}",
            "room_id": room_id
        })


# Shared code calls these by name: make it use this server's versions.
core.select_materials_for_rooms = select_materials_for_rooms
core.parse_robot_policy_requirements_for_scene_generation = parse_robot_policy_requirements_for_scene_generation
core.generate_room_layout = generate_room_layout
core.clear_layout = clear_layout
core.robot_task_feasibility_correction_for_room = robot_task_feasibility_correction_for_room
core.room_semantic_critic = room_semantic_critic

# MCP tools of this server: the shared ones, with these changes.
core.set_tool(parse_robot_policy_requirements_for_scene_generation)
core.set_tool(generate_room_layout)
core.set_tool(clear_layout)
core.set_tool(robot_task_feasibility_correction_for_room)
core.order_tools(['parse_robot_policy_requirements_for_scene_generation', 'generate_room_layout', 'get_current_layout', 'clear_layout', 'get_room_details', 'list_rooms', 'get_layout_from_json', 'place_objects_in_room', 'get_layout_save_dir', 'get_room_information', 'move_one_object_with_condition_in_room', 'robot_task_feasibility_correction_for_room'])


if __name__ == "__main__":
    # Clients should prefer server/mcp_stdio.py, which keeps stdout clean for the protocol.
    mcp.run(transport="stdio")
