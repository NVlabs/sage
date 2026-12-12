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
"""SAGE layout MCP server. Multi-room scenes (apartments, offices) from one text prompt.

Shared code and state live in layout_core.py; this file holds what differs."""
import layout_core as core
from layout_core import *  # noqa: F401,F403  (shared code; keeps this module's public names)
from layout_core import mcp
import asyncio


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
                        texture_map_pil_np = texture_map_pil_np[int(0.01 * texture_map_pil_np.shape[0]):int(0.99 * texture_map_pil_np.shape[0]), int(0.01 * texture_map_pil_np.shape[1]):int(0.99 * texture_map_pil_np.shape[1])]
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


async def get_material_descriptions_from_claude(floor_plan: FloorPlan) -> Dict[str, Dict[str, Dict[str, any]]]:
    """
    Use Claude API to get material descriptions for each room based on room type and context.
    
    Args:
        floor_plan: The floor plan containing rooms to get material descriptions for
        
    Returns:
        Dictionary mapping room_id to {
            'floor': {'description': str, 'color_palette': [[R, G, B], ...]},
            'wall': {'description': str, 'color_palette': [[R, G, B], ...]}
        }
    """
    try:
        # Check API key availability
        # Prepare room information for Claude
        room_info_list = []
        for room in floor_plan.rooms:
            room_info = {
                "id": room.id,
                "type": room.room_type,
                "area": room.dimensions.width * room.dimensions.length,
                "dimensions": f"{room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m"
            }
            room_info_list.append(room_info)
        
        # Create prompt for Claude
        prompt = f"""You are an interior design expert creating material descriptions for AI texture generation.

BUILDING: {floor_plan.building_style} | {floor_plan.description} | {floor_plan.total_area:.1f} sq m

ROOMS:
{chr(10).join([f"- {room['type']} (ID: {room['id']}): {room['dimensions']}, {room['area']:.1f} sq m" for room in room_info_list])}

TASK: Provide detailed visual descriptions for UV texture generation. Focus purely on visual appearance. Include:
- Specific colors, patterns, textures, surface finish (matte/glossy/textured)
- Material characteristics, grain patterns, surface details, lighting properties
- Color palette with 3-5 representative RGB values from the texture
- Consider room function and building style for appropriate material selection

IMPORTANT: Do NOT mention "floor" or "wall" in descriptions. Focus only on the material and visual properties (e.g., "white ceramic tiles" not "white ceramic tile floor", "light cream surface" not "light cream painted wall").

OUTPUT FORMAT:
```json
{{
    "room_id": {{
        "floor": {{
            "description": "Pure visual description: texture type, color, pattern, surface finish, material characteristics",
            "color_palette": [[R, G, B], [R, G, B], [R, G, B]]
        }},
        "wall": {{
            "description": "Pure visual description: texture type, color, pattern, surface finish, material characteristics",
            "color_palette": [[R, G, B], [R, G, B], [R, G, B]]
        }}
    }}
}}
```

EXAMPLES:
- Bathroom: 
```json
{{
    "floor": {{
        "description": "White ceramic tiles with subtle gray veining, glossy reflective finish, clean grout lines creating regular grid pattern",
        "color_palette": [[245, 245, 245], [220, 220, 220], [192, 192, 192], [180, 180, 180]]
    }},
    "wall": {{
        "description": "Crisp white surface, semi-gloss finish with smooth texture and moisture-resistant appearance",
        "color_palette": [[252, 252, 252], [248, 248, 248], [240, 240, 240]]
    }}
}}
```
- Kitchen: 
```json
{{
    "floor": {{
        "description": "Light oak hardwood planks with natural grain patterns, semi-gloss finish, honey tones with darker grain lines running lengthwise",
        "color_palette": [[218, 187, 134], [200, 168, 115], [168, 140, 95], [135, 110, 75], [95, 75, 50]]
    }},
    "wall": {{
        "description": "Soft off-white surface, eggshell finish with smooth texture and gentle light reflection, subtle warmth",
        "color_palette": [[250, 245, 235], [245, 240, 230], [240, 235, 225]]
    }}
}}
```
- Bedroom: 
```json
{{
    "floor": {{
        "description": "Medium brown oak with rich visible grain, satin finish, chocolate brown base with darker wood grain accents creating depth",
        "color_palette": [[139, 105, 70], [120, 90, 60], [100, 75, 50], [80, 60, 40]]
    }},
    "wall": {{
        "description": "Warm ivory surface, flat matte finish with fine texture, calming neutral tone with subtle undertones",
        "color_palette": [[245, 240, 220], [240, 235, 215], [235, 230, 210]]
    }}
}}
```
- Living Room: 
```json
{{
    "floor": {{
        "description": "Dark walnut hardwood with prominent grain patterns, semi-gloss finish, deep brown with black grain accents creating dramatic contrast",
        "color_palette": [[75, 55, 40], [60, 45, 35], [50, 38, 30], [40, 30, 22], [30, 22, 15]]
    }},
    "wall": {{
        "description": "Light cream surface, eggshell finish with smooth texture and subtle sheen, warm undertones throughout",
        "color_palette": [[248, 238, 215], [245, 235, 210], [240, 230, 205]]
    }}
}}
```

Focus on visual details for realistic AI texture generation."""

        # Call Claude API
        response = call_vlm(
            vlm_type="text",
            max_tokens=8000,
            temperature=0.5,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        
        response_text = response.content[0].text.strip()
        
        # Parse JSON response
        try:
            response_text = extract_json_from_response(response_text)
            if not response_text:
                raise ValueError("Could not extract JSON content from Claude response")
            
            
            material_descriptions = json.loads(response_text)
            
            # Validate the response structure
            validated_descriptions = {}
            for room in floor_plan.rooms:
                room_id = room.id
                if room_id in material_descriptions:
                    room_materials = material_descriptions[room_id]
                    if isinstance(room_materials, dict) and 'floor' in room_materials and 'wall' in room_materials:
                        # Handle new nested format with color_palette
                        floor_data = room_materials['floor']
                        wall_data = room_materials['wall']
                        
                        if isinstance(floor_data, dict) and isinstance(wall_data, dict):
                            # New format with description and color_palette
                            validated_descriptions[room_id] = {
                                'floor': {
                                    'description': str(floor_data.get('description', '')),
                                    'color_palette': floor_data.get('color_palette', [])
                                },
                                'wall': {
                                    'description': str(wall_data.get('description', '')),
                                    'color_palette': wall_data.get('color_palette', [])
                                }
                            }
                        else:
                            # Old format (backwards compatibility) - strings only
                            validated_descriptions[room_id] = {
                                'floor': {
                                    'description': str(floor_data),
                                    'color_palette': []
                                },
                                'wall': {
                                    'description': str(wall_data),
                                    'color_palette': []
                                }
                            }
                    else:
                        # Fallback based on room type
                        validated_descriptions[room_id] = get_default_material_description(room.room_type)
                else:
                    # Room not found in response, use default
                    validated_descriptions[room_id] = get_default_material_description(room.room_type)
            
            return validated_descriptions
            
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse Claude's material response as JSON: {e}")
            return {}
        
    except LLMError as e:
        print(f"Warning: Claude API error during material selection: {e}")
        return {}
    except Exception as e:
        print(f"Warning: Error during material description generation: {e}")
        return {}


def get_default_material_description(room_type: str) -> Dict[str, str]:
    """
    Get default material descriptions based on room type.
    
    Args:
        room_type: The type of room
        
    Returns:
        Dictionary with 'floor' and 'wall' material descriptions
    """
    room_type_lower = room_type.lower()
    
    if 'bathroom' in room_type_lower or 'bath' in room_type_lower:
        return {
            'floor': 'ceramic tile for water resistance',
            'wall': 'moisture-resistant painted drywall'
        }
    elif 'kitchen' in room_type_lower:
        return {
            'floor': 'durable ceramic tile',
            'wall': 'painted drywall'
        }
    elif 'bedroom' in room_type_lower:
        return {
            'floor': 'warm hardwood flooring',
            'wall': 'painted drywall for comfort'
        }
    elif 'living' in room_type_lower or 'lounge' in room_type_lower:
        return {
            'floor': 'hardwood flooring for elegance',
            'wall': 'painted drywall for versatility'
        }
    elif 'office' in room_type_lower or 'study' in room_type_lower:
        return {
            'floor': 'professional carpet or hardwood',
            'wall': 'painted drywall'
        }
    elif 'dining' in room_type_lower:
        return {
            'floor': 'hardwood flooring',
            'wall': 'painted drywall'
        }
    else:
        # Generic room
        return {
            'floor': 'hardwood flooring',
            'wall': 'painted drywall'
        }


async def enrich_input_text_with_architectural_details(input_text: str) -> str:
    """
    Use Claude API to enrich the user's input text with detailed architectural specifications.
    This function expands basic descriptions into comprehensive layout requirements including:
    - Floor plan structure (single/multiple rooms)
    - Spatial distribution and connections between rooms
    - Room locations, sizes, and functions
    - Door and window placement specifications
    
    Args:
        input_text: Original user input describing desired layout
        
    Returns:
        Enriched text with detailed architectural specifications
    """
    try:
        # Check API key availability
        # Create enrichment prompt
        enrichment_prompt = f"""You are an architectural consultant transforming basic room layout requests into detailed specifications.

USER REQUEST: {input_text.strip()}

TRANSFORM INTO DETAILED ARCHITECTURAL SPECIFICATION:

CONSTRAINTS:
- ALL ROOMS MUST BE RECTANGULAR with straight walls and 90° corners
- HALLWAYS ARE ROOMS: Treat as rectangular rooms with positions and connections
- Use qualitative size terms (large, compact, spacious) NOT exact dimensions

REQUIRED ELEMENTS:

1. LAYOUT STRUCTURE:
   - Single or multiple rooms
   - Overall pattern (linear, clustered, central corridor, open-plan)
   - Circulation strategy and room connections

2. ENTRANCE & CIRCULATION (if multiple rooms):
   - Main entrance location and connection point
   - Entry sequence (direct to main room vs. dedicated foyer)
   - Room-to-room connections via doors
   - Hallway rooms for complex circulation if needed

3. ROOM SPECIFICATIONS:
   - Each room: function, relative size, position, connections
   - Include hallway rooms with their own specs
   - Spatial relationships (adjacent, across from, etc.)

4. DOORS & WINDOWS:
   - Door placement for proper circulation
   - Window strategy for light and ventilation

EXAMPLES:
Single Room - Input: "single room home office"
Output: "ONLY ONE ROOM: Spacious rectangular home office with professional layout. Main entrance via standard door positioned for privacy from household traffic. Single large rectangular room with straight walls and 90° corners optimized for productivity. Two exterior windows on adjacent walls provide cross-ventilation and natural light throughout the day. Built-in storage along one wall maximizes floor space. Door placement allows easy access while maintaining work privacy."

Multi-Room - Input: "2 bedroom apartment" 
Output: "Modern 2-bedroom apartment with central hub circulation. Main entrance opens into living area entry zone. Living/dining area (medium rectangular room) serves as central hub connecting to: compact rectangular kitchen via wide opening, two medium rectangular bedrooms via doors, guest bathroom via door. Master bedroom connects to ensuite bathroom. Hub-and-spoke pattern maximizes efficiency and privacy. Each bedroom has exterior window, living area has large windows, kitchen has work area window."

Transform the request focusing on rectangular rooms, clear connections, and entrance strategy:"""

        # Call Claude API
        response = call_vlm(
            vlm_type="text",
            max_tokens=3000,
            temperature=0.3,
            messages=[
                {
                    "role": "user",
                    "content": enrichment_prompt
                }
            ]
        )
        
        enriched_text = response.content[0].text.strip()
        
        # Validate the response
        if not enriched_text or len(enriched_text) < len(input_text):
            print("Warning: Enrichment produced shorter text than input. Using original text.")
            return input_text
        
        # Basic validation - ensure enriched text contains key architectural terms
        architectural_keywords = [
            'room', 'door', 'window', 'dimension', 'meter', 'layout', 
            'connect', 'position', 'size', 'space'
        ]
        
        enriched_lower = enriched_text.lower()
        keyword_count = sum(1 for keyword in architectural_keywords if keyword in enriched_lower)
        
        if keyword_count < 5:  # Require at least 5 architectural keywords
            print("Warning: Enriched text may not contain sufficient architectural detail. Using original text.")
            return input_text
        
        print(f"✅ Successfully enriched input text: {len(input_text)} → {len(enriched_text)} characters", file=sys.stderr)
        return enriched_text
        
    except LLMError as e:
        print(f"Warning: Claude API error during input enrichment: {e}. Using original text.")
        return input_text
    except Exception as e:
        print(f"Warning: Error during input enrichment: {e}. Using original text.")
        return input_text


def generate_scene_requirements(input_text: str, rooms_info: List[Dict] = None) -> Dict[str, str]:
    """
    Generate scene requirements from text description using Claude Sonnet 4.
    Compatible with both single-room and multi-room layouts.
    
    Args:
        input_text: The original user input describing the layout
        rooms_info: Optional list of room information dicts with 'id' and 'type' keys.
                   If provided, generates requirements for each room separately.
                   If None, generates requirements for a single room.
    
    Returns:
        Dictionary mapping room_id to scene_requirements string.
        For single rooms, returns {"default": scene_requirements_string}
    """

    print(f"Generating scene requirements for the layout input {input_text}...", file=sys.stderr)
    
    # Determine if we're dealing with single or multiple rooms
    is_multi_room = rooms_info is not None and len(rooms_info) > 1
    
    if is_multi_room:
        print(f"🏠 Multi-room layout detected: generating requirements for {len(rooms_info)} rooms", file=sys.stderr)
        # Generate requirements for each room separately
        all_room_requirements = {}
        
        for room_info in rooms_info:
            room_id = room_info.get('id', 'unknown')
            room_type = room_info.get('type', 'room')
            room_dimensions = room_info.get('dimensions', 'medium-sized')
            
            print(f"  📝 Generating requirements for {room_type} ({room_id})...", file=sys.stderr)
            
            # Generate scene requirements for this specific room
            room_requirement = _generate_single_room_requirements(
                input_text, 
                room_type, 
                room_dimensions
            )
            
            all_room_requirements[room_id] = room_requirement
            print(f"  ✅ Generated {len(room_requirement)} characters for {room_type}", file=sys.stderr)
        
        print(f"✅ All scene requirements generated for {len(rooms_info)} rooms", file=sys.stderr)
        return all_room_requirements
    
    else:
        # Single room - use original logic
        print(f"🏠 Single room layout: generating requirements", file=sys.stderr)
        single_room_type = rooms_info[0].get('type', 'room') if rooms_info else None
        single_room_dimensions = rooms_info[0].get('dimensions', 'medium-sized') if rooms_info else 'medium-sized'
        
        scene_requirement = _generate_single_room_requirements(
            input_text,
            single_room_type,
            single_room_dimensions
        )
        
        return {"default": scene_requirement}


def _generate_single_room_requirements(input_text: str, room_type_hint: str = None, room_dimensions_hint: str = None) -> str:
    """
    Generate scene requirements for a single room.
    
    Args:
        input_text: The original user input
        room_type_hint: Optional hint about the room type
        room_dimensions_hint: Optional hint about room dimensions
    
    Returns:
        Scene requirements string for the room
    """
    scene_requirements = ""
    all_object_proposals = []
    room_size = ""
    room_type = ""
    style = ""
    overall_reasoning = []
    
    # Build the prompt with room-specific hints if available
    room_context = ""
    if room_type_hint:
        room_context += f"\nROOM TYPE HINT: This is a {room_type_hint}."
    if room_dimensions_hint:
        room_context += f"\nROOM SIZE HINT: The room dimensions are approximately {room_dimensions_hint}."
    
    prompt = f"""You are an interior design expert. Based on the room description, generate comprehensive scene requirements.

ROOM DESCRIPTION: {input_text}{room_context}

TASK: Generate initial scene requirements following the room description and including:
1. Room size description (e.g., large-sized, medium-sized, compact)
2. Explicit decoration style (should be style similar to modern and bright)
3. Object placement proposals listed by the importance from high to low with at least 20 diverse types of objects covering:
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
- object_proposals should be sorted by the sequence in object_importance_reasoning, from high to low importance.

Generate at least 20 diverse object proposals."""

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
        # Stage 0: Enrich the input text with Claude API to get more architectural details
        # print("🔍 Stage 0: Enriching input text with architectural details...", file=sys.stderr)
        # enriched_input_text = await enrich_input_text_with_architectural_details(input_text)
        
        # # Use enriched text for all subsequent stages
        # processing_text = enriched_input_text

        # Stage 1: Generate room structure first (needed to know how many rooms)
        room_structure_result = await generate_room_structure(input_text)
        room_structure_data = json.loads(room_structure_result)
        
        if not room_structure_data.get("success"):
            return room_structure_result  # Return the error from room structure generation
        
        # Stage 1.5: Generate scene requirements based on room structure
        print("🎨 Stage 1.5: Generating scene requirements for rooms...", file=sys.stderr)
        rooms_info = [
            {
                'id': room.id,
                'type': room.room_type,
                'dimensions': f"{room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m"
            }
            for room in core.current_layout.rooms
        ]
        scene_requirements_dict = generate_scene_requirements(input_text, rooms_info)
        print(f"✅ Scene requirements generated for {len(scene_requirements_dict)} room(s)", file=sys.stderr)
        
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

        # # Auto-correct door/window integrity issues if found
        # door_window_correction_method = "no_correction_needed"
        # if not door_window_integrity["valid"]:
        #     print(f"Door/window integrity issues found: {door_window_integrity['total_issues']} issues. Attempting automatic correction...", file=sys.stderr)
        #     print("door_window_integrity: ", door_window_integrity, file=sys.stderr)
        #     try:
        #         # Apply automatic door/window correction
        #         correction_result = correct_door_window_integrity(rooms_data_for_check)
                
        #         if correction_result["success"] and correction_result["guaranteed_integrity"]:
        #             # Update the current layout with corrected data
        #             corrected_layout_data = {
        #                 "building_style": current_layout.building_style,
        #                 "rooms": correction_result["corrected_rooms_data"]
        #             }
                    
        #             # Parse corrected layout into floor plan
        #             old_layout_id = current_layout.id
        #             corrected_floor_plan = parse_llm_response_to_floor_plan(
        #                 corrected_layout_data,
        #                 current_layout.created_from_text
        #             )
                    
        #             # Preserve metadata but update ID
        #             corrected_floor_plan.id = f"{old_layout_id}"
        #             corrected_floor_plan.description = current_layout.description
                    
        #             # Update global layout
        #             current_layout = corrected_floor_plan
                    
        #             # Update integrity status
        #             door_window_integrity = correction_result["final_integrity"]
        #             door_window_correction_method = "automatic_correction"
                    
        #             print(f"Door/window integrity automatically corrected: {correction_result['correction_summary']['total_corrections']} corrections applied", file=sys.stderr)
        #         else:
        #             door_window_correction_method = "correction_failed"
        #             print("Automatic door/window correction failed or incomplete", file=sys.stderr)
        #     except Exception as e:
        #         door_window_correction_method = "correction_failed"
        #         print(f"Door/window correction failed: {e}", file=sys.stderr)
        
        # Stage 5: Final validation
        # print("🏗️ Stage 5: Final validation...", file=sys.stderr)
        # final_validation_result = await validate_current_layout()
        # final_validation_data = json.loads(final_validation_result)

        # TODO save layout
        output_path = os.path.join(RESULTS_DIR, core.current_layout.id)
        os.makedirs(output_path, exist_ok=True)
        export_layout_to_json(core.current_layout, os.path.join(output_path, f"{core.current_layout.id}.json"))
        
        # record the number of calls for each room
        for room in core.current_layout.rooms:
            room_num_calls[room.id] = 0
        
        # Store scene requirements in policy_analysis (supports both single and multi-room)
        core.policy_analysis["scene_requirements"] = scene_requirements_dict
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
            "scene_recommendations": scene_requirements_dict,
        }
        
        return json.dumps(summary, indent=2)
        
    except Exception as e:
        return json.dumps({
            "success": False, 
            "error": f"Enhanced staged layout generation failed: {str(e)}"
        })


async def get_layout_from_json(json_file_path: str = "") -> str:
    """
    Load a room layout from JSON data and set it as the current layout.
    
    Args:
        json_file_path: Path to a JSON file containing layout data (optional)
        
    Note: json_file_path must be provided.
        
    Returns:
        JSON string containing information about the loaded layout
    """

    print(f"🔧 Starting get_layout_from_json for room: {json_file_path}", file=sys.stderr)
    
    try:
        # Validate input parameters
        if not json_file_path:
            return json.dumps({
                "success": False,
                "error": "json_file_path must be provided"
            })
        
        # Load JSON data

        if not json_file_path.endswith(".json"):
            layout_id = os.path.basename(json_file_path)
            json_file_path = os.path.join(json_file_path, f"{layout_id}.json")
        
        # Load from file
        try:
            with open(json_file_path, 'r') as f:
                layout_data = json.load(f)
        except FileNotFoundError:
            return json.dumps({
                "success": False,
                "error": f"JSON file not found: {json_file_path}"
            })
        except json.JSONDecodeError as e:
            return json.dumps({
                "success": False,
                "error": f"Invalid JSON format in file: {str(e)}"
            })
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": f"Error reading file: {str(e)}"
            })
       
        
        # Validate the JSON structure has required fields
        required_fields = ["id", "rooms", "total_area", "building_style", "description", "created_from_text"]
        missing_fields = [field for field in required_fields if field not in layout_data]
        if missing_fields:
            return json.dumps({
                "success": False,
                "error": f"Missing required fields in JSON data: {missing_fields}"
            })
        
        # Validate rooms structure
        if not isinstance(layout_data["rooms"], list) or len(layout_data["rooms"]) == 0:
            return json.dumps({
                "success": False,
                "error": "JSON data must contain a non-empty 'rooms' list"
            })
        
        # Convert JSON data back to FloorPlan object
        try:
            floor_plan = dict_to_floor_plan(layout_data)
            core.current_layout = floor_plan
            original_layout_id = core.current_layout.id
            core.current_layout.id = generate_unique_id("layout")
        except ValueError as e:
            return json.dumps({
                "success": False,
                "error": f"Failed to convert JSON data to FloorPlan: {str(e)}"
            })
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": f"Unexpected error during conversion: {str(e)}"
            })
        
        json_file_dir = os.path.dirname(json_file_path)
        new_json_file_dir = json_file_dir.replace(original_layout_id, core.current_layout.id)
        os.makedirs(new_json_file_dir, exist_ok=True)

        for object_src in ["objaverse", "materials", "generation"]:
            object_src_dir = os.path.join(json_file_dir, object_src)
            if os.path.exists(object_src_dir):
                # copy the object_src_dir to the current_layout.id/object_src
                shutil.copytree(object_src_dir, os.path.join(new_json_file_dir, object_src))

        # save the current_layout to the new_json_file_dir
        export_layout_to_json(core.current_layout, os.path.join(new_json_file_dir, f"{core.current_layout.id}.json"))

        # record the number of calls for each room
        for room in core.current_layout.rooms:
            room_num_calls[room.id] = 0

        await visualize_current_layout()
        
        # Return success response with layout summary
        summary = {
            "success": True,
            "source": "json_file",
            "source_path": json_file_path if json_file_path else None,
            "layout_id": core.current_layout.id,
            "num_rooms": len(core.current_layout.rooms),
            "layout_type": "single_room" if len(core.current_layout.rooms) == 1 else "multi_room",
            "total_area": core.current_layout.total_area,
            # "building_style": current_layout.building_style,
            # "description": current_layout.description,
            # "created_from_text": current_layout.created_from_text,
            # "rooms": [
            #     {
            #         "id": room.id,
            #         "type": room.room_type,
            #         "area": room.dimensions.width * room.dimensions.length,
            #         "dimensions": f"{room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m",
            #         "position": f"({room.position.x:.1f}, {room.position.y:.1f}, {room.position.z:.1f})",
            #         "doors": len(room.doors),
            #         "windows": len(room.windows),
            #         "walls": len(room.walls)
            #     } for room in current_layout.rooms
            # ],
            # "door_window_summary": {
            #     "total_doors": sum(len(room.doors) for room in current_layout.rooms),
            #     "total_windows": sum(len(room.windows) for room in current_layout.rooms),
            #     "total_walls": sum(len(room.walls) for room in current_layout.rooms)
            # }
        }
        
        if len(core.current_layout.rooms) == 1:
            summary["message"] = f"✅ Successfully loaded single room layout: {core.current_layout.rooms[0].room_type}"
        else:
            summary["message"] = f"✅ Successfully loaded multi-room layout with {len(core.current_layout.rooms)} rooms"
        
        summary["next_steps"] = [
            "Use 'validate_current_layout()' to check for any issues",
            "Use 'visualize_current_layout()' to generate visual representations",
            "Use 'list_rooms()' to see all rooms in the layout"
        ]
        
        return json.dumps(summary, indent=2)
        
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Unexpected error loading layout from JSON: {str(e)}"
        })


async def analyze_placement_operation(room: Room, placement_conditions: str) -> Dict[str, Any]:
    """
    Analyze placement conditions to determine the type of operation (add/remove/replace)
    """


    if not placement_conditions or not placement_conditions.strip():
        # No conditions specified - default to replace operation
        return {
            "operation_type": "replace",
            "objects_to_remove": [],
            "analysis": "No specific conditions provided, will replace all objects"
        }
    
    # Create analysis prompt for Claude
    existing_objects_info = []
    if room.objects:
        for obj in room.objects:
            existing_objects_info.append(f"- {obj.type} (ID: {obj.id})")
    
    existing_objects_text = "\n".join(existing_objects_info) if existing_objects_info else "- No existing objects"
    
    analysis_prompt = f"""You are an interior design assistant analyzing placement instructions for a {room.room_type}.

CURRENT ROOM STATE:
- Room Type: {room.room_type}
- Room Dimensions: {room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m
- Existing Objects in Room:
{existing_objects_text}

PLACEMENT CONDITIONS:
{placement_conditions.strip()}

TASK:
Analyze the placement conditions to determine what type of operation is requested:

1. "add" - Adding new objects while keeping existing ones (keywords: "add", "place additional", "also add", "include", "plus")
2. "remove" - Removing specific objects (keywords: "remove", "delete", "take away", "get rid of")
3. "replace" - Completely replacing all objects with new ones (keywords: "replace all", "new layout", "start fresh", or general placement without mentioning existing objects)

If it's a "remove" operation, identify which specific objects should be removed based on the conditions.

OUTPUT FORMAT:
Please respond with a JSON object in this exact format:

```json
{{
    "operation_type": "add|remove|replace",
    "analysis": "Brief explanation of your analysis",
    "objects_to_remove": ["object_id_1", "object_id_2"] // Only if operation_type is "remove"
}}
```

Examples:
- "add a desk and chair" → 
```json
{{"operation_type": "add", "analysis": "Adding furniture while keeping existing objects"}}
```
- "remove the old sofa" → 
```json
{{"operation_type": "remove", "analysis": "Removing specific furniture", "objects_to_remove": ["sofa_id"]}}
```
- "create a modern living room" → 
```json
{{"operation_type": "replace", "analysis": "Complete room redesign"}}
```

Analyze the conditions now:"""

    try:
        response = call_vlm(
            vlm_type="text",
            max_tokens=3000,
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
            # Handle markdown code blocks
            response_text = extract_json_from_response(response_text)
            if not response_text:
                raise ValueError("Could not extract JSON content from Claude response")
            
            
            analysis_result = json.loads(response_text)
            
            # Validate the result
            if "operation_type" not in analysis_result:
                analysis_result["operation_type"] = "replace"
            if "analysis" not in analysis_result:
                analysis_result["analysis"] = "Analysis completed"
            if "objects_to_remove" not in analysis_result:
                analysis_result["objects_to_remove"] = []
                
            return analysis_result
            
        except json.JSONDecodeError:
            # Fallback parsing from text
            if any(keyword in placement_conditions.lower() for keyword in ["add", "place additional", "also add", "include"]):
                return {"operation_type": "add", "analysis": "Detected add operation from keywords", "objects_to_remove": []}
            elif any(keyword in placement_conditions.lower() for keyword in ["remove", "delete", "take away", "get rid of"]):
                return {"operation_type": "remove", "analysis": "Detected remove operation from keywords", "objects_to_remove": []}
            else:
                return {"operation_type": "replace", "analysis": "Default to replace operation", "objects_to_remove": []}
    
    except Exception as e:
        print(f"Error in analyze_placement_operation: {e}")
        return {"operation_type": "replace", "analysis": f"Error during analysis: {e}", "objects_to_remove": []}


async def place_objects_in_room(room_id: str = "", placement_conditions: str = ""):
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
    
    try:
        print(f"✅ Room found: {room.room_type} with {len(room.objects)} existing objects", file=sys.stderr)
        
        # Check if API key is available
        print("🔑 API key validated - preparing room information for Claude", file=sys.stderr)
        
        # Analyze placement conditions to determine operation type (add/remove/replace)
        print("🔍 Analyzing placement conditions to determine operation type...", file=sys.stderr)
        operation_analysis = await analyze_placement_operation(room, placement_conditions)
        print(f"📊 Operation analysis complete - Type: {operation_analysis['operation_type']}", file=sys.stderr)
        
        # Prepare room information for Claude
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
        
        # Skip Claude API call for removal operations since no objects need to be recommended
        if operation_analysis["operation_type"] == "remove":
            print("🗑️ Skipping Claude API call for removal operation - no object recommendations needed", file=sys.stderr)
            claude_recommendations = {}
        else:
            # Create prompt for Claude
            if placement_conditions and placement_conditions.strip():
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

Focus on physical details for 3D generation."""
            else:
                prompt = f"""Recommend essential objects for {room.room_type} ({room.dimensions.width:.1f}m × {room.dimensions.length:.1f}m × {room.dimensions.height:.1f}m).

Room Context:
- Existing Objects: {chr(10).join([f"  {i+1}. {obj['type']} (ID: {obj['id']}) - {obj['dimensions']['width']:.1f}×{obj['dimensions']['length']:.1f}×{obj['dimensions']['height']:.1f}m at ({obj['position']['x']:.1f},{obj['position']['y']:.1f},{obj['position']['z']:.1f})" for i, obj in enumerate(room_info['existing_objects'])]) if room.objects else "None"}
- Doors/Windows: {len(room.doors)} doors, {len(room.windows)} windows

PLACEMENT TARGET RULES:
- "floor": placing on the ground/floor (includes against walls, in corners, or anywhere on floor surface)
- "wall": ONLY for objects that are attached/mounted directly on the wall (like wall shelves, paintings, wall-mounted TVs)
- "object_id": placing onto/on top of a specific existing object

EXAMPLES:
- "add table against the wall" → "floor" (table sits on floor, positioned near wall)
- "add sofa to corner" → "floor" (sofa sits on floor in corner)
- "add chair/stool near/beside/in front of the table" → "floor" (chair sits on floor near the table)
- "add picture on wall" → "wall" (picture is mounted on wall)
- "add lamp on table" → use table's object_id (lamp goes on top of table)

OBJECT RESTRICTIONS:
DO NOT recommend: rugs, mats, windows, doors, curtains, ceiling objects (already installed)

SINGLE OBJECT RULE:
Each recommendation must be for exactly ONE individual object, not sets or groups of objects.
Use basic object names like "chair", "table", "lamp", "desk", "sofa" - NOT composite names like "readingset", "workstation", "dinette", "seatinggroup".

Return JSON with format:
```json
{{
    "objectname (simple basic object name)": {{
        "description": "Physical characteristics only",
        "location": "floor|wall|existing_object_id (must be exactly ONE existing object ID string; not a list; cannot be empty)", 
        "size": [length_cm, width_cm, height_cm],
        "quantity": 1,
        "variance_type": "same",
        "place_guidance": "Placement instructions"
    }}
}}
```

Focus on physical details for 3D generation."""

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
            print(f"✅ Claude API response received ({len(response_text)} characters)", file=sys.stderr)
            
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
            # For remove-only operations, remaining objects are what we need to place
            all_objects_to_place = room.objects.copy()
        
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

            # Combine with existing objects for add operations
            all_objects_to_place = objects_to_keep + selected_objects
        elif operation_analysis["operation_type"] == "remove" and not room.objects:
            # If all objects were removed, no objects to place
            all_objects_to_place = []

        # Calculate summary statistics
        total_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list)
        floor_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list if obj_data["location"] == "floor")
        wall_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list if obj_data["location"] == "wall")
        existing_object_ids = [obj.id for obj in room.objects]
        on_object_objects = sum(obj_data["quantity"] for obj_data in updated_recommendation_list if obj_data["location"] in existing_object_ids)

        # Place all objects (existing + new) using the DFS solver
        if all_objects_to_place:
            print(f"🎯 Placing {len(all_objects_to_place)} objects using DFS solver...", file=sys.stderr)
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


async def move_one_object_with_condition_in_room(room_id: str = "", condition: str = ""):
    """
    Intelligently move exactly ONE object in a room based on a targeted condition or instruction.
    After the movement, it uses semantic and physics critic to analyze the room design quality and get improvement suggestions.
    
    USE THIS WHEN:
    - Moving a specific object to a new location (floor, wall, or on top of another object)
    - Repositioning existing furniture with spatial constraints
    - Reorienting objects with specific facing directions
    - Adjusting object placement relative to other objects or room features
    
    Note: Condition must follow the format specified below with object_id and location
    
    DO NOT USE for:
    - Adding new objects (use add_one_object_with_condition_in_room instead)
    - Removing objects (use place_objects_in_room instead)
    - Complete room reorganization (use other layout tools)
    
    This tool uses intelligent condition analysis to:
    1. Identify which object needs to be moved from the user's description
    2. Understand the target location and spatial requirements
    3. Find optimal new placement using Claude's visual analysis and constraint system
    4. Move the object with collision avoidance and architectural correctness

    [Important] Format and Examples of Condition:

    Format:
    Move [object_type] (object_id: [object_id]) to [floor|wall|on top of object_id], [spatial_relationships with other objects or wall (window and door not supported)]
    
    Components:
    - object_type: Type of object to move (e.g., chair, desk, sofa)
    - object_id: Unique identifier of the object
    - location: Must be one of: 'floor', 'wall', or an existing object_id
    - spatial_relationships: Positioning relative to other objects or wall (window and door not supported)
    Preferred relative relationship with other objects: near/far, in front/side/left/right/around, center aligned, face to/face same as, on top of, above. (other relationships are hard to parse in the tool)
    
    Examples:
    1. Move chair (object_id: chair_001) to floor, facing and aligned with the desk.
    2. Move desk (object_id: desk_002) to floor, against the wall.
    3. Move lamp (object_id: lamp_003) to on top of desk_002.
    4. Move picture (object_id: picture_004) to wall, above the sofa.
    5. Move sofa (object_id: sofa_005) to floor, facing the coffee table.
    
    Args:
        room_id: The ID of the room containing the object to move
        condition: Movement instruction that MUST follow the format above.
                  Format: Move [object_type] (object_id: [object_id]) to [location] with [spatial_relationships]
        
    Returns:
        JSON string containing the movement result, object details, and movement reasoning
    """
    
    print(f"🔧 Starting move_one_object_with_condition_in_room for room: {room_id}", file=sys.stderr)
    print(f"📝 Movement condition: {condition}", file=sys.stderr)
    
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
    
    if not condition or not condition.strip():
        print("❌ Condition parameter missing or empty", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": "condition parameter is required and cannot be empty"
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
    
    # Check if room has any objects to move
    if not room.objects:
        print(f"❌ No objects found in {room.room_type} to move", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"No objects found in {room.room_type} to move",
            "room_id": room_id
        })
    
    try:
        print(f"✅ Room found: {room.room_type} with {len(room.objects)} objects", file=sys.stderr)
        
        # Import the object movement planner functions
        from objects.object_movement_planner import (
            analyze_object_to_move_from_condition,
            get_movement_location_from_claude,
            move_object
        )
        
        # Step 1: Analyze the condition to identify which object to move and movement intent
        print("🔍 Step 1: Analyzing condition to identify object to move...", file=sys.stderr)
        analysis_result = await analyze_object_to_move_from_condition(room, core.current_layout, condition)
        # print(f"analysis_result: {analysis_result}", file=sys.stderr)
        
        if not analysis_result.get("success"):
            print(f"❌ Movement condition analysis failed: {analysis_result.get('error', 'Unknown error')}", file=sys.stderr)
            return json.dumps({
                "success": False,
                "error": f"Failed to analyze movement condition: {analysis_result.get('error', 'Unknown error')}",
                "room_id": room_id,
                "condition": condition.strip(),
                "available_objects": [{"id": obj.id, "type": obj.type} for obj in room.objects]
            })
        
        # Step 2: Find the object to move
        object_to_move_id = analysis_result["object_to_move"]["id"]
        print(f"🔍 Step 2: Finding object to move - ID: {object_to_move_id}", file=sys.stderr)
        object_to_move = next((obj for obj in room.objects if obj.id == object_to_move_id), None)
        
        if object_to_move is None:
            print(f"❌ Object {object_to_move_id} not found in room", file=sys.stderr)
            return json.dumps({
                "success": False,
                "error": f"Object {object_to_move_id} not found in room",
                "room_id": room_id,
                "condition": condition.strip(),
                "analysis_result": analysis_result
            })
        
        print(f"✅ Object found: {object_to_move.type} ({object_to_move.id})", file=sys.stderr)
        
        # Step 3: Get movement location from Claude with visualization
        print("🎯 Step 3: Getting movement location from Claude...", file=sys.stderr)
        movement_intent = analysis_result["movement_intent"]
        movement_target_location = analysis_result["movement_target_location"]
        movement_result = await get_movement_location_from_claude(room, core.current_layout, object_to_move, movement_intent, movement_target_location)
        
        if not movement_result.get("success"):
            print(f"❌ Movement location determination failed: {movement_result.get('error', 'Unknown error')}", file=sys.stderr)
            return json.dumps({
                "success": False,
                "error": f"Failed to determine movement location: {movement_result.get('error', 'Unknown error')}",
                "movement_error_details": movement_result,
                "room_id": room_id,
                "condition": condition.strip(),
                "object_info": {
                    "id": object_to_move.id,
                    "type": object_to_move.type,
                    "current_position": {
                        "x": object_to_move.position.x,
                        "y": object_to_move.position.y,
                        "z": object_to_move.position.z
                    }
                },
                "analysis_result": analysis_result
            })
        
        print("✅ Movement location determined successfully", file=sys.stderr)

        # Step 4: Move the object using MovementFloorSolver
        print("🎯 Step 4: Moving object using MovementFloorSolver...", file=sys.stderr)
        # print(f"🔍 Movement result: {movement_result}", file=sys.stderr)
        updated_room_objects, updated_layout, movement_info = await move_object(
            room, core.current_layout, object_to_move, movement_result, movement_target_location
        )
        # print("movement_info: ", movement_info, file=sys.stderr)
        
        if not movement_info.get("success"):
            print(f"❌ Object movement failed: {movement_info.get('error', 'Unknown error')}", file=sys.stderr)
            return json.dumps({
                "success": False,
                "error": f"Failed to move object: {movement_info.get('error', 'Unknown error')}",
            })
        
        print(f"✅ Object movement successful - {object_to_move.type} moved in room", file=sys.stderr)
        
        # Update global layout
        core.current_layout = updated_layout
        
        # Export updated layout to JSON
        print("💾 Saving updated layout to JSON...", file=sys.stderr)
        output_path = Path(RESULTS_DIR) / f"{core.current_layout.id}"
        os.makedirs(str(output_path), exist_ok=True)
        export_layout_to_json(core.current_layout, output_path / f"{core.current_layout.id}.json")
        
        # Prepare success response
        room_num_calls[room_id] += 1
        result = {
            "success": True,
            "message": f"✅ Successfully moved {object_to_move.type} in {room.room_type}",
            "room_id": room_id,
            "room_type": room.room_type,
            # "scene_recommendations": policy_analysis["scene_requirements"],
            "object_moved": {
                "id": object_to_move.id,
                "type": object_to_move.type,
                "description": object_to_move.description,
                "dimensions": {
                    "width": object_to_move.dimensions.width,
                    "length": object_to_move.dimensions.length,
                    "height": object_to_move.dimensions.height
                },
                "old_position": movement_info["object_moved"]["old_position"],
                "new_position": movement_info["object_moved"]["new_position"],
                "old_rotation": movement_info["object_moved"]["old_rotation"],
                "new_rotation": movement_info["object_moved"]["new_rotation"],
                "source": object_to_move.source,
                "source_id": object_to_move.source_id
            },
            "child_objects_removed_infomation": get_child_objects_removed_reminder(movement_info["child_objects_removed"]),
            "condition_analyzed": condition.strip(),

        }
        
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
                semantic_critic_result = await room_semantic_critic(
                    room_id, 
                    current_action_condition=condition.strip(),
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
                with open(temp_path, 'rb') as img_file:
                    image_data = img_file.read()
                
                # Clean up temporary file
                os.unlink(temp_path)
                
                # Create Image object for MCP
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
        
    except ImportError as e:
        print(f"❌ ImportError: {str(e)}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Missing required modules for object movement: {str(e)}",
            "room_id": room_id
        })
    except Exception as e:
        print(f"❌ Unexpected error in move_one_object_with_condition_in_room: {str(e)}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Unexpected error in move_one_object_with_condition_in_room: {str(e)}",
            "room_id": room_id,
            "condition": condition.strip()
        })


async def place_objects_in_room_multiroom(room_conditions: List[Dict[str, str]]) -> str:
    """
    Place objects in multiple rooms simultaneously in parallel.
    
    This tool executes place_objects_in_room operations on multiple rooms at the same time,
    which is much more efficient than calling place_objects_in_room sequentially for each room.
    All room operations run in parallel and return when all are complete.
    
    OPERATION MODES (same as place_objects_in_room):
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
    - Adding/moving just one specific object per room (use add_one_object_with_condition_in_room)
    - Moving existing objects (use move_one_object_with_condition_in_room_multiroom)
    - Precise single-object placement requirements
    - wanted to reorganize the existing furniture, not replace it with completely new items

    After each operation, it uses semantic and physics critic to analyze the room design quality and get improvement suggestions.
    
    Args:
        room_conditions: List of dictionaries, each containing:
            - "room_id": The ID of the room to furnish/modify
            - "condition": Text describing the operation and requirements
            
    CONDITION FORMAT AND EXAMPLES (for each room):
    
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
            
    Example input:
        [
            {
                "room_id": "room_12345678", 
                "condition": "add essential furniture for a teenager bedroom: desk against wall, chair facing desk, bed in corner"
            },
            {
                "room_id": "room_87654321", 
                "condition": "design a modern minimalist living room with gray sofa against wall, glass coffee table in front of sofa"
            },
            {
                "room_id": "room_11111111",
                "condition": "remove the old armchair and side table"
            }
        ]
    
    Returns:
        JSON string containing:
        - success: Overall operation status
        - total_rooms: Number of rooms processed
        - successful_rooms: Count of successfully processed rooms
        - failed_rooms: Count of failed room operations
        - results: List of individual results from each room operation, each containing:
            * List of objects placed/removed/replaced
            * Operation type performed (add/remove/replace)
            * Summary of changes made to the room
            * Details about object selection and placement reasoning
            * Physics critic analysis results
            * Semantic critic analysis results
    """
    
    print(f"🔧 Starting place_objects_in_room_multiroom for {len(room_conditions)} rooms", file=sys.stderr)
    
    if core.current_layout is None:
        return json.dumps({
            "success": False,
            "error": "No layout has been generated yet. Use 'generate_room_layout()' first."
        })
    
    if not room_conditions or len(room_conditions) == 0:
        return json.dumps({
            "success": False,
            "error": "room_conditions parameter is required and must contain at least one room"
        })
    
    # Validate input format
    for i, item in enumerate(room_conditions):
        if not isinstance(item, dict):
            return json.dumps({
                "success": False,
                "error": f"Item {i} in room_conditions must be a dictionary with 'room_id' and 'condition' keys"
            })
        if "room_id" not in item or "condition" not in item:
            return json.dumps({
                "success": False,
                "error": f"Item {i} in room_conditions must contain both 'room_id' and 'condition' keys"
            })
    
    try:
        # Execute all operations in parallel
        print(f"🚀 Executing {len(room_conditions)} place_objects_in_room operations in parallel...", file=sys.stderr)
        tasks = []
        for item in room_conditions:
            room_id = item.get("room_id", "")
            condition = item.get("condition", "")
            print(f"  📝 Room {room_id}: {condition[:100]}...", file=sys.stderr)
            tasks.append(place_objects_in_room(room_id, condition))
        
        # Wait for all operations to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        print(f"✅ All {len(room_conditions)} operations completed", file=sys.stderr)
        
        # Process results
        processed_results = []
        successful_count = 0
        failed_count = 0
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"❌ Room {room_conditions[i].get('room_id')} failed with exception: {str(result)}", file=sys.stderr)
                processed_results.append({
                    "room_id": room_conditions[i].get("room_id", "unknown"),
                    "success": False,
                    "error": str(result)
                })
                failed_count += 1
            else:
                # Parse the JSON string result
                try:
                    parsed_result = json.loads(result)
                    processed_results.append(parsed_result)
                    if parsed_result.get("success", False):
                        successful_count += 1
                        print(f"✅ Room {room_conditions[i].get('room_id')} completed successfully", file=sys.stderr)
                    else:
                        failed_count += 1
                        print(f"⚠️ Room {room_conditions[i].get('room_id')} completed with errors", file=sys.stderr)
                except json.JSONDecodeError:
                    print(f"❌ Room {room_conditions[i].get('room_id')} returned invalid JSON", file=sys.stderr)
                    processed_results.append({
                        "room_id": room_conditions[i].get("room_id", "unknown"),
                        "success": False,
                        "error": "Failed to parse result"
                    })
                    failed_count += 1
        
        print(f"📊 Summary: {successful_count} successful, {failed_count} failed out of {len(room_conditions)} total", file=sys.stderr)
        
        # Collect all objects per room
        all_objects_per_room = {}
        for room in core.current_layout.rooms:
            all_objects_per_room[room.id] = get_object_description_list(room.objects)
        
        return json.dumps({
            "success": True,
            "total_rooms": len(room_conditions),
            "successful_rooms": successful_count,
            "failed_rooms": failed_count,
            "all_objects_per_room": all_objects_per_room,
            "results": processed_results,
        }, indent=2)
        
    except Exception as e:
        print(f"❌ Unexpected error in place_objects_in_room_multiroom: {str(e)}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Unexpected error in place_objects_in_room_multiroom: {str(e)}"
        })


async def move_one_object_with_condition_in_room_multiroom(room_conditions: List[Dict[str, str]]) -> str:
    """
    Move objects in multiple rooms simultaneously in parallel.
    
    This tool executes move_one_object_with_condition_in_room operations on multiple rooms at the same time,
    which is much more efficient than calling move_one_object_with_condition_in_room sequentially for each room.
    All room operations run in parallel and return when all are complete.
    
    After each movement, it uses semantic and physics critic to analyze the room design quality and get improvement suggestions.
    
    USE THIS WHEN:
    - Moving specific objects to new locations in multiple rooms (floor, wall, or on top of another object)
    - Repositioning existing furniture with spatial constraints across rooms
    - Reorienting objects with specific facing directions in multiple rooms
    - Adjusting object placement relative to other objects or room features in multiple rooms
    
    Note: Each condition must follow the format specified below with object_id and location
    
    DO NOT USE for:
    - Adding new objects (use place_objects_in_room_multiroom instead)
    - Removing objects (use place_objects_in_room_multiroom with REMOVE mode)
    - Complete room reorganization (use other layout tools)
    
    This tool uses intelligent condition analysis to:
    1. Identify which object needs to be moved from the user's description
    2. Understand the target location and spatial requirements
    3. Find optimal new placement using Claude's visual analysis and constraint system
    4. Move the object with collision avoidance and architectural correctness
    
    Each room operation:
    - Moves exactly ONE object per room
    - Supports floor, wall, or on-top-of-object placement
    - Includes intelligent condition analysis and collision avoidance
    
    Args:
        room_conditions: List of dictionaries, each containing:
            - "room_id": The ID of the room containing the object to move
            - "condition": Movement instruction that MUST follow the format below
            
    [Important] CONDITION FORMAT AND EXAMPLES (for each room):
    
    Format:
    Move [object_type] (object_id: [object_id]) to [floor|wall|on top of object_id], [spatial_relationships with other objects or wall (window and door not supported)]
    
    Components:
    - object_type: Type of object to move (e.g., chair, desk, sofa)
    - object_id: Unique identifier of the object (MUST be exact ID from room)
    - location: Must be one of: 'floor', 'wall', or an existing object_id
    - spatial_relationships: Positioning relative to other objects or wall (window and door not supported)
      Preferred relative relationship with other objects: near/far, in front/side/left/right/around, center aligned, face to/face same as, on top of, above. (other relationships are hard to parse in the tool)
    
    Examples:
    1. Move chair (object_id: chair_001) to floor, facing and aligned with the desk.
    2. Move desk (object_id: desk_002) to floor, against the wall.
    3. Move lamp (object_id: lamp_003) to on top of desk_002.
    4. Move picture (object_id: picture_004) to wall, above the sofa.
    5. Move sofa (object_id: sofa_005) to floor, facing the coffee table.
    6. Move table (object_id: table_006) to floor, near the window and left of the bed.
            
    Example input:
        [
            {
                "room_id": "room_12345678",
                "condition": "Move chair (object_id: chair_001) to floor, facing and aligned with the desk_002"
            },
            {
                "room_id": "room_87654321",
                "condition": "Move lamp (object_id: lamp_003) to on top of desk_002"
            },
            {
                "room_id": "room_11111111",
                "condition": "Move sofa (object_id: sofa_005) to floor, against the wall and facing coffee_table_001"
            }
        ]
    
    Returns:
        JSON string containing:
        - success: Overall operation status
        - total_rooms: Number of rooms processed
        - successful_rooms: Count of successfully processed rooms
        - failed_rooms: Count of failed room operations
        - results: List of individual results from each room operation, each containing:
            * Movement result and object details
            * Old and new position/rotation
            * Child objects removed information (if any objects were on top)
            * Condition analyzed
            * Physics critic analysis results
            * Semantic critic analysis results
    """
    
    print(f"🔧 Starting move_one_object_with_condition_in_room_multiroom for {len(room_conditions)} rooms", file=sys.stderr)
    
    if core.current_layout is None:
        return json.dumps({
            "success": False,
            "error": "No layout has been generated yet. Use 'generate_room_layout()' first."
        })
    
    if not room_conditions or len(room_conditions) == 0:
        return json.dumps({
            "success": False,
            "error": "room_conditions parameter is required and must contain at least one room"
        })
    
    # Validate input format
    for i, item in enumerate(room_conditions):
        if not isinstance(item, dict):
            return json.dumps({
                "success": False,
                "error": f"Item {i} in room_conditions must be a dictionary with 'room_id' and 'condition' keys"
            })
        if "room_id" not in item or "condition" not in item:
            return json.dumps({
                "success": False,
                "error": f"Item {i} in room_conditions must contain both 'room_id' and 'condition' keys"
            })
    
    try:
        # Execute all operations in parallel
        print(f"🚀 Executing {len(room_conditions)} move_one_object_with_condition_in_room operations in parallel...", file=sys.stderr)
        tasks = []
        for item in room_conditions:
            room_id = item.get("room_id", "")
            condition = item.get("condition", "")
            print(f"  📝 Room {room_id}: {condition[:100]}...", file=sys.stderr)
            tasks.append(move_one_object_with_condition_in_room(room_id, condition))
        
        # Wait for all operations to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        print(f"✅ All {len(room_conditions)} operations completed", file=sys.stderr)
        
        # Process results
        processed_results = []
        successful_count = 0
        failed_count = 0
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"❌ Room {room_conditions[i].get('room_id')} failed with exception: {str(result)}", file=sys.stderr)
                processed_results.append({
                    "room_id": room_conditions[i].get("room_id", "unknown"),
                    "success": False,
                    "error": str(result)
                })
                failed_count += 1
            else:
                # Parse the JSON string result
                try:
                    parsed_result = json.loads(result)
                    processed_results.append(parsed_result)
                    if parsed_result.get("success", False):
                        successful_count += 1
                        print(f"✅ Room {room_conditions[i].get('room_id')} completed successfully", file=sys.stderr)
                    else:
                        failed_count += 1
                        print(f"⚠️ Room {room_conditions[i].get('room_id')} completed with errors", file=sys.stderr)
                except json.JSONDecodeError:
                    print(f"❌ Room {room_conditions[i].get('room_id')} returned invalid JSON", file=sys.stderr)
                    processed_results.append({
                        "room_id": room_conditions[i].get("room_id", "unknown"),
                        "success": False,
                        "error": "Failed to parse result"
                    })
                    failed_count += 1
        
        print(f"📊 Summary: {successful_count} successful, {failed_count} failed out of {len(room_conditions)} total", file=sys.stderr)
        
        # Collect all objects per room
        all_objects_per_room = {}
        for room in core.current_layout.rooms:
            all_objects_per_room[room.id] = get_object_description_list(room.objects)
        
        return json.dumps({
            "success": True,
            "total_rooms": len(room_conditions),
            "successful_rooms": successful_count,
            "failed_rooms": failed_count,
            "all_objects_per_room": all_objects_per_room,
            "results": processed_results,
        }, indent=2)
        
    except Exception as e:
        print(f"❌ Unexpected error in move_one_object_with_condition_in_room_multiroom: {str(e)}", file=sys.stderr)
        return json.dumps({
            "success": False,
            "error": f"Unexpected error in move_one_object_with_condition_in_room_multiroom: {str(e)}"
        })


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
        # existing_objects_description = get_object_description_list(room.objects, add_object_descendants=True)
        # existing_objects_description = [f"Object {i+1}: {desc}" for i, desc in enumerate(existing_objects_description)]
        # existing_objects_description = "\n".join(existing_objects_description)
        # existing_objects_description = dict2str(get_object_description_list_with_relation(room.objects))

        # Build optional sections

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
                    
                    # combo_action = {
                    #     "type": "object_combo",
                    #     "object_id": combo_item.get("object_id", ""),
                    #     "possible_object_combos": combo_item.get("possible_object_combos", []),
                    #     "priority": priority,
                    #     "suggested_operation": {
                    #         "type": "ADD",
                    #         "operation_guidance": "call place_objects_in_room(room_id, condition) to add the object",
                    #     }
                    # }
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
        # modification_actions = []
        # for action in result["next_step"]["actions"]:
        #     operation_type = action.get("suggested_operation", {}).get("type", "")
        #     if operation_type in ["REMOVE", "REPLACE", "MOVE"]:
        #         modification_actions.append(action)
        
        # Sort modification actions by score (descending)
        # modification_actions.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        # Apply max_recommendations limit only to modification actions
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
        
        # Sort by priority (for additions) or score (for modifications), both in descending order
        # result["next_step"]["actions"].sort(key=lambda x: x.get("priority", x.get("score", 0)), reverse=True)
        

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
core.get_material_descriptions_from_claude = get_material_descriptions_from_claude
core.get_default_material_description = get_default_material_description
core.enrich_input_text_with_architectural_details = enrich_input_text_with_architectural_details
core.generate_scene_requirements = generate_scene_requirements
core._generate_single_room_requirements = _generate_single_room_requirements
core.generate_room_layout = generate_room_layout
core.get_layout_from_json = get_layout_from_json
core.analyze_placement_operation = analyze_placement_operation
core.place_objects_in_room = place_objects_in_room
core.move_one_object_with_condition_in_room = move_one_object_with_condition_in_room
core.place_objects_in_room_multiroom = place_objects_in_room_multiroom
core.move_one_object_with_condition_in_room_multiroom = move_one_object_with_condition_in_room_multiroom
core.room_semantic_critic = room_semantic_critic

# MCP tools of this server: the shared ones, with these changes.
core.set_tool(generate_room_layout)
core.set_tool(get_layout_from_json)
core.set_tool(place_objects_in_room_multiroom)
core.set_tool(move_one_object_with_condition_in_room_multiroom)
core.remove_tool("move_one_object_with_condition_in_room")
core.remove_tool("place_objects_in_room")
core.order_tools(['generate_room_layout', 'get_current_layout', 'get_room_details', 'list_rooms', 'get_layout_from_json', 'get_layout_save_dir', 'get_room_information', 'place_objects_in_room_multiroom', 'move_one_object_with_condition_in_room_multiroom'])


if __name__ == "__main__":
    # Clients should prefer server/mcp_stdio.py, which keeps stdout clean for the protocol.
    mcp.run(transport="stdio")
