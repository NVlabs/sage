# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP client that lets an LLM agent drive the SAGE server's tools.

The agent model is the ``agent`` role in ``configs/models.json`` (Claude via the Anthropic
SDK, or any OpenAI-compatible endpoint: OpenAI, Gemini, vLLM, ...). Override it with
``SAGE_MODEL_AGENT=provider:model``. Entry point: ``client/generate.py``.
"""
import base64
import json
import os
import sys
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from log import save_chat_log_html

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVER_DIR = os.path.join(REPO_ROOT, "server")
sys.path.insert(0, REPO_ROOT)
from sage_llm import LLMError, chat, get_role  # noqa: E402

try:
    from PIL import Image
    import io
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string"""
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def resize_and_encode_image(image_path: str, max_size: tuple = (512, 512)) -> tuple:
    """Resize image and encode to base64 for logging
    
    Args:
        image_path: Path to image file
        max_size: Maximum dimensions (width, height) for resized image
    
    Returns:
        tuple: (base64_string, original_size, resized_size, file_size)
    """
    if not PIL_AVAILABLE:
        # Fallback: just encode original image
        base64_str = encode_image_to_base64(image_path)
        file_size = os.path.getsize(image_path)
        return base64_str, (0, 0), (0, 0), file_size
    
    try:
        # Open and get original size
        with Image.open(image_path) as img:
            original_size = img.size
            file_size = os.path.getsize(image_path)
            
            # Convert to RGB if necessary (for PNG with transparency, etc.)
            if img.mode in ('RGBA', 'LA', 'P'):
                # Create white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize maintaining aspect ratio
            img.thumbnail(max_size, Image.Resampling.LANCZOS)
            resized_size = img.size
            
            # Encode resized image to base64
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85, optimize=True)
            buffer.seek(0)
            base64_str = base64.b64encode(buffer.read()).decode('utf-8')
            
            return base64_str, original_size, resized_size, file_size
            
    except Exception as e:
        print(f"⚠️  Failed to resize image {image_path}: {e}")
        # Fallback to original
        base64_str = encode_image_to_base64(image_path)
        file_size = os.path.getsize(image_path)
        return base64_str, (0, 0), (0, 0), file_size


def get_image_mime_type(image_path: str) -> str:
    """Get MIME type based on file extension"""
    ext = os.path.splitext(image_path)[1].lower()
    mime_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
        '.bmp': 'image/bmp'
    }
    return mime_types.get(ext, 'image/jpeg')


class SageAgentClient:
    """Connects to SAGE MCP servers and runs a tool-calling agent loop."""

    def __init__(self, max_tool_calls: int = 15, max_tokens: int = 32000, logs_dir: str = "logs"):
        self.servers: Dict[str, Dict[str, Any]] = {}
        self.exit_stack = AsyncExitStack()
        self.layout_id = None
        self.role = get_role("agent")
        self.messages: List[Dict[str, Any]] = []
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(exist_ok=True)
        self.session_start_time = datetime.now()
        self.log_filename = f"chat_session_{self.session_start_time.strftime('%Y%m%d_%H%M%S')}.json"
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_tokens = 0
        self.api_call_count = 0
        self.tool_call_count = 0
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        print(f"🤖 Agent model: {self.role.label}")

    async def connect_to_servers(self, server_script_paths: List[str], server_python: Optional[str] = None):
        """Start each MCP server script (in ``server/``) over stdio and list its tools.

        ``server_python`` is the interpreter of the server environment
        (default: ``$SAGE_SERVER_PYTHON`` or this interpreter). The server inherits this
        process's environment, so API keys and SAGE_* settings reach it.
        """
        python = server_python or os.environ.get("SAGE_SERVER_PYTHON") or sys.executable
        for i, path in enumerate(server_script_paths):
            server_name = f"server_{i + 1}"
            # mcp_stdio.py keeps the protocol channel (stdout) free of the server's prints
            params = StdioServerParameters(command=python, args=[os.path.join(SERVER_DIR, "mcp_stdio.py"),
                                                                 os.path.basename(path)],
                                           env=dict(os.environ), cwd=SERVER_DIR)
            print(f"\n🔌 Starting {server_name}: {python} {path}")
            try:
                read, write = await self.exit_stack.enter_async_context(stdio_client(params))
                session = await self.exit_stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                tools = (await session.list_tools()).tools
            except Exception as e:
                print(f"❌ Failed to connect to {path}: {e}")
                continue
            self.servers[server_name] = {"session": session, "tools": tools, "path": path}
            print(f"✅ {server_name}: {len(tools)} tools")
        if not self.servers:
            raise RuntimeError("Failed to connect to any MCP server")

    def get_all_tools(self) -> List[Dict[str, Any]]:
        """MCP tools of all servers as [{name, description, input_schema}]; duplicate names get a server prefix."""
        tools, self.tool_server_map = [], {}
        names = [t.name for s in self.servers.values() for t in s["tools"]]
        for server_name, info in self.servers.items():
            for tool in info["tools"]:
                name = tool.name if names.count(tool.name) == 1 else f"{server_name}_{tool.name}"
                self.tool_server_map[name] = server_name
                tools.append({"name": name, "description": tool.description or "",
                              "input_schema": tool.inputSchema})
        return tools

    def _user_message(self, query: str, image_paths: Optional[List[str]]) -> dict:
        if not image_paths:
            return {"role": "user", "content": query, "timestamp": datetime.now().isoformat()}
        for_api, for_log = [{"type": "text", "text": query}], [{"type": "text", "text": query}]
        for path in image_paths:
            mime = get_image_mime_type(path)
            for_api.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encode_image_to_base64(path)}"}})
            small, *_ = resize_and_encode_image(path)
            for_log.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{small}"},
                            "image_metadata": {"filename": os.path.basename(path), "path": path}})
        return {"role": "user", "content": for_log, "content_for_api": for_api,
                "timestamp": datetime.now().isoformat()}

    @staticmethod
    def _result_text(result) -> str:
        content = getattr(result, "content", None)
        if isinstance(content, list):
            parts = []
            for item in content:
                if getattr(item, "type", None) == "text":
                    parts.append(item.text)
                elif getattr(item, "type", None) == "image":
                    parts.append(f"[Image: {getattr(item, 'mimeType', 'image')}]")
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content if content is not None else result)

    async def process_query(self, query: str, image_paths: Optional[List[str]] = None,
                            max_iterations: int = 200) -> Tuple[str, bool]:
        """Run the agent until it stops calling tools. Returns (final text, whether text was shown)."""
        self.messages.append(self._user_message(query, image_paths))
        self._auto_save_log()
        tools = self.get_all_tools()
        shown = False
        for iteration in range(1, max_iterations + 1):
            print(f"\n🔄 Iteration {iteration} ({self.role.label})")
            try:
                turn = chat("agent", self.messages, tools, max_tokens=self.max_tokens)
            except LLMError as e:
                return f"Agent model error: {e}", shown
            self.api_call_count += 1
            self.total_input_tokens += turn.usage.get("input_tokens", 0)
            self.total_output_tokens += turn.usage.get("output_tokens", 0)
            self.total_tokens = self.total_input_tokens + self.total_output_tokens
            message = dict(turn.message, timestamp=datetime.now().isoformat(), iteration=iteration)
            self.messages.append(message)
            if turn.text:
                print(f"\n🤖 {turn.text}")
                shown = True
            if not turn.tool_calls:
                self._auto_save_log()
                print(f"✅ Agent finished after {iteration} iteration(s); "
                      f"{self.total_input_tokens} input / {self.total_output_tokens} output tokens")
                return turn.text or "(no final message)", shown

            # Every tool call must get a result message, even when it is skipped.
            for call in turn.tool_calls:
                result = {"role": "tool", "tool_call_id": call.id, "tool_name": call.name,
                          "server": self.tool_server_map.get(call.name, "unknown"),
                          "timestamp": datetime.now().isoformat()}
                if call.error:
                    result.update(content=f"Error: {call.error}", error=True)
                elif self.tool_call_count >= self.max_tool_calls:
                    result.update(content=f"Error: reached the limit of {self.max_tool_calls} tool calls; "
                                          "finish now without calling more tools.", error=True)
                elif call.name not in self.tool_server_map:
                    result.update(content=f"Error: unknown tool '{call.name}'", error=True)
                else:
                    self.tool_call_count += 1
                    print(f"🔧 [{self.tool_call_count}/{self.max_tool_calls}] {call.name}"
                          f"({json.dumps(call.arguments)[:300]})")
                    try:
                        text = self._result_text(await self.call_tool_on_server(call.name, call.arguments))
                        result["content"] = text
                        print(f"   📤 {text[:300]}{'...' if len(text) > 300 else ''}")
                        try:
                            data = json.loads(text)
                            if isinstance(data, dict) and data.get("layout_id"):
                                self.layout_id = data["layout_id"]
                        except json.JSONDecodeError:
                            pass
                    except Exception as e:
                        result.update(content=f"Error executing tool {call.name}: {e}", error=True)
                        print(f"   ❌ {e}")
                self.messages.append(result)
            self._auto_save_log()
        return "Stopped: maximum number of iterations reached.", shown

    def _save_chat_log(self):
        """Save the current conversation history to a log file"""
        try:
            # Organize conversation by role and type for better readability
            conversation_summary = {
                "user_messages": 0,
                "user_images": 0,
                "assistant_messages": 0,
                "function_calls": 0,
                "function_outputs": 0,
                "reasoning_entries": 0
            }
            
            organized_conversation = []
            
            for msg in self.messages:
                # Handle both dictionary and object types
                if hasattr(msg, 'get'):
                    # It's a dictionary
                    msg_type = msg.get('role', msg.get('type', 'unknown'))
                elif hasattr(msg, 'type'):
                    # It's an object with type attribute
                    msg_type = msg.type
                elif hasattr(msg, 'role'):
                    # It's an object with role attribute
                    msg_type = msg.role
                else:
                    msg_type = 'unknown'
                
                if msg_type == 'user':
                    conversation_summary["user_messages"] += 1
                    content = msg.get('content', '') if hasattr(msg, 'get') else getattr(msg, 'content', '')
                    timestamp = msg.get('timestamp', 'unknown') if hasattr(msg, 'get') else getattr(msg, 'timestamp', 'unknown')
                    
                    # Count and extract images if present
                    images_data = []
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get('type') == 'image_url':
                                conversation_summary["user_images"] += 1
                                # Get image metadata if stored
                                if 'image_metadata' in item:
                                    images_data.append(item['image_metadata'])
                    
                    # Check for images_metadata field (legacy format)
                    images_metadata = msg.get('images_metadata', []) if hasattr(msg, 'get') else []
                    if images_metadata:
                        images_data.extend(images_metadata)
                    
                    entry = {
                        "type": "user_message",
                        "content": content,
                        "timestamp": timestamp
                    }
                    if images_data:
                        entry["images"] = images_data
                    
                    organized_conversation.append(entry)
                elif msg_type == 'assistant':
                    conversation_summary["assistant_messages"] += 1
                    if hasattr(msg, 'get'):
                        # Dictionary format
                        entry = {
                            "type": "assistant_response",
                            "content": msg.get('content', ''),
                            "iteration": msg.get('iteration', 'unknown'),
                            "timestamp": msg.get('timestamp', 'unknown'),
                            "has_tool_calls": msg.get('has_tool_calls', False)
                        }
                        if 'reasoning' in msg and msg['reasoning']:
                            entry["reasoning"] = msg['reasoning']
                            conversation_summary["reasoning_entries"] += 1
                        if 'tool_calls' in msg and msg['tool_calls']:
                            conversation_summary["function_calls"] += len(msg['tool_calls'])
                    else:
                        # Object format
                        entry = {
                            "type": "assistant_response",
                            "content": getattr(msg, 'content', ''),
                            "iteration": getattr(msg, 'iteration', 'unknown'),
                            "timestamp": getattr(msg, 'timestamp', 'unknown'),
                            "has_tool_calls": getattr(msg, 'has_tool_calls', False)
                        }
                        if hasattr(msg, 'reasoning') and msg.reasoning:
                            entry["reasoning"] = msg.reasoning
                            conversation_summary["reasoning_entries"] += 1
                        if hasattr(msg, 'tool_calls') and msg.tool_calls:
                            conversation_summary["function_calls"] += len(msg.tool_calls)
                    organized_conversation.append(entry)
                elif msg_type == 'function_call':
                    conversation_summary["function_calls"] += 1
                    # Handle ResponseFunctionToolCall objects
                    organized_conversation.append({
                        "type": "function_call",
                        "name": getattr(msg, 'name', 'unknown'),
                        "arguments": getattr(msg, 'arguments', ''),
                        "call_id": getattr(msg, 'call_id', 'unknown')
                    })
                elif msg_type == 'tool':
                    # New format for tool results (chat completions format)
                    conversation_summary["function_outputs"] += 1
                    organized_conversation.append({
                        "type": "tool_result",
                        "tool_name": msg.get('tool_name', 'unknown') if hasattr(msg, 'get') else getattr(msg, 'tool_name', 'unknown'),
                        "server": msg.get('server', 'unknown') if hasattr(msg, 'get') else getattr(msg, 'server', 'unknown'),
                        "content": msg.get('content', '') if hasattr(msg, 'get') else getattr(msg, 'content', ''),
                        "tool_call_id": msg.get('tool_call_id', 'unknown') if hasattr(msg, 'get') else getattr(msg, 'tool_call_id', 'unknown'),
                        "timestamp": msg.get('timestamp', 'unknown') if hasattr(msg, 'get') else getattr(msg, 'timestamp', 'unknown'),
                        "error": msg.get('error', False) if hasattr(msg, 'get') else getattr(msg, 'error', False)
                    })
                elif msg_type == 'function_call_output':
                    # Legacy format (kept for backwards compatibility)
                    conversation_summary["function_outputs"] += 1
                    if hasattr(msg, 'get'):
                        # Dictionary format
                        organized_conversation.append({
                            "type": "function_output",
                            "tool_name": msg.get('tool_name', 'unknown'),
                            "server": msg.get('server', 'unknown'),
                            "output": msg.get('output', ''),
                            "call_id": msg.get('call_id', 'unknown'),
                            "timestamp": msg.get('timestamp', 'unknown'),
                            "error": msg.get('error', False)
                        })
                    else:
                        # Object format
                        organized_conversation.append({
                            "type": "function_output",
                            "tool_name": getattr(msg, 'tool_name', 'unknown'),
                            "server": getattr(msg, 'server', 'unknown'),
                            "output": getattr(msg, 'output', ''),
                            "call_id": getattr(msg, 'call_id', 'unknown'),
                            "timestamp": getattr(msg, 'timestamp', 'unknown'),
                            "error": getattr(msg, 'error', False)
                        })
                elif msg_type == 'reasoning':
                    conversation_summary["reasoning_entries"] += 1
                    # Handle ResponseReasoningItem objects
                    content = getattr(msg, 'content', [])
                    if isinstance(content, list):
                        reasoning_texts = []
                        for item in content:
                            if isinstance(item, dict) and 'text' in item:
                                reasoning_texts.append(item['text'])
                            else:
                                reasoning_texts.append(str(item))
                        content_str = ' | '.join(reasoning_texts)
                    else:
                        content_str = str(content)
                    
                    organized_conversation.append({
                        "type": "reasoning",
                        "id": getattr(msg, 'id', 'unknown'),
                        "content": content_str,
                        "raw_content": content
                    })
            
            log_data = {
                "session_start": self.session_start_time.isoformat(),
                "session_end": datetime.now().isoformat(),
                "connected_servers": {
                    name: info['path'] for name, info in self.servers.items()
                },
                "conversation_summary": conversation_summary,
                "organized_conversation": organized_conversation,
                "input_list": [self._serialize_message(msg) for msg in self.messages],  # Keep for HTML compatibility
                "total_messages": len(self.messages),
                "client_type": "sage_agent",
                "agent_model": self.role.label,
                "token_usage": {
                    "total_input_tokens": self.total_input_tokens,
                    "total_output_tokens": self.total_output_tokens,
                    "total_tokens": self.total_tokens,
                    "api_call_count": self.api_call_count,
                    "average_tokens_per_call": self.total_tokens / max(1, self.api_call_count)
                },
                "tool_usage": {
                    "total_tool_calls": self.tool_call_count,
                    "max_tool_calls": self.max_tool_calls,
                    "limit_reached": self.tool_call_count >= self.max_tool_calls
                }
            }
            
            log_path = self.logs_dir / self.log_filename
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"💾 Enhanced chat log saved to: {log_path}")
            print(f"📊 Token usage: {self.total_input_tokens} input + {self.total_output_tokens} output = {self.total_tokens} total tokens")
            print(f"🔧 Tool usage: {self.tool_call_count}/{self.max_tool_calls} tool calls")
            print("💬 Conversation summary:")
            print(f"   👤 User messages: {conversation_summary['user_messages']}")
            if conversation_summary['user_images'] > 0:
                print(f"   📸 User images: {conversation_summary['user_images']}")
            print(f"   🤖 Assistant messages: {conversation_summary['assistant_messages']}")
            print(f"   🧠 Reasoning entries: {conversation_summary['reasoning_entries']}")
            print(f"   🔧 Tool calls: {conversation_summary['function_calls']}")
            print(f"   📤 Tool results: {conversation_summary['function_outputs']}")

            save_chat_log_html(str(log_path))

            print(f"💾 Chat log saved to: {log_path.with_suffix('.html')}")
            
        except Exception as e:
            print(f"⚠️  Failed to save chat log: {str(e)}")


    def _serialize_message(self, msg):
        """Convert message objects to serializable dictionaries"""
        if hasattr(msg, 'get'):
            # Already a dictionary - but might need enhancement for HTML compatibility
            
            # Logs keep the resized images only, and not the raw Claude blocks kept for replay
            if 'content_for_api' in msg or '_claude_content' in msg:
                msg = {k: v for k, v in msg.items() if k not in ('content_for_api', '_claude_content')}
            
            if msg.get('role') == 'assistant' and 'reasoning' in msg:
                # Convert reasoning to format expected by HTML generator
                enhanced_msg = msg.copy()
                reasoning_content = msg['reasoning']
                
                # Add reasoning as string items in the input list (for HTML compatibility)
                reasoning_items = []
                for reasoning_item in ([reasoning_content] if isinstance(reasoning_content, str) else reasoning_content):
                    reasoning_str = str(reasoning_item)
                    # Format as expected by HTML generator
                    if 'reasoning_text' in reasoning_str.lower() or 'text' in str(reasoning_item):
                        reasoning_items.append(f"ResponseReasoningItem: 'text': '{reasoning_str}', 'type': 'reasoning_text'")
                    else:
                        reasoning_items.append(f"ResponseReasoningItem: {reasoning_str}")
                
                # Keep original reasoning for our enhanced view
                enhanced_msg['reasoning_items'] = reasoning_items
                return enhanced_msg
            return msg
        elif hasattr(msg, '__dict__'):
            # Object with attributes - convert to dict
            result = {}
            msg_type = getattr(msg, 'type', getattr(msg, 'role', 'unknown'))
            
            # Handle function call objects specially
            if msg_type == 'function_call' or hasattr(msg, 'name') and hasattr(msg, 'arguments'):
                # Format as string for HTML compatibility
                name = getattr(msg, 'name', 'unknown')
                arguments = getattr(msg, 'arguments', '{}')
                call_id = getattr(msg, 'call_id', 'unknown')
                return f"ResponseFunctionToolCall: name='{name}', arguments='{arguments}', call_id='{call_id}'"
            
            # Handle other objects
            for attr in dir(msg):
                if not attr.startswith('_'):  # Skip private attributes
                    try:
                        value = getattr(msg, attr)
                        # Only include serializable types
                        if isinstance(value, (str, int, float, bool, list, dict)) or value is None:
                            result[attr] = value
                        elif callable(value):
                            continue  # Skip methods
                        else:
                            result[attr] = str(value)
                    except:
                        continue
            
            # Add type information if available
            if hasattr(msg, 'type'):
                result['type'] = msg.type
            elif hasattr(msg, 'role'):
                result['role'] = msg.role
                
            return result
        else:
            # Fallback - convert to string
            return {"raw_content": str(msg), "type": "unknown"}


    def _auto_save_log(self):
        """Auto-save the chat log periodically"""
        # Save every 10 messages to prevent data loss
        if len(self.messages) > 0:
            self._save_chat_log()


    async def call_tool_on_server(self, tool_name: str, tool_input: Dict[str, Any]) -> Any:
        """Route tool call to the correct server"""
        # Find which server this tool belongs to
        server_name = self.tool_server_map.get(tool_name)
        if not server_name:
            raise Exception(f"Tool {tool_name} not found on any server")
        
        # Extract original tool name (remove server prefix if present)
        original_tool_name = tool_name
        if tool_name.startswith(f"{server_name}_"):
            original_tool_name = tool_name[len(f"{server_name}_"):]
        
        server_info = self.servers[server_name]
        session = server_info['session']
        
        return await session.call_tool(original_tool_name, tool_input)


    async def cleanup(self):
        """Clean up resources"""
        self._save_chat_log()  # Save final log on exit
        await self.exit_stack.aclose()
