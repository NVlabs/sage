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
"""Server-side LLM calls. ``call_vlm`` sends a request to the model configured for a role
(see ``sage_llm`` and ``configs/models.json``) and logs it to ``logs/<mcp session>.json``
plus an HTML view."""
import json
import os
import sys
import threading
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for sage_llm

from sage_llm import complete  # noqa: E402
from constants import SERVER_ROOT_DIR  # noqa: E402

LOG_DIR = os.path.join(SERVER_ROOT_DIR, "logs")

# Lock for thread-safe logging operations
_log_lock = threading.Lock()


def call_vlm(vlm_type, model=None, max_tokens=8000, temperature=None, messages=None, thinking=None, **_):
    """Send ``messages`` (Claude content format) to the model configured for a role.

    ``vlm_type`` is the role: "text" or "vision" (the legacy names "openai" -> text and
    "qwen"/"claude" -> vision still work). ``model`` and ``thinking`` are ignored: the
    model comes from ``configs/models.json`` / ``SAGE_MODEL_<ROLE>``. The returned object
    has ``.content[0].text``. Raises ``sage_llm.LLMError`` on failure.
    """
    response = complete(vlm_type, messages, max_tokens=max_tokens, temperature=temperature)
    try:
        from layout_core import get_mcp_init_id

        log_file = f"{LOG_DIR}/{get_mcp_init_id()}.json"
    except Exception:
        log_file = f"{LOG_DIR}/standalone.json"
    log_vlm_call(response.model, max_tokens, temperature, None, messages, response, log_file)
    return response


def log_vlm_call(
    model,
    max_tokens,
    temperature,
    thinking,
    messages,
    response,
    log_file
):
    """
    Log VLM API calls to a JSON file.
    
    Args:
        model: The model name used for the API call
        max_tokens: Maximum tokens parameter
        temperature: Temperature parameter
        thinking: Thinking parameter (if any)
        messages: List of messages sent to the API
        response: API response object
        log_file: Path to the log file
    """
    try:
        # Ensure the log directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        # Prepare the log entry
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "thinking": thinking,
            "messages": messages,
            "response": {
                "id": getattr(response, 'id', None),
                "model": getattr(response, 'model', None),
                "usage": getattr(response, 'usage', None) or None,
                "content": [
                    {
                        "type": content.type,
                        "text": content.text if hasattr(content, 'text') else str(content)
                    } for content in response.content
                ] if hasattr(response, 'content') else str(response)
            }
        }
        
        # Thread-safe file operations
        with _log_lock:
            # Load existing logs or create empty list
            if os.path.exists(log_file):
                try:
                    with open(log_file, 'r', encoding='utf-8') as f:
                        logs = json.load(f)
                    if not isinstance(logs, list):
                        logs = []
                except (json.JSONDecodeError, IOError):
                    logs = []
            else:
                logs = []
            
            # Append the new log entry
            logs.append(log_entry)
            
            # Write back to file
            with open(log_file, 'w', encoding='utf-8') as f:
                json.dump(logs, f, indent=2, ensure_ascii=False)

            save_chat_log_html(log_file)
            
    except Exception as e:
        # If logging fails, print error but don't crash the main operation
        print(f"Warning: Failed to log VLM call to {log_file}: {str(e)}")


def chat_log_to_html(log_file):
    """
    Convert JSON chat logs to HTML format with inline CSS styling.
    
    Args:
        log_file: Path to the JSON log file
        
    Returns:
        str: HTML content of the chat logs
    """
    
    try:
        # Read the JSON log file
        if not os.path.exists(log_file):
            return f"<html><body><h1>Log file not found: {log_file}</h1></body></html>"
            
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = json.load(f)
            
        if not isinstance(logs, list):
            return "<html><body><h1>Invalid log format</h1></body></html>"
            
    except Exception as e:
        return f"<html><body><h1>Error reading log file: {str(e)}</h1></body></html>"
    
    # HTML template with inline CSS
    log_filename = os.path.basename(log_file)
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>VLM Chat Logs</title>
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
                line-height: 1.6;
                margin: 0;
                padding: 20px;
                background-color: #f5f5f5;
                color: #333;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                overflow: hidden;
            }}
            .header {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                text-align: center;
            }}
            .log-entry {{
                border-bottom: 1px solid #eee;
                padding: 20px;
                margin-bottom: 0;
            }}
            .log-entry:last-child {{
                border-bottom: none;
            }}
            .log-metadata {{
                background: #f8f9fa;
                padding: 15px;
                border-radius: 6px;
                margin-bottom: 15px;
                border-left: 4px solid #007bff;
            }}
            .metadata-row {{
                display: inline-block;
                margin-right: 20px;
                margin-bottom: 5px;
            }}
            .metadata-label {{
                font-weight: bold;
                color: #495057;
            }}
            .metadata-value {{
                color: #6c757d;
                margin-left: 5px;
            }}
            .messages-section {{
                margin: 20px 0;
            }}
            .message {{
                margin: 10px 0;
                padding: 15px;
                border-radius: 8px;
                max-width: 80%;
            }}
            .message.user {{
                background: #e3f2fd;
                border-left: 4px solid #2196f3;
                margin-left: auto;
                margin-right: 0;
            }}
            .message.assistant {{
                background: #f3e5f5;
                border-left: 4px solid #9c27b0;
                margin-right: auto;
                margin-left: 0;
            }}
            .message.system {{
                background: #fff3e0;
                border-left: 4px solid #ff9800;
                margin: 10px auto;
                text-align: center;
                max-width: 60%;
            }}
            .message-role {{
                font-weight: bold;
                text-transform: uppercase;
                font-size: 0.8em;
                margin-bottom: 8px;
                opacity: 0.8;
            }}
            .message-content {{
                line-height: 1.6;
                white-space: pre-wrap;
                word-wrap: break-word;
            }}
            .message-content p {{
                margin: 8px 0;
                line-height: 1.6;
            }}
            .message-content p:first-child {{
                margin-top: 0;
            }}
            .message-content p:last-child {{
                margin-bottom: 0;
            }}
            .message-image {{
                max-width: 100%;
                height: auto;
                border-radius: 6px;
                margin: 10px 0;
                box-shadow: 0 2px 8px rgba(0,0,0,0.15);
            }}
            .response-section {{
                background: #f8f9fa;
                border-radius: 6px;
                padding: 15px;
                margin-top: 15px;
                border-left: 4px solid #28a745;
            }}
            .response-header {{
                font-weight: bold;
                color: #495057;
                margin-bottom: 10px;
                font-size: 1.1em;
            }}
            .usage-info {{
                background: #e9ecef;
                padding: 10px;
                border-radius: 4px;
                margin: 10px 0;
                font-family: 'Courier New', monospace;
                font-size: 0.9em;
            }}
            .timestamp {{
                color: #6c757d;
                font-size: 0.9em;
                font-style: italic;
            }}
            pre {{
                background: #f8f9fa;
                padding: 15px;
                border-radius: 4px;
                overflow-x: auto;
                border-left: 3px solid #dee2e6;
                white-space: pre-wrap;
                word-wrap: break-word;
                line-height: 1.5;
                font-family: 'Courier New', monospace;
                font-size: 0.9em;
            }}
            code {{
                background: #f8f9fa;
                padding: 2px 6px;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>VLM Chat Logs</h1>
                <p>Generated from: {log_filename}</p>
            </div>
    """
    
    # Process each log entry
    for i, log_entry in enumerate(logs):
        timestamp = log_entry.get('timestamp', 'Unknown')
        model = log_entry.get('model', 'Unknown')
        max_tokens = log_entry.get('max_tokens', 'Unknown')
        temperature = log_entry.get('temperature', 'Unknown')
        messages = log_entry.get('messages', [])
        response = log_entry.get('response', {})
        
        html_content += f"""
            <div class="log-entry">
                <div class="log-metadata">
                    <div class="metadata-row">
                        <span class="metadata-label">Entry:</span>
                        <span class="metadata-value">#{i + 1}</span>
                    </div>
                    <div class="metadata-row">
                        <span class="metadata-label">Timestamp:</span>
                        <span class="metadata-value timestamp">{timestamp}</span>
                    </div>
                    <div class="metadata-row">
                        <span class="metadata-label">Model:</span>
                        <span class="metadata-value">{model}</span>
                    </div>
                    <div class="metadata-row">
                        <span class="metadata-label">Max Tokens:</span>
                        <span class="metadata-value">{max_tokens}</span>
                    </div>
                    <div class="metadata-row">
                        <span class="metadata-label">Temperature:</span>
                        <span class="metadata-value">{temperature}</span>
                    </div>
                </div>
                
                <div class="messages-section">
                    <h3>Messages:</h3>
        """
        
        # Process messages
        for msg in messages:
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            
            html_content += f'<div class="message {role}">'
            html_content += f'<div class="message-role">{role}</div>'
            html_content += '<div class="message-content">'
            
            # Handle different content types
            if isinstance(content, list):
                # Multi-modal content (text + images)
                for content_item in content:
                    if isinstance(content_item, dict):
                        content_type = content_item.get('type', 'text')
                        if content_type == 'text':
                            text = content_item.get('text', '')
                            html_content += _format_text_content(text)
                        elif content_type == 'image':
                            # Handle base64 image
                            image_data = content_item.get('source', {})
                            if image_data.get('type') == 'base64':
                                media_type = image_data.get('media_type', 'image/png')
                                data = image_data.get('data', '')
                                html_content += f'<img src="data:{media_type};base64,{data}" class="message-image" alt="Chat Image" />'
                    else:
                        html_content += _format_text_content(str(content_item))
            else:
                # Simple text content
                html_content += _format_text_content(str(content))
            
            html_content += '</div></div>'
        
        # Process response
        html_content += """
                </div>
                
                <div class="response-section">
                    <div class="response-header">API Response:</div>
        """
        
        if isinstance(response, dict):
            # Display response metadata
            if response.get('id'):
                html_content += f'<p><strong>Response ID:</strong> {response["id"]}</p>'
            if response.get('model'):
                html_content += f'<p><strong>Response Model:</strong> {response["model"]}</p>'
            
            # Display usage information
            usage = response.get('usage')
            if usage:
                html_content += '<div class="usage-info">'
                html_content += '<strong>Token Usage:</strong><br>'
                for key, value in usage.items():
                    html_content += f'&nbsp;&nbsp;{key}: {value}<br>'
                html_content += '</div>'
            
            # Display response content
            response_content = response.get('content')
            if response_content:
                html_content += '<div><strong>Response Content:</strong></div>'
                if isinstance(response_content, list):
                    for content_item in response_content:
                        if isinstance(content_item, dict):
                            content_type = content_item.get('type', 'text')
                            if content_type == 'text':
                                text = content_item.get('text', '')
                                # For response content, use <pre> with formatted text but preserve code formatting
                                formatted_text = _escape_html(text)
                                formatted_text = formatted_text.replace('\n', '<br>')
                                formatted_text = formatted_text.replace('  ', '&nbsp;&nbsp;')
                                html_content += f'<pre>{formatted_text}</pre>'
                        else:
                            formatted_text = _escape_html(str(content_item))
                            formatted_text = formatted_text.replace('\n', '<br>')
                            formatted_text = formatted_text.replace('  ', '&nbsp;&nbsp;')
                            html_content += f'<pre>{formatted_text}</pre>'
                else:
                    formatted_text = _escape_html(str(response_content))
                    formatted_text = formatted_text.replace('\n', '<br>')
                    formatted_text = formatted_text.replace('  ', '&nbsp;&nbsp;')
                    html_content += f'<pre>{formatted_text}</pre>'
        else:
            formatted_text = _escape_html(str(response))
            formatted_text = formatted_text.replace('\n', '<br>')
            formatted_text = formatted_text.replace('  ', '&nbsp;&nbsp;')
            html_content += f'<pre>{formatted_text}</pre>'
        
        html_content += '</div></div>'
    
    # Close HTML
    html_content += """
        </div>
    </body>
    </html>
    """
    
    return html_content


def _escape_html(text):
    """Helper function to escape HTML characters"""
    if not isinstance(text, str):
        text = str(text)
    return (text.replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
                .replace('"', '&quot;')
                .replace("'", '&#x27;'))


def _format_text_content(text):
    """
    Format text content for HTML display with proper line breaks and spacing.
    
    Args:
        text: Raw text content
        
    Returns:
        str: HTML-formatted text with proper line breaks and spacing
    """
    if not isinstance(text, str):
        text = str(text)
    
    # First escape HTML characters
    text = _escape_html(text)
    
    # Convert double newlines to paragraph breaks
    text = text.replace('\n\n', '</p><p>')
    
    # Convert single newlines to line breaks
    text = text.replace('\n', '<br>')
    
    # Preserve multiple spaces by converting them to non-breaking spaces
    import re
    text = re.sub(r'  +', lambda m: '&nbsp;' * len(m.group()), text)
    
    # Wrap in paragraph tags if not already wrapped
    if not text.startswith('<p>') and not text.startswith('</p>'):
        text = f'<p>{text}</p>'
    
    # Clean up any empty paragraphs or malformed tags
    text = re.sub(r'<p></p>', '', text)
    text = re.sub(r'<p><br>', '<p>', text)
    text = re.sub(r'<br></p>', '</p>', text)
    
    return text


def save_chat_log_html(log_file, output_file=None):
    """
    Convert chat logs to HTML and save to file.
    
    Args:
        log_file: Path to the JSON log file
        output_file: Optional output file path. If None, creates .html version of log_file
        
    Returns:
        str: Path to the generated HTML file
    """
    if output_file is None:
        # Generate output filename based on input
        base_name = os.path.splitext(log_file)[0]
        output_file = f"{base_name}.html"
    
    # Generate HTML content
    html_content = chat_log_to_html(log_file)
    
    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Chat logs saved to: {output_file}")
    return output_file


def calculate_vlm_cost(log_file):
    """
    Calculate the cost of VLM API calls from a JSON log file.
    
    Args:
        log_file: Path to the JSON log file
        
    Returns:
        tuple: (num_input_tokens, num_output_tokens)
    """
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = json.load(f)
        
        # Ensure logs is a list
        if not isinstance(logs, list):
            print(f"Warning: Log file format unexpected. Expected list, got {type(logs)}")
            return 0, 0
        
        num_input_tokens = 0
        num_output_tokens = 0
        
        for log_entry in logs:
            # Extract response data
            response = log_entry.get('response', {})
            if not response:
                continue
                
            # Extract usage information
            usage = response.get('usage')
            if not usage:
                continue
                
            # Add tokens to totals
            # Common field names for different API providers
            input_tokens = usage.get('input_tokens', 0) or usage.get('prompt_tokens', 0)
            output_tokens = usage.get('output_tokens', 0) or usage.get('completion_tokens', 0)
            
            num_input_tokens += input_tokens
            num_output_tokens += output_tokens
        
        return num_input_tokens, num_output_tokens
        
    except FileNotFoundError:
        print(f"Error: Log file not found: {log_file}")
        return 0, 0
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in log file {log_file}: {e}")
        return 0, 0
    except Exception as e:
        print(f"Error calculating VLM cost from {log_file}: {e}")
        return 0, 0

