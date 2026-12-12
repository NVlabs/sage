# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model configuration: which provider and model each SAGE role uses.

Roles:
    agent   the scene-generation agent that calls SAGE's MCP tools (client/generate.py)
    text    text-only reasoning inside the MCP server (layout planning, object lists, ...)
    vision  calls that look at rendered images (placement, critique, correction, ...)
    judge   evaluation scripts (eval/eval_appearance.py)

The config file is ``configs/models.json`` (or ``$SAGE_MODELS_CONFIG``). Any role
can be overridden from the environment, e.g.::

    SAGE_MODEL_AGENT=openai:gpt-5.1
    SAGE_MODEL_VISION=gemini:gemini-2.5-pro
    SAGE_MODEL_TEXT=local:Qwen/Qwen3-VL-235B-A22B-Instruct

API keys are only read from environment variables (``api_key_env``).
"""
import json
import os
from dataclasses import dataclass, field
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "models.json")

# Older code passed a provider name as "vlm_type"; map it to a role.
LEGACY_ROLE_ALIASES = {"openai": "text", "qwen": "vision", "claude": "vision", "glmv": "vision"}

# Providers that work without a config entry.
BUILTIN_PROVIDERS = {
    "anthropic": {"type": "anthropic", "api_key_env": "ANTHROPIC_API_KEY"},
    "openai": {"type": "openai", "api_key_env": "OPENAI_API_KEY",
               "max_tokens_param": "max_completion_tokens"},
    "gemini": {"type": "openai", "api_key_env": "GEMINI_API_KEY",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
    "openrouter": {"type": "openai", "api_key_env": "OPENROUTER_API_KEY",
                   "base_url": "https://openrouter.ai/api/v1"},
    "local": {"type": "openai", "api_key_env": "LOCAL_API_KEY",
              "base_url": "http://localhost:8000/v1"},
    # Coding-agent CLIs, using their own sign-in (no API key): see sage_llm/cli.py
    "claude_code": {"type": "claude_cli"},
    "codex": {"type": "codex_cli"},
}
PROVIDER_TYPES = ("anthropic", "openai", "claude_cli", "codex_cli")


@dataclass
class ProviderConfig:
    name: str
    type: str  # "anthropic", "openai" (any OpenAI-compatible endpoint), "claude_cli" or "codex_cli"
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens_param: str = "max_tokens"
    extra_headers: dict = field(default_factory=dict)
    command: Optional[str] = None  # CLI providers: path of the claude / codex binary
    timeout: float = 600.0  # CLI providers: seconds per call

    def api_key(self) -> Optional[str]:
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key and self.type == "openai" and self.base_url:
            return "EMPTY"  # local servers (vLLM, Ollama) usually accept any key
        return key


@dataclass
class RoleConfig:
    role: str
    provider: ProviderConfig
    model: str
    effort: Optional[str] = None  # Claude: output_config.effort (low/medium/high/xhigh/max)
    temperature: Optional[float] = None  # OpenAI-compatible only; Claude 5.x rejects non-default values
    send_temperature: bool = True  # set false for reasoning models that reject temperature
    min_max_tokens: int = 0  # raise small max_tokens (thinking also counts toward the cap)
    tool_call_format: str = "native"  # "native" or "qwen_tags" (<tool_call> JSON inside the text)
    fallbacks: Optional[object] = None  # Claude refusal fallbacks: None = "default" where supported, false = off, or a list
    extra_body: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.provider.name}:{self.model}"


_cache = {}


def load_env_file(path: Optional[str] = None) -> None:
    """Load KEY=VALUE lines from the repo's .env into os.environ (variables already set win)."""
    path = path or os.path.join(REPO_ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1)
            key, value = key.strip(), value.strip().strip("'\"")
            if key and value and key not in os.environ:
                os.environ[key] = value


def load_config(path: Optional[str] = None) -> dict:
    load_env_file()
    path = path or os.environ.get("SAGE_MODELS_CONFIG") or DEFAULT_CONFIG
    if path not in _cache:
        if os.path.exists(path):
            with open(path) as f:
                _cache[path] = json.load(f)
        else:
            _cache[path] = {"providers": {}, "roles": {}}
    return _cache[path]


def _provider(name: str, cfg: dict) -> ProviderConfig:
    spec = {**BUILTIN_PROVIDERS.get(name, {}), **cfg.get("providers", {}).get(name, {})}
    if not spec:
        raise KeyError(f"Unknown LLM provider '{name}'. Define it under 'providers' in "
                       f"{DEFAULT_CONFIG} or use one of {sorted(BUILTIN_PROVIDERS)}.")
    if spec.get("type") not in PROVIDER_TYPES:
        raise ValueError(f"provider '{name}': type must be one of {PROVIDER_TYPES}")
    return ProviderConfig(name=name, **spec)


def get_role(role: str, config_path: Optional[str] = None) -> RoleConfig:
    role = LEGACY_ROLE_ALIASES.get(role, role)
    cfg = load_config(config_path)
    roles = cfg.get("roles", {})
    spec = dict(roles.get(role) or roles.get("default") or {})
    override = os.environ.get(f"SAGE_MODEL_{role.upper()}")
    if override:
        provider_name, _, model = override.partition(":")
        if not model:
            raise ValueError(f"SAGE_MODEL_{role.upper()} must be 'provider:model', got '{override}'")
        spec.update(provider=provider_name, model=model)
    if not spec.get("provider") or not spec.get("model"):
        raise KeyError(f"No model configured for role '{role}'. Add it under 'roles' in "
                       f"{config_path or DEFAULT_CONFIG} or set SAGE_MODEL_{role.upper()}=provider:model.")
    provider = _provider(spec.pop("provider"), cfg)
    return RoleConfig(role=role, provider=provider, **spec)
