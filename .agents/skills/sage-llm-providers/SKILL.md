---
name: sage-llm-providers
description: Set up API keys and choose which LLM/VLM SAGE uses (Claude, OpenAI, Gemini, OpenRouter, a local vLLM/Ollama server, or any OpenAI-compatible endpoint). Use it when a user needs to fill in API keys, switch the model of a role, add a provider, debug an LLM call error, or check that the configured models work.
---

# SAGE LLM providers and API keys

Every LLM/VLM call in SAGE goes through one small package, `sage_llm/` (repo root).
It reads two things:

| What | Where | Committed? |
|---|---|---|
| API keys (and service URLs) | `.env` in the repo root, or shell environment variables | No (`.env` is git-ignored) |
| Which model each role uses | `configs/models.json`, or `SAGE_MODEL_<ROLE>=provider:model` | Yes |

No key is ever stored in code or JSON configs. `server/key.json` and
`client/key.json` with `API_TOKEN` / `MODEL_DICT` are gone. Only the TRELLIS
and FLUX URLs are still read from `server/key.json` if that file exists.

## 1. Fill in the API key (the usual task)

```bash
cp .env.example .env
# edit .env:  ANTHROPIC_API_KEY=sk-ant-...
```

With the default `configs/models.json` you need:

| Key | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | scene generation (roles `agent`, `text`, `vision`, all `claude-sonnet-5-5`) |
| `OPENAI_API_KEY` | only `server/eval/eval_appearance.py` (role `judge`, `gpt-4.1`) |

Keys from your shell override `.env`. The server inherits the client's
environment when the client starts it, so one `.env` covers both.

On a machine where you have run `ant auth login`, you can leave
`ANTHROPIC_API_KEY` empty: the Anthropic SDK picks up that sign-in.

**No API key at all?** Use a Claude Code or Codex sign-in (subscription) instead.
Point the server roles at the CLI providers:

```bash
SAGE_MODEL_TEXT=claude_code:sonnet
SAGE_MODEL_VISION=claude_code:sonnet     # or codex:default for both
```

Then run the generation agent itself as Claude Code or Codex
(`.agents/skills/sage-generate`). Each call starts a short headless CLI session,
so it is slower than the API and counts against the subscription's limits.

Check the setup (makes a few tiny real calls, a few cents at most with Sonnet):

```bash
python tests/smoke_llm.py            # roles text, vision, agent
python tests/smoke_llm.py judge      # one role
```

It sends one short request per role, an image to `vision`, and runs a full
tool-call round trip on `agent`. A failure prints the provider's error
(missing key, wrong model name, ...).

## 2. Roles

| Role | Used by | Needs |
|---|---|---|
| `agent` | `client/generate.py`: the agent that calls the MCP tools and builds the room | tool calling; vision if you pass `--input_images` |
| `text` | server: room/floor-plan design, object lists, layout reasoning | text |
| `vision` | server: render critiques, object attribute inference, placement, correction | images |
| `judge` | `server/eval/eval_appearance.py` | images |

Old code names map onto roles: `vlm_type="openai"` is `text`; `"qwen"`,
`"claude"` and `"glmv"` are `vision`.

## 3. Switch a model

For one run, use an environment variable (or a line in `.env`):

```bash
SAGE_MODEL_AGENT=anthropic:claude-sonnet-5-5 python client/generate.py room --room_desc "A kitchen."
SAGE_MODEL_VISION=gemini:gemini-2.5-flash ...
SAGE_MODEL_TEXT=openai:gpt-5.1 ...
```

To change it for good, edit `configs/models.json`:

```json
"roles": {
  "agent":  {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "medium"},
  "vision": {"provider": "gemini",    "model": "gemini-2.5-flash"}
}
```

Use `SAGE_MODELS_CONFIG=/path/to/models.json` to point at another config file.

### Role options

| Option | Meaning |
|---|---|
| `provider`, `model` | required |
| `effort` | Claude only: `low` / `medium` / `high` / `xhigh` / `max` (`output_config.effort`) |
| `temperature` | OpenAI-compatible providers only. Never sent to Claude: current Claude models reject it |
| `send_temperature` | `false` for reasoning models that reject `temperature` (o-series, gpt-5) |
| `min_max_tokens` | raise small `max_tokens` requests to at least this (Claude thinking counts toward the cap) |
| `tool_call_format` | `native` (default) or `qwen_tags`, for models served without a tool parser that write `<tool_call>{...}</tool_call>` in the text (the original Qwen3-VL setup) |
| `fallbacks` | Claude refusal fallbacks. Default: `"default"` on models that support server-side fallbacks (Opus 5/5.5, Sonnet 5.5, Fable) on the first-party API; `false` turns it off. Haiku has none: a refusal raises `LLMRefusal` |
| `extra_body` | extra request fields, passed through unchanged |

## 4. Providers

Built in: `anthropic`, `openai`, `gemini`, `openrouter`, `local` (OpenAI-compatible
server at `http://localhost:8000/v1`), and the sign-in based `claude_code` and `codex`.
The last two serve the one-shot roles (`text`, `vision`, `judge`); for the `agent`, run
the CLI itself as the agent (`generate.py --agent claude|codex`). Model names: Claude
Code aliases or ids (`haiku`, `claude-haiku-5-5`); `default` means the CLI's default
model. `configs/models.json` can override them or
add more:

```json
"providers": {
  "vllm":     {"type": "openai", "base_url": "http://gpu-node:8000/v1", "api_key_env": "VLLM_API_KEY"},
  "together": {"type": "openai", "base_url": "https://api.together.xyz/v1", "api_key_env": "TOGETHER_API_KEY"}
}
```

| Field | Meaning |
|---|---|
| `type` | `anthropic` (official Anthropic SDK), `openai` (OpenAI SDK, any compatible endpoint), `claude_cli` (`claude -p`) or `codex_cli` (`codex exec`) |
| `command`, `timeout` | CLI providers: path of the binary (default `claude` / `codex`), seconds per call (default 600) |
| `api_key_env` | the environment variable holding the key. A local server with a `base_url` and no key gets the placeholder `EMPTY` |
| `base_url` | endpoint; omit for the official OpenAI / Anthropic API |
| `max_tokens_param` | `max_tokens` (default) or `max_completion_tokens` (OpenAI's current models) |
| `extra_headers` | extra HTTP headers |

To reproduce the paper's self-hosted setup, serve Qwen3-VL with vLLM (commands in
`server/README.md`), then:

```json
"agent":  {"provider": "vllm", "model": "Qwen3-VL-32B-Thinking", "tool_call_format": "qwen_tags", "temperature": 1.0},
"vision": {"provider": "vllm", "model": "Qwen3-VL-30B-A3B-Instruct"}
```

## 5. Code map

| File | What |
|---|---|
| `sage_llm/config.py` | providers, roles, `.env` loading, `SAGE_MODEL_<ROLE>` override |
| `sage_llm/__init__.py` | `complete(role, messages)` (one-shot) and `chat(role, history, tools)` (one agent turn); `LLMError`, `LLMRefusal` |
| `sage_llm/cli.py` | the `claude_cli` / `codex_cli` providers |
| `server/vlm.py` | `call_vlm(vlm_type, messages=...)`: the server's wrapper; logs every call |
| `client/sage_agent.py` | MCP client and agent loop on top of `chat("agent", ...)` |
| `tests/smoke_llm.py` | real-API smoke test |

Messages use the Claude format everywhere: content is a string, or a list of
`{"type": "text"}` and `{"type": "image", "source": {"type": "base64", ...}}` blocks.
`sage_llm` converts it for OpenAI-compatible providers. Results expose `.text`,
and `.content[0].text` for old call sites.

What `sage_llm` does for Claude, so callers need not:

- streams every request (long outputs do not time out);
- reads text by block type (thinking blocks come first);
- replays each assistant turn's blocks unchanged, thinking included;
- sets `eager_input_streaming` on tools (first-party API only) and validates tool inputs against the schema. A bad input goes back to the model as an error tool result; an unparseable one makes `sage_llm` re-issue the turn;
- caches the tool definitions and the growing conversation (prompt caching);
- raises `LLMRefusal` on `stop_reason == "refusal"`.

## Pitfalls

- **`AuthenticationError` / 401:** the key variable named by the provider's `api_key_env` is empty or wrong. Check with `python -c "import os; print(bool(os.environ.get('ANTHROPIC_API_KEY')))"`. Never print the key itself.
- **400 mentioning `temperature`:** a reasoning model on an OpenAI-compatible provider. Set `"send_temperature": false` for that role.
- **400 on `eager_input_streaming` or `cache_control` behind a proxy:** set the provider's `base_url`; eager streaming is then turned off. If caching is also rejected, the proxy is not a full Claude API: use the official endpoint.
- **The agent never calls tools on a self-hosted model:** start vLLM with a tool parser (`--enable-auto-tool-choice --tool-call-parser ...`), or set `tool_call_format: qwen_tags`.
- **Vision role on a text-only model:** the server sends render images to `vision`. Pick a model that accepts images.
- **Cost:** a full room is hundreds of calls. Sonnet 5.5 is the default; Haiku 5.5 (`claude-haiku-5-5`) is about 20x cheaper but weaker. Try other models on one room first.
