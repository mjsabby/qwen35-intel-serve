# Serving

The Python layer calls `build-gpu/libqwen-intel-serve.so` through ctypes. The
C++ engine owns all model state and returns an F32 vocabulary row; Python
owns chat templating, sampling, incremental detokenization, protocol framing,
and request policy.

Start a server:

```bash
source /opt/intel/oneapi/setvars.sh
/home/muks/torch/bin/python -m serve.server \
  --model Qwen/Qwen3.6-35B-A3B \
  --gpus 2 --q8 --host 127.0.0.1 --port 8080
```

The model may be a local snapshot directory or a Hugging Face repo id that is
already cached. Startup optionally checks whether a repo id's local revision
matches the Hub; it never changes the loaded snapshot. Use
`--no-version-check` for a fully offline startup.

## Protocols

The same engine and rendered Qwen template back all endpoints:

| protocol | endpoints |
|---|---|
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/models` |
| OpenAI Responses | `/v1/responses` |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens` |
| operations | `/health`, `/metrics` |

Responses and Anthropic requests are normalized to the OpenAI-chat-shaped
core and translated back at the edge. Responses supports in-process
`previous_response_id` chaining. Streaming uses each protocol's typed SSE
events. A disconnected streaming client cancels generation.

The engine is not reentrant. One process serializes generations under one
lock; run separately pinned processes when independent concurrency is more
important than tensor parallelism.

## OpenAI chat example

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.6-35B-A3B",
    "messages": [{"role": "user", "content": "Why do fixed reductions matter?"}],
    "temperature": 0,
    "stream": true
  }'
```

Supported sampling fields include `temperature`, `top_k`, `top_p`, `min_p`,
`repeat_penalty`, `frequency_penalty`, `presence_penalty`, `repeat_last_n`,
`seed`, `logit_bias`, `stop`, `logprobs`, `top_logprobs`,
`max_tokens`/`max_completion_tokens`, and `n`. `top_k: 0` means the entire
vocabulary.

Every usage object adds serving diagnostics such as TTFT, prefill/decode
rates, and reused prompt tokens. Speculative requests also report drafted
tokens, accepted tokens, rounds, and acceptance rate.

## Guided JSON

`response_format` supports both OpenAI forms:

```json
{"type": "json_object"}
```

and:

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "answer",
    "strict": true,
    "schema": {
      "type": "object",
      "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number"}
      },
      "required": ["answer", "confidence"],
      "additionalProperties": false
    }
  }
}
```

The schema is both shown to the model and compiled into the C++ byte-level
grammar. Each sample masks tokens that cannot continue a valid value;
schema-conforming output is therefore enforced rather than repaired after
generation. Objects, properties/required/additional-properties, arrays and
items/min-items, scalar types, enum, const, and nesting are covered by the
local grammar tests. The target sampler remains constrained under MTP.

## Tools

Send standard OpenAI function tools. Qwen internally emits:

```text
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

The server removes this markup from visible content and emits OpenAI
`tool_calls`, Responses `function_call` items, or Anthropic `tool_use`
blocks. It also normalizes the JSON-string arguments replayed by OpenAI
clients back into the mapping expected by Qwen's template on later turns.

`tool_choice` supports `none`, `auto`, `required`, and a forced function.
Once Qwen opens a call, the sampler restricts the function name to the
declared set. Required/forced mode can additionally compel the opener after
the model's `<think>...</think>` region while preserving reasoning.
`--no-tool-name-forcing` disables the constraint;
`--no-tool-call-mandate` retains name safety but makes the requirement a
prompt instruction.

Reasoning is split from visible text and mapped to
`reasoning_content` (Chat Completions), reasoning items (Responses), or
thinking blocks (Anthropic). `--no-thinking` disables it server-wide; request
`chat_template_kwargs` can override template settings.

Thinking *depth* is a template feature of Qwen3.8 and later: `reasoning_effort`
selects an injected instruction block, so it costs prompt tokens and no engine
support. Levels are `xhigh` (the template's own default), `medium`, and `low`.
Each protocol's native spelling is accepted and lands on the same kwarg:

| client sends | |
|---|---|
| `reasoning_effort: "low"` | Chat Completions / Completions |
| `reasoning: {"effort": "low"}` | Responses |
| `thinking: {"type": "enabled", "budget_tokens": N}` | Anthropic Messages, bucketed: `<4096` low, `<16384` medium, else xhigh |
| `thinking: {"type": "disabled"}` | Anthropic Messages, turns thinking off |
| `chat_template_kwargs: {"reasoning_effort": "low"}` | any protocol; wins over the above |

OpenAI's enum is accepted as aliases (`high`→`xhigh`, `minimal`/`none`→`low`)
so stock SDKs work unchanged, and an unknown value is a 400 rather than a
template crash. `--reasoning-effort` sets the server-wide default. Checkpoints
whose template predates the field (Qwen3.5, Qwen3.6) ignore it and render
identically, so the flag is safe to leave set across the model matrix.

## Image and video requests

Chat Completions accepts standard image parts and a parallel video extension:

```json
{
  "role": "user",
  "content": [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}},
    {"type": "image_url", "image_url": {"url": "https://example/image.jpg"}},
    {"type": "text", "text": "Compare the clip and still image."}
  ]
}
```

Responses uses `input_image` and `input_video`. Data, HTTP, and HTTPS URLs are
accepted with a 64-MiB encoded limit. Media is decoded before acquiring the
generation lock and cached by SHA-256. FFmpeg is invoked without a shell and
with local-only input protocols after the server has fetched the bytes.

The materialized media expansion determines `prompt_tokens`; the server does
not charge only the pre-expansion placeholder count. Media prompts currently
do a fresh plain-engine prefill and cannot be combined with MTP or a classic
draft model. Audio is unsupported by this Qwen family and fails clearly.

## Operations

- `--api-key key[,key...]` protects `/v1/*`; Bearer and `x-api-key` are
  accepted.
- `--cors-origins '*'` is the default; provide a comma-separated allow-list
  for exposed deployments.
- `--trace-dir DIR` or `ORACLE_TRACE_DIR` writes one directory per request
  containing the wire body, normalized messages, exact prompt, raw output,
  SSE log, and metadata.
- `/metrics` exposes Prometheus text including in-flight requests, last
  rates, and speculative counters.
- Startup prewarms and seals allocations by default. `--lazy-allocations`
  and `--seal-allocs` are advanced diagnostics.
- `--max-seq` selects context explicitly; otherwise the conservative B70
  planner chooses it and prints the result.

Keep the default bind address (`127.0.0.1`) unless authentication and network
policy are in place.
