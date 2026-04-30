# OSINTG Brief Implementation Notes

This fork follows the April 2026 OSINTG command-dashboard brief.

## Skeleton

World Monitor remains the primary UI skeleton:

- Vite + TypeScript command dashboard
- globe.gl / deck.gl / MapLibre map stack
- existing live-feed and country/risk panels
- existing AI analyst panel, now tuned for local model routing

ShadowBroker is kept as a reference for FastAPI ingestion, MapLibre operational layers, and region dossier patterns. It is not vendored into this app.

## Local Model Path

The model provider order is now:

1. `litellm`
2. `ollama`
3. `generic`
4. `openrouter`
5. `groq`

Use LiteLLM as the stable OpenAI-compatible endpoint and route its `local-osint` model to the active Ollama model. For a first local workstation run, the `ollama` provider can also call native Ollama/Lemonade `/api/chat` directly.

Recommended private local env:

```env
WORLDMONITOR_SELF_HOSTED=true
VITE_WORLDMONITOR_SELF_HOSTED=true

LITELLM_API_URL=http://localhost:4000/v1/chat/completions
LITELLM_MODEL=local-osint
LLM_TOOL_PROVIDER=litellm
LLM_TOOL_MODEL=local-osint
LLM_REASONING_PROVIDER=litellm
LLM_REASONING_MODEL=local-osint
```

Direct local Ollama/Lemonade bootstrap:

```bash
OLLAMA_API_URL=http://127.0.0.1:11434
OLLAMA_MODEL=Qwen3.6-35B-A3B-GGUF:latest
OLLAMA_NUM_CTX=232166

LLM_TOOL_PROVIDER=ollama
LLM_TOOL_MODEL=Qwen3.6-35B-A3B-GGUF:latest
LLM_REASONING_PROVIDER=ollama
LLM_REASONING_MODEL=Qwen3.6-35B-A3B-GGUF:latest
```

## Frame Lab Motif

WM Analyst now understands the requested framing workflow:

```text
one story -> three headlines -> three meanings
```

When a user asks for framing, narratives, competing headlines, meanings, or interpretation, the analyst prompt directs the model to answer with:

- `COMMON GROUND`
- `THREE HEADLINES`
- `THREE MEANINGS`
- `WHAT TO VERIFY`

Each interpretation should be labelled as documented, reported, inferred, or speculative.

## Self-Hosted Unlock

For private research deployments only, set:

```env
WORLDMONITOR_SELF_HOSTED=true
VITE_WORLDMONITOR_SELF_HOSTED=true
```

This unlocks premium analyst surfaces without subscription checks. Do not enable it on a public or commercial multi-user service unless that is intentional and licence-compliant.
