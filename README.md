# Infinity AI Service

Python service boundary for Infinity AI orchestration, LLM calls, trace capture, and deterministic expert routing support. The service uses the SharingMinds Next.js app for platform data and persistence. Run the local commands below from this repository root.

## Canonical Runtime

`app/orchestration/simple_pipeline.py` is the only conversation runtime. It builds the
LangGraph used by both the API and Studio:

```text
load context -> dialogue decision + safety -> policy/progress gate
                                             |
                                             +-> direct response -------+
                                             +-> support plan -> read --+-> move-specific response
                                             +-> session plan -> read --+          |
                                                               optional goal evaluation -> persist
```

The dialogue controller calls one provider-native `decide` function and selects one semantic move:
`direct_reply`, `clarify`, `provide_value`, `find_support`, `query_sessions`, or `pause`. It emits no
user-facing prose or UI blocks. Python validates the decision, independently owns authorization,
conversation-progress limits, deterministic ranking, and platform execution, then a small
move-specific structured composer writes the reply. The model never decides whether a platform
action is authorized.

The emergency clarification ceiling is 9 consecutive clarification turns. The controller
can recommend mentors earlier when it has enough information for a useful search.

The controller does not carry search facets, session filters, or free-form response instructions.
Those details are produced by a small typed planner only after `find_support` or `query_sessions` is
selected. Question recognition and the question itself are separate composer fields; ordinary value
replies render as insights unless the user explicitly requested a structured artifact.

There is no agent/tool loop. A turn performs zero or one bounded platform read; mentor and content
retrieval cannot be combined in one decision. Malformed native decisions receive one provider-side
contract correction. A decision that violates conversation-progress policy receives one semantic
replan and then fails loudly. Provider fallback remains isolated in the LLM router and does not
alter decision semantics. The runtime does not route with phrase lists, rewrite actions from keyword
matches, or substitute canned assistant copy.

The current user turn is sent once. Context consists of the durable conversation summary,
typed facts, an unresolved interaction when present, at most three prior turns, at most two
authorized cross-chat memories. The controller and response-composer context packs each have a hard
approximate budget of 2,200 tokens. The composer receives only the selected move, compact grounded
context, and the current authoritative tool result; older context is omitted deterministically.
Conditional support/session planners use a separate approximate budget of 1,400 tokens.

## Local API

From Windows PowerShell:

```powershell
uv sync --group dev
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Platform Tool Boundary

The native command loop may request read-only platform context, but Next.js remains authoritative for
authentication, booking access, subscriptions, payments, and booking mutations. The active
graph currently executes these typed platform operations:

- expert candidate retrieval
- public resource candidate retrieval
- authenticated, bounded session queries

`query_sessions` supports three modes: a compact summary with at most three upcoming
sessions, a filtered and cursor-paginated search with at most five results, and detail for
one grounded session ID. Every database query is scoped to the authenticated actor as
mentee. Anonymous requests return `authentication_required` without querying or exposing
session rows. The tool never returns a complete history, meeting URLs, private notes,
payment data, or authorization decisions. LangGraph stores only the last five returned
session references for follow-ups such as "the first one". Meeting transcripts and AI
session summaries are not currently available and must not be inferred from booking
metadata; they will be separate artifacts linked to a session ID when implemented.

## Docker: Python Service Only

The Docker setup in this folder runs only the Infinity AI Python service. It does not run the Next.js app, Supabase, or a reverse proxy.

Secrets and feature flags must stay outside the image. Do not commit `.env`.

### Build Locally

From Windows PowerShell:

```powershell
docker compose build
```

### Run Locally With Current Service Env

This uses the `.env` file in this repository and binds the container to localhost:

```powershell
docker compose up -d
docker compose logs -f infinity-ai
```

Health check:

```powershell
curl http://127.0.0.1:8000/health
```

Stop:

```powershell
docker compose down
```

### Run On A VM Without Losing Env

Copy the current service env to a server-only location on the VM:

```bash
sudo mkdir -p /opt/infinity-ai/env
sudo cp /path/to/sm-infinity-chatbot/.env /opt/infinity-ai/env/infinity-ai.env
sudo chmod 600 /opt/infinity-ai/env/infinity-ai.env
```

Then run the service with that env file:

```bash
cd /opt/infinity-ai/app
INFINITY_AI_ENV_FILE=/opt/infinity-ai/env/infinity-ai.env docker compose up -d --build
docker compose logs -f infinity-ai
```

By default the Compose file binds to `127.0.0.1:8000`, which keeps the Python service private on the VM. If the Next.js app runs on the same VM, configure it to call:

```text
INFINITY_AI_SERVICE_URL=http://127.0.0.1:8000
```

If Next.js runs on a different VM, expose the service only on a private network or behind a firewall:

```bash
INFINITY_AI_BIND_HOST=0.0.0.0 INFINITY_AI_BIND_PORT=8000 INFINITY_AI_ENV_FILE=/opt/infinity-ai/env/infinity-ai.env docker compose up -d
```

Do not expose this service directly to browsers.

## LLM Provider Routing

Infinity AI uses an internal LLM router so orchestration can call one provider interface while provider/model choice stays configurable.

Common provider routing env:

```text
INFINITY_AI_LLM_PROVIDER=router
INFINITY_AI_LLM_PROVIDER_ORDER=gemini,codex_lb,freellm
INFINITY_AI_LLM_STRICT_STRUCTURED_OUTPUT=true
INFINITY_AI_LLM_REQUEST_TIMEOUT_SECONDS=45
INFINITY_AI_LLM_MAX_OUTPUT_TOKENS=1536
INFINITY_AI_LLM_MAX_RETRIES=1
INFINITY_AI_LLM_RATE_LIMIT_BACKOFF_SECONDS=0.75
INFINITY_AI_LLM_DISALLOWED_PROVIDERS=
INFINITY_AI_LLM_DISALLOWED_MODELS=
INFINITY_AI_LLM_ALLOWED_FALLBACK_MODELS=
INFINITY_AI_LLM_PRICING_JSON=
```

The admin AI Usage ledger snapshots token counts, rates, and USD cost for each
completed model call. Gemini 2.5 Flash-Lite uses Google's standard paid-tier list
rates by default. Custom or contracted rates can be supplied as JSON keyed by
`provider:model`, for example:

```text
INFINITY_AI_LLM_PRICING_JSON={"provider:model":{"inputPerMillionUsd":1,"cachedInputPerMillionUsd":0.1,"outputPerMillionUsd":5,"source":"contract-2026"}}
```

Provider API keys:

```text
INFINITY_AI_GEMINI_API_KEY=
INFINITY_AI_GEMINI_THINKING_LEVEL=medium
INFINITY_AI_GEMINI_THINKING_BUDGET=0
INFINITY_AI_GROQ_API_KEY=
INFINITY_AI_GROQ_MAX_OUTPUT_TOKENS=1024
INFINITY_AI_GROQ_REASONING_EFFORT=low
INFINITY_AI_OPENROUTER_API_KEY=
INFINITY_AI_OPENAI_API_KEY=
INFINITY_AI_AZURE_API_KEY=
INFINITY_AI_AZURE_ENDPOINT=
INFINITY_AI_AZURE_API_VERSION=2024-05-01-preview
INFINITY_AI_CODEX_LB_API_KEY=
INFINITY_AI_CODEX_LB_BASE_URL=http://127.0.0.1:2455/v1
INFINITY_AI_CODEX_LB_REASONING_EFFORT=medium
INFINITY_AI_FREELLM_API_KEY=
INFINITY_AI_FREELLM_BASE_URL=http://127.0.0.1:31415/v1
```

Task-specific model envs:

```text
INFINITY_AI_LLM_PLANNER_MODEL=
INFINITY_AI_LLM_COMPOSER_MODEL=
INFINITY_AI_LLM_SUMMARIZER_MODEL=
```

Provider-specific task model envs are also supported, such as:

```text
INFINITY_AI_GEMINI_PLANNER_MODEL=gemini-3.6-flash
INFINITY_AI_GEMINI_COMPOSER_MODEL=gemini-3.6-flash
INFINITY_AI_GEMINI_SUMMARIZER_MODEL=gemini-3.6-flash
INFINITY_AI_GROQ_PLANNER_MODEL=openai/gpt-oss-20b
INFINITY_AI_GROQ_COMPOSER_MODEL=openai/gpt-oss-20b
INFINITY_AI_GROQ_SUMMARIZER_MODEL=openai/gpt-oss-20b
INFINITY_AI_OPENROUTER_MODEL=
INFINITY_AI_OPENROUTER_PROVIDER_ORDER=
INFINITY_AI_AZURE_MODEL=
INFINITY_AI_AZURE_PLANNER_MODEL=
INFINITY_AI_AZURE_COMPOSER_MODEL=
INFINITY_AI_AZURE_SUMMARIZER_MODEL=
INFINITY_AI_CODEX_LB_MODEL=gpt-5.6-luna
INFINITY_AI_CODEX_LB_PLANNER_MODEL=gpt-5.6-luna
INFINITY_AI_CODEX_LB_COMPOSER_MODEL=gpt-5.6-luna
INFINITY_AI_CODEX_LB_SUMMARIZER_MODEL=gpt-5.6-luna
INFINITY_AI_FREELLM_MODEL=auto
INFINITY_AI_FREELLM_PLANNER_MODEL=auto
INFINITY_AI_FREELLM_COMPOSER_MODEL=auto
INFINITY_AI_FREELLM_SUMMARIZER_MODEL=auto
```

Gemini defaults to `gemini-3.6-flash`. GenerateContent requests use the
configured thinking budget (`0` by default) for Gemini 2.5 and the configured
thinking level (`medium` by default) for Gemini 3.

Groq GPT-OSS requests default to `reasoning_effort=low`. This keeps reasoning inside the bounded structured-output completion budget; `medium` and `high` remain explicit configuration choices for tasks with larger output allowances.

OpenRouter is intentionally constrained: configure an explicit model and `INFINITY_AI_OPENROUTER_PROVIDER_ORDER`; the adapter sends `allow_fallbacks=false` and `require_parameters=true`.

Azure AI Foundry is supported through the provider name `azure`. Configure `INFINITY_AI_AZURE_ENDPOINT`, `INFINITY_AI_AZURE_API_KEY`, and either `INFINITY_AI_AZURE_MODEL` or task-specific Azure model envs. The endpoint can be a Foundry Models endpoint such as `https://<resource>.services.ai.azure.com`, an Azure OpenAI resource endpoint such as `https://<resource>.openai.azure.com`, or a full Azure Responses API URL such as `https://<resource>.cognitiveservices.azure.com/openai/responses?api-version=...`. The adapter normalizes Foundry Models and Azure OpenAI resource endpoints to `/models` and `/openai/v1` respectively, supports full `/openai/responses` URLs directly, and keeps strict structured output validation enabled. Foundry Models uses `INFINITY_AI_AZURE_API_VERSION`, defaulting to `2024-05-01-preview`.

Codex-LB uses its OpenAI-compatible `/v1` endpoint. The local configuration routes every task to `gpt-5.6-luna` with `reasoning_effort=medium` first and uses FreeLLM only if Codex-LB fails.

## LangGraph Studio Local Dev

LangGraph Studio support is local/dev-only. It is for inspecting the graph shape and node traces during development. It does not replace the production review path, which remains the internal/admin trace endpoint in the Next.js platform:

```text
GET /api/internal/infinity-ai/conversations/:conversationId/trace
```

Studio uses the canonical graph factory, configured providers, and the real Next.js
platform bridge. Studio runs therefore create the same persisted turns and traces as API
runs. Use local development accounts and conversations only.

From Windows PowerShell:

```powershell
uv sync --group dev
uv run --with "langgraph-cli[inmem]" langgraph dev --config .\langgraph.json
```

Open the LangGraph Studio URL printed by the CLI. The local graph name is:

```text
infinity_ai
```

Provider credentials and `INFINITY_AI_INTERNAL_SECRET` are loaded from the service `.env`.
Do not put secrets in `langgraph.json` or commit local `.env` files.

Useful import/config validation:

```powershell
uv run python -m json.tool .\langgraph.json
uv run python -c "from app.orchestration.studio import graph; print(graph is not None)"
```

Each Studio invocation requires the same runtime inputs used by the API:

```json
{
  "platform_base_url": "http://localhost:3000",
  "conversation_id": "<development conversation UUID>",
  "user_message": "<message>",
  "actor": {
    "authenticated": false,
    "surface": "langgraph_studio",
    "anonymousSessionId": "<development session UUID>"
  }
}
```

## Local Smoke Run Capture

Completed and failed local/staging conversation turns are written as one sanitized JSON file per turn:

```text
logs/smoke-runs/*.json
```

The files are gitignored. Records include graph ids, actor type, user message, response blocks, provider/model attempts, LLM calls, token usage, node traces, signal updates, memory update count, selected candidate score breakdowns, recommendation summary, and failure details when present. API keys, auth headers, cookies, bearer tokens, internal secrets, and service-role keys are redacted before writing.

Review the latest run from Windows PowerShell:

```powershell
$latest = Get-ChildItem .\logs\smoke-runs\*.json | Sort-Object LastWriteTime | Select-Object -Last 1
Get-Content $latest.FullName -Raw
```

## Tests

From Windows PowerShell:

```powershell
uv run --group dev pytest -q
```
