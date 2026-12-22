# Developer guide

Implementation notes for `project/`. For setup and evaluation, see the
[root README](../README.md).

The previous version of this file described hybrid dense+sparse retrieval and
"multi-provider support" for Ollama, OpenAI and Anthropic. Neither existed in
the code. This file documents what is actually implemented, and flags the
extension points where those features *would* go.

---

## Module map

| Module | Responsibility |
|---|---|
| `config.py` | Every tunable value. Nothing configurable lives elsewhere. |
| `core/llm_factory.py` | Builds every chat and embedding model. The only place a provider is instantiated. |
| `app.py` | Gradio entry point. Builds `RAGSystem`, launches. (`config.py` loads `.env`.) |
| `api.py` | FastAPI entry point. One conversation thread per `session_id`. |
| `core/rag_system.py` | Composition root, and the one way to run a turn: `ask()` (one result) and `stream()` (typed events). |
| `core/turn_stream.py` | Maps LangGraph's stream to typed turn events; the only module that knows node names. |
| `core/chat_interface.py` | Renders turn events as a Markdown transcript; knows nothing about the graph. |
| `core/knowledge_base.py` | The one way documents get in or out: ingest, upload, clear. Re-indexing replaces, never duplicates; `index_manifest.json` records content hashes and the settings that built the index. |
| `core/conversations.py` | Conversation store: SQLite (`conversations.sqlite`) or memory, plus session expiry (`SESSION_TTL_DAYS`). |
| `db/vector_db_manager.py` | Qdrant client + Google embeddings. |
| `db/parent_store_manager.py` | Flat-file parent store with ID validation. |
| `document_chunker.py` | Header-aware parent chunks, recursive child chunks. |
| `rag_agent/graph.py` | Graph wiring only — no business logic. |
| `rag_agent/nodes.py` | Node implementations. |
| `rag_agent/edges.py` | Routing predicates. |
| `rag_agent/ledger.py` | Research ledger: searches run, parents offered, parents retrieved (from tool artifacts). |
| `rag_agent/review.py` | Draft review: parent-retrieval gate and grounding guardrail, one `Decision`. |
| `rag_agent/guardrail.py` | NLI grounding check, independently testable. |
| `rag_agent/sections.py` | Exact section lookup behind the `lookup_section` tool. |
| `rag_agent/search.py` | `CorpusSearch`: score threshold, statute scoping, widening, reranking. Shared with the retrieval eval. |
| `rag_agent/reranker.py` | Cross-encoder reranker (`RERANKER_MODEL`, default ms-marco-MiniLM-L-6-v2); `RERANKER_ENABLED`, `RERANK_CANDIDATES`. |
| `rag_agent/tools.py` | The three tools exposed to the LLM: search, retrieve parent, look up a section. |
| `statutes.py` | Which corpus statutes are repealed (IPC, CrPC) and by what; drives the answer notices. |

---

## State

Two `MessagesState` subclasses in `graph_state.py`.

**`State`** — one user turn:

| Field | Reducer | Purpose |
|---|---|---|
| `questionIsClear` | replace | Gate for the clarification interrupt |
| `conversation_summary` | replace | Rolling summary of prior turns |
| `originalQuery` | replace | Preserved for the aggregation step |
| `rewrittenQuestions` | replace | Fanned out via `Send` |
| `agent_answers` | `accumulate_or_reset` | Collects subgraph results |

`accumulate_or_reset` clears on a `{"__reset__": True}` sentinel, emitted by
`summarize_history` at the start of each turn. Without it, answers from the
previous turn leak into the current aggregation.

**`AgentState`** — one instance per sub-question:

| Field | Reducer | Purpose |
|---|---|---|
| `retrieval_keys` | `set_union` | Do-not-repeat ledger |
| `raw_evidence` | replace | Source text preserved across compression, for the guardrail |
| `tool_call_count` / `iteration_count` | `operator.add` | Research budget |
| `guardrail_retries` | `operator.add` | Rewrite budget, deliberately separate |
| `guardrail_report` | replace | Surfaced in the API response |

`raw_evidence` exists because `compress_context` deletes the raw `ToolMessage`
objects. Checking a draft against a *summary* would hide exactly the omissions
the guardrail is looking for, so the source text is carried forward explicitly.

---

## Control flow

`route_after_orchestrator_call` returns one of three things:

- `fallback_response` — budget exhausted (`MAX_ITERATIONS` or `MAX_TOOL_CALLS`)
- `tools` — the model requested tool calls
- `integrity_check` — the model produced a final answer

`route_after_integrity_check` inspects the last message: if the guardrail
appended feedback containing `GUARDRAIL_MARKER`, it routes back to the
orchestrator for a rewrite; otherwise to `collect_answer`. The retry cap is
enforced inside `integrity_check` rather than in the router, so the state update
and the limit check stay in one place.

---

## Adding a tool

```python
# rag_agent/tools.py
def _lookup_section(self, statute: str, section: str) -> str:
    """Fetch a specific section by number.

    Args:
        statute: Short statute code, e.g. 'ipc'.
        section: Section number, e.g. '378'.
    """
    ...

def create_tools(self):
    return [
        tool("search_child_chunks")(self._search_child_chunks),
        tool("retrieve_parent_chunks")(self._retrieve_parent_chunks),
        tool("lookup_section")(self._lookup_section),
    ]
```

Two things to update alongside it:

1. The do-not-repeat ledger (`rag_agent/ledger.py`) is fed by tool
   artifacts. A retrieval tool should use `response_format="content_and_artifact"`
   and `ResearchLedger.record()` should read its artifact; otherwise it will be
   re-invoked with identical arguments after compression.
2. `get_orchestrator_prompt()` in `prompts.py` describes the workflow. The model
   follows that description far more reliably than it infers usage from the
   schema alone.

Tools return **strings**, never raise. An exception inside a tool becomes an
opaque graph failure; a returned `RETRIEVAL_ERROR: ...` string lets the model
recover on its own.

---

## Swapping the LLM provider

Set two variables in `.env`, then verify:

```bash
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
python scripts/check_provider.py
```

No code changes. `core/llm_factory.py` is the only module that instantiates a
provider; `rag_system.py` calls `build_chat_model()` and knows nothing about
which backend it got.

### Adding a provider

Providers are declared as data, not code, so requirements can be validated
*before* the import is attempted — otherwise a missing package masks a missing
API key and the user sees `ModuleNotFoundError` when the real problem is an
unset variable:

```python
CHAT_PROVIDERS["anthropic"] = {
    "package": "langchain-anthropic",
    "module": "langchain_anthropic",
    "attr": "ChatAnthropic",
    "required_env": ["ANTHROPIC_API_KEY"],
    "key_arg": "api_key",
    "key_env": "ANTHROPIC_API_KEY",
}
```

Add a default model to `_DEFAULT_MODELS` in `config.py` and the package to
`requirements.txt`. `test_every_provider_spec_is_complete` will fail if the spec
is missing a field.

**Hard requirements.** The model must support `.bind_tools()`,
`.with_structured_output()` and streaming. `rewrite_query` depends on structured
output; the entire research loop depends on tool binding; the Gradio transcript
depends on streaming. Many small or heavily-quantised models via Ollama support
none of them reliably. `scripts/check_provider.py` exercises all three plus a
tool round-trip, which is the step most models actually fail — they emit one
tool call, then return empty when handed the `ToolMessage` back.

### Rate limiting

Free tiers are typically ~1 request/second, and a single user turn fans out one
subgraph per sub-question, so the bursts are concurrent. `build_chat_model()`
attaches a shared `InMemoryRateLimiter` at `LLM_REQUESTS_PER_SECOND` (default
0.9). Raise it on a paid tier, or set it to 0 to disable.

### Swapping embeddings

`EMBEDDING_PROVIDER` is `local` by default: `all-mpnet-base-v2` on CPU through
`sentence-transformers`, which is already installed for the guardrail. No key,
no rate limit, no quota — which matters most at ingestion, where a hosted API
would embed tens of thousands of chunks and can fail halfway on a free tier,
leaving a partial index.

Changing it changes the vector space:

1. `EMBEDDING_DIM` is derived automatically from the provider defaults; set it
   explicitly only for a non-default model
2. `python scripts/ingest.py --rebuild` — vectors of a different dimension
   cannot join an existing collection
3. `python scripts/check_provider.py` detects a dimension mismatch against an
   existing collection and tells you before you hit a runtime error

---

## Adding hybrid retrieval

Currently dense-only. To add BM25 sparse vectors:

1. Add `FastEmbedSparse(model_name="Qdrant/bm25")` in `VectorDbManager.__init__`
2. Declare `sparse_vectors_config` in `create_collection`
3. Switch `RetrievalMode.DENSE` to `RetrievalMode.HYBRID` and pass
   `sparse_embedding` / `sparse_vector_name` to `QdrantVectorStore`
4. `python scripts/ingest.py --rebuild`

Worth doing: section-number lookups ("section 302") are precisely where lexical
matching beats embeddings, and this corpus is full of them. Measure it with
`evals/run_eval.py retrieval` before and after.

---

## Testing

```bash
pytest                       # 56 tests, no network, no API key
pytest tests/test_guardrail.py -v
python scripts/check_deps.py
```

The guardrail tests stub the cross-encoder with fixed logits, so they assert the
*decision rule* rather than model behaviour. `get_model()` is `lru_cache`d and
loaded lazily precisely so tests can bypass it.

Not covered by tests, because they need a live API key: `rag_system.initialize()`,
the graph end-to-end, and embedding calls. `evals/run_eval.py` covers those.

---

## Observability

Set `LANGFUSE_ENABLED=true` plus keys in `.env`. The handler is attached in
`RAGSystem.get_config()`, so every node, tool call and LLM invocation is traced
under one trace per turn. Missing keys or a missing package degrade to a no-op
with a warning — tracing never blocks a request.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `OPENROUTER_API_KEY is not set` (or another provider's key) | No `.env`, or `app.py` run from a directory where `../.env` doesn't resolve |
| `402` with code `2314` from Mistral | Mistral's free plan has no API access. Use OpenRouter, or enable a paid Mistral plan |
| `429 ... temporarily rate-limited upstream` | A free OpenRouter model's host is overloaded. Set `LLM_FALLBACK_MODELS` to other `:free` models, retry later, or switch `LLM_MODEL` |
| `ModuleNotFoundError: langchain_openai` / `langchain_mistralai` | `pip install -r requirements.txt`, or you switched provider without installing its package |
| Frequent `429` errors | Lower `LLM_REQUESTS_PER_SECOND`. Groq's tokens-per-minute cap in particular is hit long before its request cap |
| `model returned no tool_calls` from check_provider | That model cannot run this agent. Use a larger one |
| Vector dimension mismatch | You changed `EMBEDDING_PROVIDER`. Run `scripts/ingest.py --rebuild` |
| `Collection ... is empty` warning | Run `python scripts/ingest.py` |
| `NO_RELEVANT_CHUNKS` on every query | Empty index, or `SEARCH_SCORE_THRESHOLD` too high |
| `INVALID_PARENT_ID` in the transcript | The model invented an ID. Harmless — it recovers. Frequent occurrences suggest the orchestrator prompt needs tightening |
| Guardrail fails everything | `GUARDRAIL_MIN_ENTAILMENT` too high for your corpus. Calibrate in the Grounding Check tab before changing it |
| First request very slow | The cross-encoder downloads on first use. The Docker image pre-fetches it |
| Qdrant "already accessed by another instance" | Local Qdrant is single-process. Don't run `app.py` and `api.py` against the same `qdrant_db/` |
