# ⚖️ Agentic RAG for Indian Legal Statutes

A multi-step retrieval pipeline over Indian legal statutes (IPC, CrPC, CPC, Motor
Vehicles Act, Indian Divorce Act), built on LangGraph. The agent decomposes a
question, searches iteratively, compresses its own research notes to stay inside
the context window, and checks its draft answer against the retrieved source text
before returning it.

> **This is research assistance, not legal advice.** Answers are generated from a
> static snapshot of statute text and may be outdated, incomplete or wrong.
> Verify everything against the official published Act.

---

## What this actually is

| | |
|---|---|
| **LLM** | Pluggable. Default **Mistral** (`mistral-large-latest`); Google, Groq and any OpenAI-compatible endpoint also supported |
| **Embeddings** | Pluggable. Default **local** `all-mpnet-base-v2` on CPU — no API key, no rate limit |
| **Vector store** | Qdrant, local on-disk by default, remote via `QDRANT_URL` |
| **Retrieval** | Dense only. Hybrid dense+BM25 is on the roadmap, not implemented |
| **Orchestration** | LangGraph — a two-level graph (turn graph + per-question research subgraph) |
| **Guardrail** | `cross-encoder/nli-deberta-v3-small`, runs locally on CPU |
| **Frontend** | Gradio (`project/app.py`) and FastAPI (`project/api.py`) |

An earlier version of this README described a fully local Qwen-2.5-via-LM-Studio
setup with `all-mpnet-base-v2` embeddings and hybrid retrieval, while the code
ran Gemini. Providers are now selected in one place (`core/llm_factory.py`) from
`config`, so the README cannot drift from the code the same way again.

### Choosing a provider

Free-tier limits move constantly — **verify before relying on these**. As of
December 2026:

| Provider | Free tier | Tool calling | Notes |
|---|---|---|---|
| **OpenRouter** (default) | `:free` models: ~20 req/min, ~50 req/day without credit | Yes, on many free models | `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`. Default model `z-ai/glm-5.3:free`. Each free model has one upstream host, often overloaded at peak times (429): set `LLM_FALLBACK_MODELS` to other `:free` models and OpenRouter tries them in order |
| Mistral | **None for the API** | Yes | The free plan no longer includes API access (HTTP 402, code 2314). Needs a paid plan or pay-as-you-go |
| Google Gemini | Daily request cap, shown in AI Studio | Yes | Free-tier prompts may be used to improve Google products |
| Groq | ~30 req/min, but only ~6-12K **tokens/min** | Yes | Extremely fast. The TPM ceiling is the problem here: one retrieval-heavy prompt can consume a full minute's budget |
| OpenAI-compatible | Varies | Varies | Together, DeepSeek, vLLM, Ollama, LM Studio. Set `OPENAI_BASE_URL` |

Budget for 10-20 LLM calls per question: a question fans out into
sub-questions, each running an orchestrator loop with tool calls, compression
and possibly a guardrail retry. On OpenRouter's free allowance of ~50
requests/day, that is a handful of questions a day; check models with
`python scripts/check_provider.py` before relying on one.

Switching is one line in `.env`:

```bash
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
```

Then **verify it can actually run the agent**:

```bash
python scripts/check_provider.py
```

This is not optional ceremony. The agent requires tool calling *and* structured
output *and* streaming, and many cheap models support only some of them — a gap
that otherwise surfaces as a confusing graph error mid-conversation.

### Embeddings run locally by default

`all-mpnet-base-v2` via `sentence-transformers`, which is already a dependency
for the guardrail. No key, no rate limit, no quota consumed.

This matters most at ingestion. Embedding tens of thousands of child chunks
through a hosted API is the single heaviest quota burn in the project, and on a
free tier it can fail halfway through and leave a partial index. Locally it is
a few CPU-minutes and costs nothing. Set `EMBEDDING_PROVIDER=mistral` or
`google` if you would rather trade quota for speed.

Changing the embedding provider changes the vector space, so it requires
`python scripts/ingest.py --rebuild`. `check_provider.py` detects a dimension
mismatch against an existing collection and tells you.

---

## Quick start

```bash
git clone <your-repo-url> && cd Agentic-RAG-System
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then set OPENROUTER_API_KEY

python scripts/check_provider.py # confirm the provider can run the agent
python scripts/ingest.py         # builds parent_store/ and qdrant_db/
python project/app.py            # http://127.0.0.1:7860
```

Get an OpenRouter key at openrouter.ai (Keys) — free, no credit card.

`parent_store/` and `qdrant_db/` are **generated artefacts** and are gitignored.
`scripts/ingest.py` rebuilds both from `markdown_docs/`. If you are upgrading from
an older checkout that committed them, see `CHANGES.md`.

Run the API instead of the UI:

```bash
cd project && uvicorn api:app --port 8000
curl -s localhost:8000/health
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"query":"What is the punishment for theft under the IPC?"}'
```

---

## Architecture

```
                     ┌──────────────────┐
   user turn ───────▶│ summarize_history│
                     └────────┬─────────┘
                              ▼
                     ┌──────────────────┐   unclear    ┌─────────────────────┐
                     │  rewrite_query   ├─────────────▶│ request_clarification│
                     └────────┬─────────┘              └─────────────────────┘
                              │ clear → Send() one subgraph per sub-question
        ┌─────────────────────┴──────────────────────┐
        ▼                                            ▼
┌───────────────────────── research subgraph ──────────────────────────┐
│  orchestrator ──tool calls──▶ tools ──▶ should_compress_context       │
│       ▲                                    │            │             │
│       │                          under budget      over budget        │
│       │                                    │            ▼             │
│       └────────────────────────────────────┘   compress_context       │
│       │ no tool calls                                                 │
│       ▼                                                               │
│  integrity_check ──fail──▶ back to orchestrator (max 2 retries)       │
│       │ pass                                                          │
│       ▼                                                               │
│  collect_answer                                                       │
└───────────────────────────────────────────────────────────────────────┘
                              ▼
                      aggregate_answers ──▶ final response
```

### Design decisions worth knowing about

**Parent-child chunking.** Retrieval matches against 500-character child chunks,
but the agent pulls back the whole header-delimited parent section. In statutory
text a proviso three paragraphs down can invert the meaning of the clause above
it, so returning an isolated matching paragraph is actively dangerous.

**Growing compression budget.** `should_compress_context` allows
`BASE_TOKEN_THRESHOLD + 0.9 × summary_tokens`, so a long research chain is not
forced to re-compress on every turn as its notes accumulate.

**A do-not-repeat ledger.** Every executed search query and retrieved parent ID
is tracked in `retrieval_keys` and appended to the compressed summary. Without
it, agents reliably re-run the same search after their raw messages are dropped.

**Sequential parent retrieval.** The agent fetches one parent at a time rather
than dumping ten sections into one prompt. This began as a memory workaround and
turned out to also improve multi-hop behaviour — the model notices a gap and
searches again instead of drowning.

---

## The grounding guardrail

Two checks run in `integrity_check` before an answer is finalised.

**Gate 1 — parent retrieval.** If search offered parent IDs and the agent
retrieved none, the draft is rejected: it was written from ~500-character
fragments, and in statutory text the sentence that decides the answer is often
just outside that window. The gate fires only when parents were actually
offered, so a legitimate "I cannot answer this" is never blocked. Disable with
`REQUIRE_PARENT_RETRIEVAL=false`.

**Gate 2 — grounding.** `rag_agent/guardrail.py` scores the draft against the
raw retrieved passages using an NLI cross-encoder. A draft is rejected if:

1. **any** retrieved chunk *contradicts* it (contradiction > 0.50), **or**
2. **no** retrieved chunk *entails* it (best entailment < 0.30).

The second condition is the one that matters most. A fabricated answer does not
usually register as contradictory — it registers as **neutral**, because it is
simply unrelated to the source. A contradiction-only check waves those through.

On rejection the agent receives explicit feedback and rewrites, up to
`MAX_GUARDRAIL_RETRIES` (default 2), counted separately from the research budget
so a guardrail loop cannot starve retrieval.

**Honest limitations:**

- The cross-encoder has a 512-token window. Premises are chunked and the
  hypothesis truncated; a claim whose support straddles a chunk boundary can be
  scored unsupported.
- NLI entailment is a proxy for legal correctness, not a proof of it. It catches
  gross fabrication and dropped obligations. It does **not** verify that a cited
  section number is the right one.
- If no context was retrieved at all, the guardrail abstains rather than
  blocking — otherwise it would reject legitimate "I cannot answer this" replies.
- Neither gate catches a bad *inference* drawn from individually-true fragments.
  Gate 1 forces the full section to be read; gate 2 checks each statement is
  entailed. A wrong conclusion assembled from true premises passes both.

You can score any draft/context pair by hand in the **Grounding Check** tab.

---

## Evaluation

The repo ships ~5,600 gold Q&A pairs. `evals/run_eval.py` uses them:

```bash
python evals/run_eval.py retrieval --limit 200   # recall@k, MRR — no LLM calls
python evals/run_eval.py answer    --limit 25    # LLM-judged accuracy + unsupported-claim rate
python evals/run_eval.py guardrail --limit 25    # ablation: guardrail on vs off
```

Results land in `evals/results/<mode>-<timestamp>.json` with the seed recorded,
so runs are comparable.

### Results

<!-- Fill this in from your own run. Do not publish numbers you have not measured. -->

| Metric | Value | Config |
|---|---|---|
| recall@5 (retrieval) | _run `evals/run_eval.py retrieval`_ | n=200, seed=13 |
| Answer accuracy (full credit) | _run `evals/run_eval.py answer`_ | n=25, judge=gemini-2.5-flash |
| Unsupported-claim rate, guardrail **off** | _run `evals/run_eval.py guardrail`_ | n=25 |
| Unsupported-claim rate, guardrail **on** | _run `evals/run_eval.py guardrail`_ | n=25 |
| Median latency | _measured_ | |

The previous README claimed the system had been "successfully stress-tested
against brutal legal retrieval traps." No harness existed to support that. Rather
than restate the claim, this section is left for numbers you have actually
produced — the ablation row is the one that tells you whether the guardrail earns
its latency.

---

## Project layout

```
project/
  app.py                  Gradio entry point
  api.py                  FastAPI entry point (per-session threads)
  config.py               Single source of truth for all settings
  document_chunker.py     Parent-child markdown chunking
  statutes.py             Which statutes are repealed, and by what
  utils.py                Token estimation, PDF→markdown, logging setup
  core/
    llm_factory.py        Builds every chat/embedding model from config
    rag_system.py         Wires everything; runs turns: ask() / stream()
    turn_stream.py        Typed turn events mapped from the graph stream
    chat_interface.py     Renders turn events as a Markdown transcript
    knowledge_base.py     Ingest / upload / clear; content hashes + index manifest
    conversations.py      SQLite conversation store + session expiry
    observability.py      Optional Langfuse tracing
  db/
    vector_db_manager.py  Qdrant + Google embeddings
    parent_store_manager.py  Flat-file parent store, with ID validation
  rag_agent/
    graph.py              Graph construction
    graph_state.py        State schemas and reducers
    nodes.py              Node implementations
    edges.py              Routing functions
    ledger.py             What was searched, offered and retrieved
    review.py             Draft review: parent-retrieval gate + grounding
    guardrail.py          NLI grounding check
    search.py             CorpusSearch: threshold, scoping, widening, reranking
    reranker.py           Cross-encoder second-stage reranking
    sections.py           Exact section lookup (lookup_section tool)
    tools.py              search_child_chunks / retrieve_parent_chunks / lookup_section
    prompts.py            System prompts (all six are used)
  ui/
    gradio_app.py, css.py
    compat.py               Gradio 5/6 API differences, resolved by introspection
scripts/
  ingest.py               Rebuild parent_store/ + qdrant_db/
  check_provider.py       Verify a provider supports tools + structured output
  check_deps.py           Fail if an import is missing from requirements
evals/
  run_eval.py             Retrieval / answer / guardrail-ablation harness
tests/                    pytest, no network or API key required
```

## Configuration

Everything lives in `project/config.py`, overridable via `.env`. Notable knobs:

| Setting | Default | Effect |
|---|---|---|
| `LLM_PROVIDER` | `mistral` | `mistral` / `google` / `groq` / `openai_compatible` |
| `EMBEDDING_PROVIDER` | `local` | `local` / `mistral` / `google` |
| `LLM_REQUESTS_PER_SECOND` | 0.9 | Client-side throttle; 0 disables |
| `SEARCH_SCORE_THRESHOLD` | 0.5 | Minimum relevance score for a child chunk |
| `MAX_TOOL_CALLS` / `MAX_ITERATIONS` | 8 / 10 | Research budget per sub-question |
| `BASE_TOKEN_THRESHOLD` | 2000 | When compression kicks in |
| `CHILD_CHUNK_SIZE` | 500 | Retrieval granularity |
| `MAX_PARENT_SIZE` | 4000 | Above this, a section is sub-split |
| `REQUIRE_PARENT_RETRIEVAL` | true | Reject answers written from child chunks alone |
| `MAX_PARENT_GATE_RETRIES` | 2 | Retrieval retries before releasing under-sourced |
| `GUARDRAIL_ENABLED` | true | Set false to skip the NLI check |
| `MAX_GUARDRAIL_RETRIES` | 2 | Rewrite attempts before releasing unverified |

Changing `CHILD_CHUNK_SIZE`, `MAX_PARENT_SIZE` or `HEADERS_TO_SPLIT_ON` requires
`python scripts/ingest.py --rebuild`.

## Development

```bash
pip install -r requirements-dev.txt
pytest                        # 77 tests, no network required
python scripts/check_deps.py  # catches requirements drift
ruff check project scripts evals tests
```

## Roadmap

- Hybrid dense + BM25 retrieval (Qdrant sparse vectors) — statute lookups by
  section number are exactly where lexical matching beats embeddings
- Persist checkpoints with `SqliteSaver` so sessions survive a restart
- A reranker between child search and parent retrieval
- Publish the eval table above and keep it current

## License

MIT — see `LICENSE`. The bundled statute texts and QA dataset carry their own
terms; see `dataset_card.json`.
