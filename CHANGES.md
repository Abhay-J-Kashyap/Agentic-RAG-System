# Changes

What was changed and why. Ordered by severity.

## Migration steps (do these once)

The generated artefacts were previously committed. Untrack them:

```bash
git rm -r --cached parent_store qdrant_db
git commit -m "Untrack generated artefacts; rebuilt by scripts/ingest.py"
```

`parent_store/` stays on disk and keeps working — the metadata keys and ID
format are unchanged, so **no re-ingest is required** unless you change the
chunking settings.

Duplicated source files can also go. `MVA.md`, `cpc.md`, `ida.md` at the repo
root duplicate `markdown_docs/`, and `project/markdown_docs/` duplicates the
root copy:

```bash
git rm MVA.md cpc.md ida.md
git rm -r project/markdown_docs project/parent_store
```

Then:

```bash
pip install -r requirements.txt
cp .env.example .env      # set GOOGLE_API_KEY
pytest
python project/app.py
```

---

## Blocking bugs

**`app.py` crashed on startup.** `demo.launch(css=custom_css)` — `css` is a
`gr.Blocks()` argument, not a `launch()` argument, so this raised `TypeError`.
Moved into `gr.Blocks(css=custom_css, ...)`, which also means the 273 lines of
CSS now actually apply.

**Hardcoded Windows Tesseract paths.** `app.py` set
`C:\Program Files\Tesseract-OCR\...` and imported `pytesseract`, which was not
in `requirements.txt` and is not used anywhere in the codebase. Removed.

**Three uninstalled module-level imports in `ui/gradio_app.py`.** `ragas`,
`datasets` and `langchain_openai` were imported at module scope and never used —
`run_ragas_ui` actually ran the NLI cross-encoder. Removed.

**`requirements.txt` was missing over half the imports.** Absent: `gradio`,
`sentence-transformers`, `numpy`, `torch`, `ragas`, `datasets`,
`langchain-openai`, `pytesseract`. A clean `pip install -r requirements.txt`
could not start the app. Now complete, and `scripts/check_deps.py` fails the
build if it drifts again.

**The API was single-user.** `RAGSystem.thread_id` was one UUID set in
`__init__` and reused for every `/ask` request, so concurrent callers shared one
conversation checkpoint and read each other's history. `get_config()` now takes
a `thread_id`; `/ask` accepts and returns a `session_id`. Added
`POST /sessions/{id}/reset`.

**`CORSMiddleware` used `allow_origins=["*"]` with `allow_credentials=True`.**
Browsers reject that combination outright. Origins now come from
`CORS_ALLOWED_ORIGINS`, and credentials are enabled only when the list is not a
wildcard.

---

## The guardrail

**It silently did nothing on most queries.** `integrity_check` read
`state["context_summary"]`, which is only written by `compress_context`, which
only runs when the token budget is exceeded. On any query short enough to stay
under threshold, the premise was `""` and the function returned immediately.
The headline feature was inactive on exactly the queries that make up most
traffic.

It now scores against raw `ToolMessage` content, plus `raw_evidence` preserved
across compression. The compressed summary is a last-resort fallback only —
comparing a summary against a summary hides the omissions the check exists to
find.

**The pass rule missed the main failure mode.** The old rule was
`contradiction < 0.5 → pass`. A fabricated answer does not register as
contradictory to an NLI model; it registers as **neutral**, because it is
unrelated to the source. Those passed cleanly. The rule is now: fail if any
chunk contradicts, **or** if no chunk entails
(`GUARDRAIL_MIN_ENTAILMENT`, default 0.30).

**512-token truncation was silent.** A multi-thousand-token context was
truncated to roughly its first 400 words with no indication. Premises are now
chunked on paragraph boundaries and scored individually, with `max` taken across
chunks.

**The retry loop shared the research budget.** A guardrail rejection routed back
to the orchestrator and consumed `MAX_ITERATIONS`. Now capped separately at
`MAX_GUARDRAIL_RETRIES` (2); on exhaustion the draft is released with
`guardrail.passed = null` rather than looping.

**The model loaded at module import.** `CrossEncoder(...)` at the top of
`nodes.py` made the module unimportable offline and forced a model download
during unit tests. Moved into `guardrail.get_model()` behind `lru_cache`.

**Extracted to `rag_agent/guardrail.py`** so the decision rule is testable
without the graph. `evaluate()` returns a `GuardrailVerdict` carrying per-chunk
scores, now surfaced in the API response and the UI.

---

## The three contradictory stories

The root README described local Qwen 2.5 via LM Studio with `all-mpnet-base-v2`
embeddings and a DeBERTa guardrail. `project/README.md` described hybrid
dense+sparse retrieval and multi-provider support. The `Dockerfile` installed
Ollama and pulled `qwen3:4b`. `config.py` set `LLM_MODEL = "aalap"`. The code
ran Gemini 2.5 Flash with Google embeddings, dense-only.

A reviewer hits that contradiction in the first five minutes and discounts
everything else in the README — including the parts that were true.

- Both READMEs rewritten to describe the Gemini/dense implementation, with the
  correction stated explicitly rather than quietly.
- Ollama layer removed from the `Dockerfile` (several GB of unused download).
- Dead config removed: `LLM_MODEL = "aalap"`, `SPARSE_MODEL`,
  `SPARSE_VECTOR_NAME`, `MIN_PARENT_SIZE`, `DENSE_MODEL`.
- `# Main LLM running via LM Studio`, sitting directly above the Gemini
  constructor, removed.
- Hybrid retrieval moved to a Roadmap section with implementation notes.

---

## Evaluation and tests

Neither existed. The README claimed the system had been "successfully
stress-tested against brutal legal retrieval traps" with no harness, no numbers
and no golden set — while shipping ~5,600 gold Q&A pairs that nothing read.

**`evals/run_eval.py`** — three modes:

- `retrieval` — recall@k and MRR by token overlap. No LLM calls, deterministic.
- `answer` — full pipeline, LLM-judged for correctness and unsupported claims.
- `guardrail` — runs `answer` twice, guardrail on and off, and reports the delta.

Seeded and timestamped into `evals/results/`. The README table is left blank
for you to fill from a real run rather than restating an unmeasured claim.

**`tests/` — 43 passing tests**, no network or API key required, covering state
reducers, parent-store validation and traversal rejection, chat-stream parsing,
chunking, and the guardrail decision rule (with a stubbed model).

**`scripts/ingest.py`** — rebuilds `parent_store/` and `qdrant_db/` from
`markdown_docs/`, with `--rebuild`, `--dry-run` and batched embedding calls with
progress reporting.

**`scripts/check_deps.py`** — AST-walks every import and fails if one is missing
from requirements.

---

## Security and correctness

**Path traversal in `ParentStoreManager.load`.** The file path was built by
string interpolation from a parent ID supplied by an LLM tool call — untrusted
input. `../../etc/passwd` would have been read. Now validated against
`^[A-Za-z0-9][\w.-]*_parent_\d+$` with a resolved-path containment check, and
covered by tests.

**`get_collection` swallowed exceptions and returned `None`.** Callers then
failed much later with an unrelated `AttributeError`. Now raises `RuntimeError`
with the original cause.

**`score_threshold` was a silent no-op.** `similarity_search(..., score_threshold=0.7)`
is ignored by most vector-store adapters. Switched to
`similarity_search_with_relevance_scores` with explicit filtering against
`config.SEARCH_SCORE_THRESHOLD`.

**Startup errors were swallowed.** `api.py` caught the initialization exception,
printed it, and continued — `/health` then reported "starting" forever. The
error is now recorded and returned.

**Partial ingestion left orphaned markdown.** If chunking failed after the
markdown was written, the file remained, so the document was permanently
"skipped as duplicate" on retry. Now cleaned up on failure.

---

## Code quality

- `DocumentChuncker` → `DocumentChunker`.
- `from .nodes import *` / `from .edges import *` → explicit imports.
- `config.HEADERS_TO_SPLIT_ON` was dead; the chunker hardcoded its own list.
  Config now holds the real values and the chunker reads them.
- Removed dead `_retrieve_many_parent_chunks` (never registered as a tool).
- Removed three unused prompts (`get_legal_generation_prompt`,
  `get_legal_integrity_grader_prompt`, `get_legal_query_rewrite_prompt`) — all
  written for a contract-clause corpus, not statutes. The six that remain are
  all called, and have been retuned for statutory language.
- Removed the unreachable duplicate `except` block in `run_ragas_ui`.
- `print()` → `logging` throughout, with `configure_logging()` in `utils.py`.
- Bare `except:` in `utils.py` narrowed; tokenizer cached with `lru_cache`.
- `clear_chat_handler` called `reset_thread()` after `clear_session()` had
  already done so, deleting a thread that had just been created.
- The Gradio transcript was rebuilt on every stream event including ones that
  changed nothing; now only re-renders when state actually changed.
- Tab renamed "Ragas Evaluation" → "Grounding Check". It never ran RAGAS, and
  its "15-20 minutes on local hardware" warning described a computation that did
  not happen. It now reports per-chunk NLI scores and points at
  `evals/run_eval.py` for dataset metrics.
- `gr.Chatbot` / `gr.ChatInterface` moved to `type="messages"`.
- Added a "not legal advice" notice to the UI, the API description and the
  system prompt.

---

## Still open

Deliberately not done here — these need your judgement or a live key:

1. **Fill in the README results table.** Highest-leverage remaining item by a
   wide margin. `python evals/run_eval.py guardrail --limit 25` gives you the
   ablation row.
2. **Calibrate `GUARDRAIL_MIN_ENTAILMENT`.** 0.30 is a reasonable starting
   point, not a measured one. Use the Grounding Check tab on 15-20 real
   draft/context pairs and tune it.
3. **Hybrid retrieval.** Implementation notes are in `project/README.md`.
   Section-number lookups are where this corpus should benefit most.
4. **`SqliteSaver` instead of `InMemorySaver`** so sessions survive a restart.
5. **CI** — a GitHub Action running `pytest` and `scripts/check_deps.py` would
   have caught most of the blocking bugs above.

---

# Update: provider migration (Gemini → Mistral, plus a provider abstraction)

## Why

Gemini's free tier is capped on **requests per day**, and this agent is
request-hungry by design. One user question becomes several sub-questions, each
running an orchestrator loop with tool calls, a possible compression pass and a
possible guardrail retry — roughly 5-15 LLM calls per question. A daily request
budget is the wrong shape for that; a monthly token budget absorbs it.

Mistral's free "Experiment" tier allows roughly **1B tokens per month per
model** (phone verification, no credit card) and supports the two things this
agent cannot run without: tool calling and structured output.

## What changed

**Providers are now data, not hardcoded.** `core/llm_factory.py` is the only
module that instantiates a model. `LLM_PROVIDER` accepts `mistral` (default),
`google`, `groq`, or `openai_compatible` — the last covering OpenRouter,
Together, Cerebras, DeepSeek, vLLM and Ollama via `OPENAI_BASE_URL`. Switching
is two lines in `.env`, no code change.

This also addresses the root cause of the README problem: the docs drifted from
the code because the provider was buried in `rag_system.py`. It now has exactly
one home.

**Embeddings moved local by default.** `all-mpnet-base-v2` on CPU via
`sentence-transformers` — already installed for the guardrail, so no new
dependency. No key, no rate limit, no quota.

This is the bigger win of the two. Ingestion embeds tens of thousands of child
chunks and was by far the heaviest quota consumer in the project; on a free tier
it can fail halfway and leave a partially indexed collection. Locally it is a
few CPU-minutes and costs nothing. `EMBEDDING_PROVIDER=mistral|google` remains
available if you would rather trade quota for speed.

**Client-side rate limiting.** The agent fans out one subgraph per sub-question
via `Send`, so bursts are concurrent — the exact pattern that trips a ~1 RPS
free tier. `build_chat_model()` attaches a shared `InMemoryRateLimiter` at
`LLM_REQUESTS_PER_SECOND` (default 0.9), plus `max_retries=4`.

**`scripts/check_provider.py`.** Exercises streaming, tool calling, a tool
round-trip, structured output, embeddings, and dimension compatibility with any
existing collection. Run it after changing provider.

The tool round-trip check is the one that earns its keep: many cheap models emit
a first tool call correctly and then return empty when handed the `ToolMessage`
back. That failure is invisible until it surfaces as a confusing graph error
mid-conversation.

**Validation before import.** Provider specs declare their required environment
variables, so a missing key is reported as a missing key. Previously the import
came first, so an uninstalled package masked an unset variable and the user saw
`ModuleNotFoundError` for the wrong reason. Missing packages now report
`pip install langchain-mistralai` rather than a raw traceback.

**Eval judge is provider-agnostic**, and warns when the judge and the system
under test are the same model, since self-grading inflates accuracy. The results
summary records `provider`, `model`, `judge_model` and `self_graded`.

**13 new tests** (56 total): provider registry completeness, error-message
quality, rate-limiter wiring, embedding model/dimension pairing.

## Migration

```bash
pip install -r requirements.txt
```

In `.env`:

```bash
LLM_PROVIDER=mistral
MISTRAL_API_KEY=...        # console.mistral.ai
EMBEDDING_PROVIDER=local
```

Then:

```bash
python scripts/check_provider.py
python scripts/ingest.py --rebuild   # required: embeddings changed vector space
```

The `--rebuild` is not optional. Google `embedding-001` and `all-mpnet-base-v2`
are both 768-dimensional, so Qdrant will **accept** the old collection without
complaint — but the vectors live in different spaces, and retrieval quality
would silently collapse. `check_provider.py` cannot detect this case, because
the dimensions match; it is only detectable by knowing you changed providers.

## Caveats worth knowing

- **The Mistral free tier requires opting into data training.** Fine for public
  statute text. Think carefully before pointing this at anything confidential;
  paid tiers offer zero-retention.
- **Free-tier limits move constantly.** The figures in the README were accurate
  in August 2026 and carry a "verify before relying on this" note. Do not treat
  them as stable.
- **Model quality will differ.** `mistral-large-latest` is strong, but you
  changed models — re-run `evals/run_eval.py answer` before assuming output
  quality held. That is exactly what the harness is for.
- **Version pins are unverified together.** `langchain-mistralai==0.2.10`,
  `langchain-huggingface==0.1.2` and `langchain-groq==0.2.4` were chosen to match
  the existing `langchain-core` pin but were not installed in one environment
  here. Run a clean install once and adjust if pip objects.

---

# Update: parent-retrieval gate

## Why

A live trace showed the agent making three `search_child_chunks` calls and
**zero** `retrieve_parent_chunks` calls, then answering from ~500-character
child fragments. On an Indian Divorce Act question it produced a confident,
well-cited, wrong answer: it concluded a High Court dissolution decree is
immediately absolute, reasoning from the omission of section 20, while section
16 ("Decrees for dissolution to be nisi") survived the 2001 amendment and
governs the question. Section 16 was never retrieved.

The parent-child architecture exists precisely to prevent this. It was being
skipped, and nothing in the system noticed.

The grounding guardrail passed the answer, correctly by its own logic: every
individual sentence *was* entailed by retrieved text. What was wrong was the
inference drawn across fragments, plus a provision that was never fetched. NLI
cannot detect either.

## What was added

**`_parent_retrieval_gate` in `nodes.py`**, running inside `integrity_check`
*before* the NLI pass. If search results offered parent IDs and the agent
retrieved none, the draft is rejected and routed back with the specific IDs it
must fetch.

It runs first because it is cheaper and it is a precondition — there is no
value in scoring the groundedness of an answer already known to be
under-sourced. A test asserts the cross-encoder is never loaded when this gate
fails.

**The abstention edge case is the one that mattered.** The gate fires only when
parent IDs were actually offered. If every search returned nothing, there is
nothing to retrieve, and a legitimate "I cannot answer this based on the
provided documents" must pass through. Gating that case would loop to the retry
cap and then emit a worse answer than the abstention it suppressed.

**`offered_parent_ids`** — a new `set_union` state field populated in
`should_compress_context` by parsing `Parent ID:` out of tool output. Collected
there because `compress_context` deletes the raw `ToolMessage` objects
afterwards. Tracked separately from `retrieval_keys` so the gate can tell "none
retrieved because none were found" from "none retrieved because the step was
skipped".

**`parent_gate_retries`** — capped at `MAX_PARENT_GATE_RETRIES` (default 2),
counted separately from both `MAX_ITERATIONS` and `guardrail_retries` so no
loop can starve the others. On exhaustion the answer is released with
`guardrail_report.passed = null` and the offered-but-unretrieved IDs recorded,
rather than looping. Verified terminating by simulation.

**Router handles both markers.** `route_after_integrity_check` now checks
`RETRY_MARKERS` (`PARENT_GATE_MARKER`, `GUARDRAIL_MARKER`). A test asserts an
ordinary user message is never mistaken for gate feedback.

**Orchestrator prompt strengthened** — parent retrieval is now a required
workflow step, with an explicit warning that a note about one section being
omitted says nothing about whether a neighbouring section survived. That was
the exact trap in the failing trace. The prompt is the primary mechanism; the
gate is the backstop for when the model ignores it.

**`collect_answer` now reports `parents_retrieved`**, so the API response and
eval rows show whether full sections were actually read.

**14 new tests** (70 total), covering the rejection path, the abstention
exemption, retry exhaustion, ID extraction from tool output, routing for both
markers, and gate-before-guardrail ordering.

## Config

```bash
REQUIRE_PARENT_RETRIEVAL=true   # set false to disable the gate
MAX_PARENT_GATE_RETRIES=2
```

## What this does not fix

The underlying retrieval problem. Dense search returned omission notices rather
than section 16, because "decree absolute", "confirmation" and "omitted" are
semantically adjacent. The gate forces the agent to read whichever parents it
*did* find — it cannot conjure a section that never surfaced.

Lexical matching on "section 16" would have found it immediately. This is the
concrete case for the hybrid dense+BM25 work in the roadmap.

Worth adding this question to `evals/` as a regression case: the answer hinges
on a surviving provision while the omission notices act as semantic decoys.

---

# Update: adopt owner-verified pins, and make the UI version-agnostic

## The pins

`requirements.txt` now uses the set the project owner verified installs cleanly.
The previous set (resolved from an unpinned install in a different environment)
did not reproduce for them. Their file is the ground truth and replaces it.

Notable differences from what was previously shipped: `gradio==5.49.1` (not 6.x),
`sentence-transformers==5.2.0` (not 6.x), `qdrant-client==1.16.2`,
`pymupdf4llm==0.0.17`, `langfuse==4.0.0`, and range specifiers rather than exact
pins for `tiktoken`, `pydantic`, `torch` and `numpy`.

## The bug this exposed

The previous patch had adapted the UI for **Gradio 6**, which reverses two APIs
relative to Gradio 5 — in opposite directions:

| | Gradio 5.49.1 | Gradio 6.26.0 |
|---|---|---|
| `css` | `Blocks(css=...)`; `launch(css=...)` raises `TypeError` | `launch(css=...)`; on `Blocks` it warns and is dropped |
| `Chatbot(type=)` | required (`"tuples"` default is deprecated) | removed; passing it raises `TypeError` |

So that code would have crashed on startup under 5.49.1 — reintroducing exactly
the `launch(css=...)` `TypeError` this project shipped originally, just from the
opposite direction.

This is worth noting as a process point: `pip install` succeeding says nothing
about whether the app starts. Both of these are install-clean, startup-fatal.

## The fix

**`project/ui/compat.py`** resolves the differences by signature introspection,
so one codebase runs on both majors:

```python
BLOCKS_ACCEPTS_CSS = "css" in inspect.signature(gr.Blocks.__init__).parameters
```

Introspection rather than a version-string parse, because Gradio 6's
`Blocks.__init__` accepts `**kwargs` — passing `css` there does not raise, it
warns and silently drops the styling. The signature is what actually determines
behaviour.

`blocks_kwargs()` and `launch_kwargs()` are complementary: exactly one returns
the CSS, so styling is applied once and never twice.

**7 new tests** (77 total), including an invariant that the CSS goes to exactly
one of the two places — never both, never neither — and round-trip tests that
pass the shim's output into the real `gr.Blocks`, `gr.Chatbot` and
`gr.ChatInterface` constructors.

Verified by running the suite against `gradio==5.49.1` and `gradio==6.26.0` in
turn: identical code, all 7 passing under each.

## Verified / not verified

- **Verified here:** the UI builds and the compat tests pass under gradio 5.49.1
  and 6.26.0; `scripts/check_deps.py` passes; the full suite passes; the graph
  compiles.
- **Not verified here:** `sentence-transformers==5.2.0` could not be installed
  (disk limits in the verification environment). `CrossEncoder.predict` — the
  only API `rag_agent/guardrail.py` uses — has been stable since 2.x and 5.2.0
  requires `transformers<6`, so this is expected to be fine, but the first run
  of the guardrail is the real confirmation.

## Process note added to requirements.txt

A clean `pip install` is necessary but not sufficient. Anything that changes a
major version of gradio, sentence-transformers or langgraph needs
`scripts/check_deps.py` **and** `pytest` before it is trusted.

---

# Update: OpenRouter becomes the default provider (Dec 2026)

## Why

Mistral's free plan no longer includes API access: every chat request from a
free account fails with HTTP 402, code 2314 (`billing_no_api_budget_configured`),
on every model. The "Experiment tier, ~1B tokens/month" reasoning above no
longer holds, so a fresh clone defaulted to a provider it could not use.

## What changed

- New `openrouter` provider in `core/llm_factory.py`: `LLM_PROVIDER=openrouter`
  with `OPENROUTER_API_KEY`; the base URL is built in, so an OpenRouter key no
  longer has to go into `OPENAI_API_KEY` via `openai_compatible`.
- It is the default, with `z-ai/glm-5.3:free`, which supports tool calling and
  structured output.
- `LLM_REQUESTS_PER_SECOND` now defaults to 0.3 for `:free` models (OpenRouter
  allows 20 requests/minute on them) and 0.9 otherwise.
- README, `.env.example` and troubleshooting updated; Mistral is documented as
  paid-only for API use.

## Caveats

Free models allow ~50 requests/day without credit (a handful of questions at
10-20 calls each), are sometimes rate-limited upstream (429), and are withdrawn
without notice. Existing `openai_compatible` setups pointing at OpenRouter keep
working unchanged.

## Model fallbacks

Each free OpenRouter model is served by a single upstream host, and at peak
times that host returns 429 ("temporarily rate-limited upstream ... overloaded")
for every free user at once, failing the question at its first LLM call.
`LLM_FALLBACK_MODELS` (OpenRouter only) sends OpenRouter's `models` list, so a
busy model falls through to the next. Duplicates are dropped, other providers
never receive the field, and a paid fallback behind a free model is warned
about because it would be billed.
