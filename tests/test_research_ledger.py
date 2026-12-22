"""The research ledger: what one research agent has searched, been offered and
actually retrieved.

It is fed by the tools' structured results (artifacts), not by parsing their
printed text, and it counts a parent as retrieved only when the fetch
succeeded. It must reach the model on EVERY turn: it was once appended only to
the compressed summary, and a live trace showed ~30% of the tool budget spent
re-running identical searches and fetches.
"""

import tempfile

import pytest
from db.parent_store_manager import ParentStoreManager
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from rag_agent.ledger import ResearchLedger
from rag_agent.nodes import orchestrator, should_compress_context


def search_result(query, parent_ids, call_id="s1"):
    return ToolMessage(
        content="(formatted hits)",
        tool_call_id=call_id,
        name="search_child_chunks",
        artifact={"query": query, "parent_ids": list(parent_ids)},
    )


def fetch_result(parent_id, ok=True, call_id="r1"):
    return ToolMessage(
        content="(section text)" if ok else "UNVERIFIED_PARENT_ID: ...",
        tool_call_id=call_id,
        name="retrieve_parent_chunks",
        artifact={"parent_id": parent_id} if ok else {},
    )


def ledger_after(*messages, **state):
    update = ResearchLedger.record(list(messages))
    merged = dict(state)
    for key, values in update.items():
        merged[key] = set(state.get(key, set())) | values
    return ResearchLedger.from_state(merged)


# --- Recording ---------------------------------------------------------------
def test_search_results_record_the_query_and_offered_parents():
    ledger = ledger_after(search_result("theft", ["ipc_parent_1", "ipc_parent_2"]))
    assert ledger.searches == {"theft"}
    assert ledger.offered == {"ipc_parent_1", "ipc_parent_2"}
    assert ledger.retrieved == set()


def test_only_successful_fetches_count_as_retrieved():
    ledger = ledger_after(
        search_result("theft", ["ipc_parent_1", "ipc_parent_2"]),
        fetch_result("ipc_parent_1", ok=True, call_id="r1"),
        fetch_result("ipc_parent_9", ok=False, call_id="r2"),
    )
    assert ledger.retrieved == {"ipc_parent_1"}


def test_failed_searches_offer_nothing():
    ledger = ledger_after(search_result("obscure", []))
    assert ledger.searches == {"obscure"}
    assert ledger.offered == set()


def test_recording_survives_compression():
    """Recorded before compress_context deletes the ToolMessages."""
    first = ledger_after(search_result("theft", ["ipc_parent_1"]))
    state = {
        "searches_run": set(first.searches),
        "offered_parent_ids": set(first.offered),
        "parents_retrieved": set(first.retrieved),
    }
    later = ledger_after(fetch_result("ipc_parent_1"), **state)
    assert later.searches == {"theft"} and later.retrieved == {"ipc_parent_1"}


def test_should_compress_context_records_into_state():
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[{"name": "search_child_chunks", "args": {"query": "theft"}, "id": "s1"}]),
        search_result("theft", ["ida_parent_15", "ida_parent_16"]),
    ]
    cmd = should_compress_context({"messages": messages})
    assert cmd.update["offered_parent_ids"] == {"ida_parent_15", "ida_parent_16"}
    assert cmd.update["searches_run"] == {"theft"}


# --- Pending and fetch permission --------------------------------------------
def test_pending_is_offered_minus_retrieved():
    ledger = ledger_after(
        search_result("theft", ["ipc_parent_1", "ipc_parent_2"]), fetch_result("ipc_parent_1")
    )
    assert ledger.pending == ["ipc_parent_2"]


def test_fetch_before_any_search_is_refused():
    assert ResearchLedger.from_state({}).check_fetch("ipc_parent_1").startswith("SEARCH_REQUIRED")


def test_guessed_id_is_refused_with_the_valid_ones_listed():
    ledger = ledger_after(search_result("theft", ["ipc_parent_23"]))
    refusal = ledger.check_fetch("ipc_parent_999")
    assert refusal.startswith("UNVERIFIED_PARENT_ID") and "ipc_parent_23" in refusal


def test_offered_id_may_be_fetched():
    assert ledger_after(search_result("theft", ["ipc_parent_23"])).check_fetch("ipc_parent_23") is None


# --- Rendering ---------------------------------------------------------------
def test_nothing_to_render_on_the_first_turn():
    assert ResearchLedger.from_state({}).render() == ""


def test_render_lists_searches_retrieved_and_pending():
    text = ledger_after(
        search_result("wrongful gain", ["ipc_parent_933", "ipc_parent_955"]),
        fetch_result("ipc_parent_933"),
    ).render()
    assert "DO NOT REPEAT" in text
    assert "- wrongful gain" in text
    assert "- ipc_parent_933" in text.split("NOT yet retrieved")[0]
    pending = text.split("NOT yet retrieved", 1)[1]
    assert "- ipc_parent_955" in pending and "ipc_parent_933" not in pending


def test_pending_list_is_capped():
    text = ledger_after(search_result("x", [f"ipc_parent_{i}" for i in range(50)])).render()
    assert text.count("- ipc_parent_") <= 12


# --- It must reach the model -------------------------------------------------
class _Spy:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content="drafted", tool_calls=[])


def _prompt_text(spy):
    return "\n".join(m.content for m in spy.messages if isinstance(m, (HumanMessage, SystemMessage)))


def test_ledger_is_injected_without_any_compression():
    spy = _Spy()
    orchestrator(
        {
            "question": "what concepts apply",
            "messages": [HumanMessage(content="q"), AIMessage(content="a")],
            "searches_run": {"unlawful possession"},
            "offered_parent_ids": {"ipc_parent_933", "ipc_parent_955"},
            "parents_retrieved": {"ipc_parent_933"},
            "context_summary": "",
        },
        llm_with_tools=spy,
    )
    text = _prompt_text(spy)
    assert "DO NOT REPEAT" in text and "unlawful possession" in text and "ipc_parent_955" in text


def test_first_turn_prompt_has_no_ledger():
    spy = _Spy()
    orchestrator({"question": "q", "messages": []}, llm_with_tools=spy)
    assert "DO NOT REPEAT" not in _prompt_text(spy)


def test_ledger_and_summary_coexist():
    spy = _Spy()
    orchestrator(
        {
            "question": "q",
            "messages": [HumanMessage(content="q")],
            "context_summary": "Prior findings about section 410.",
            "searches_run": {"stolen property"},
        },
        llm_with_tools=spy,
    )
    text = _prompt_text(spy)
    assert "COMPRESSED CONTEXT" in text and "DO NOT REPEAT" in text


# --- The real tools feed it --------------------------------------------------
pytest.importorskip("qdrant_client")


def test_real_tools_produce_the_artifacts_the_ledger_reads():
    from langchain_core.documents import Document
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_qdrant import QdrantVectorStore, RetrievalMode
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm
    from rag_agent.tools import ToolFactory

    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=qm.VectorParams(size=16, distance=qm.Distance.COSINE))
    store = QdrantVectorStore(client=client, collection_name="t", embedding=DeterministicFakeEmbedding(size=16),
                              retrieval_mode=RetrievalMode.DENSE)
    store.add_documents([Document(page_content="theft is defined here",
                                  metadata={"source": "ipc.pdf", "parent_id": "ipc_parent_1"})])
    parents = ParentStoreManager(store_path=tempfile.mkdtemp())
    parents.save("ipc_parent_1", "Section 378: Theft ...", {"source": "ipc.pdf"})
    tools = {t.name: t for t in ToolFactory(store, parent_store=parents, statutes=["ipc"]).create_tools()}
    search, retrieve = tools["search_child_chunks"], tools["retrieve_parent_chunks"]

    # Invoked with a tool call, exactly as ToolNode does inside the graph.
    searched = search.invoke({"type": "tool_call", "id": "s1", "name": search.name,
                              "args": {"query": "theft is defined here"}})
    state = {key: set(v) for key, v in ResearchLedger.record([searched]).items()}
    assert state["offered_parent_ids"] == {"ipc_parent_1"}

    fetched = retrieve.invoke({"type": "tool_call", "id": "r1", "name": retrieve.name,
                               "args": {"parent_id": "ipc_parent_1", "state": state}})
    assert "Section 378" in fetched.content
    assert ResearchLedger.record([fetched])["parents_retrieved"] == {"ipc_parent_1"}

    refused = retrieve.invoke({"type": "tool_call", "id": "r2", "name": retrieve.name,
                               "args": {"parent_id": "ipc_parent_7", "state": state}})
    assert refused.content.startswith("UNVERIFIED_PARENT_ID")
    assert ResearchLedger.record([refused])["parents_retrieved"] == set()
