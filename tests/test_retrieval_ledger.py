"""The do-not-repeat ledger must reach the model on EVERY turn.

It was previously appended only to the compressed summary, so it surfaced only
once the token budget was exceeded. Short conversations never compress, and a
live trace showed the agent re-running an identical search and re-fetching an
identical parent — ~30% of the tool budget spent on exact duplicates.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from rag_agent.nodes import format_retrieval_ledger, orchestrator


def test_empty_on_first_turn():
    """Nothing done yet: no block, no wasted tokens."""
    assert format_retrieval_ledger({}) == ""
    assert format_retrieval_ledger({"retrieval_keys": set(), "offered_parent_ids": set()}) == ""


def test_lists_searches_already_run():
    out = format_retrieval_ledger({"retrieval_keys": {"search::wrongful gain"}})
    assert "DO NOT REPEAT" in out
    assert "- wrongful gain" in out


def test_lists_parents_already_retrieved():
    out = format_retrieval_ledger({"retrieval_keys": {"parent::ipc_parent_933"}})
    assert "already retrieved" in out
    assert "- ipc_parent_933" in out


def test_offered_but_unfetched_parents_are_surfaced():
    """Doubles as a nudge toward the step the agent most often skips, with IDs
    guaranteed to pass the retrieve_parent_chunks gate."""
    out = format_retrieval_ledger(
        {
            "retrieval_keys": {"parent::ipc_parent_933"},
            "offered_parent_ids": {"ipc_parent_933", "ipc_parent_955"},
        }
    )
    assert "NOT yet retrieved" in out
    assert "- ipc_parent_955" in out
    # Already fetched, so it must not appear in the pending list.
    pending = out.split("NOT yet retrieved", 1)[1]
    assert "ipc_parent_933" not in pending


def test_pending_list_is_capped():
    out = format_retrieval_ledger(
        {"offered_parent_ids": {f"ipc_parent_{i}" for i in range(50)}}
    )
    assert out.count("- ipc_parent_") <= 12


def test_prefixes_are_stripped():
    out = format_retrieval_ledger(
        {"retrieval_keys": {"search::theft", "parent::ipc_parent_1"}}
    )
    assert "search::" not in out and "parent::" not in out


# --- it must actually reach the model ---------------------------------------
class _Spy:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content="drafted", tool_calls=[])


def _prompt_text(spy):
    return "\n".join(
        m.content for m in spy.messages if isinstance(m, (HumanMessage, SystemMessage))
    )


def test_ledger_is_injected_without_any_compression():
    """The regression: no context_summary, so nothing had compressed yet."""
    spy = _Spy()
    orchestrator(
        {
            "question": "what concepts apply",
            "messages": [HumanMessage(content="q"), AIMessage(content="a")],
            "retrieval_keys": {"search::unlawful possession", "parent::ipc_parent_933"},
            "offered_parent_ids": {"ipc_parent_933", "ipc_parent_955"},
            "context_summary": "",
        },
        llm_with_tools=spy,
    )
    text = _prompt_text(spy)
    assert "DO NOT REPEAT" in text
    assert "unlawful possession" in text
    assert "ipc_parent_955" in text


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
            "retrieval_keys": {"search::stolen property"},
        },
        llm_with_tools=spy,
    )
    text = _prompt_text(spy)
    assert "COMPRESSED CONTEXT" in text
    assert "DO NOT REPEAT" in text


def test_compress_context_no_longer_duplicates_the_ledger():
    """Two copies would waste tokens and could drift apart."""
    import inspect

    from rag_agent import nodes

    src = inspect.getsource(nodes.compress_context)
    assert "Already executed" not in src