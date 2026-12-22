"""Exact section lookup: a question that names a section goes straight to it.

The golden set resolves against the REAL corpus in markdown_docs/, chunked
into a temporary parent store, with no embeddings or LLM, so it runs in CI on
every push.
"""

import pytest
from db.parent_store_manager import ParentStoreManager
from document_chunker import DocumentChunker
from rag_agent.ledger import ResearchLedger
from rag_agent.sections import SectionIndex, normalise_section

import config

GOLDEN = [
    ("ipc", "378", "Theft"),
    ("ipc", "379", "Punishment for theft"),
    ("ipc", "420", "Cheating and dishonestly inducing delivery of property"),
    ("ipc", "302", "Punishment for murder"),
    ("ipc", "498A", "Husband or relative of husband of a woman subjecting her to cruelty"),
    ("crpc", "41", "When police may arrest without warrant"),
    ("crpc", "154", "Information in cognizable cases"),
    ("crpc", "438", "Direction for grant of bail to person apprehending arrest"),
    ("cpc", "9", "Courts to try all civil suits unless barred"),
    ("cpc", "11", "Res judicata"),
    ("MVA", "185", "Driving by a drunken person or by a person under the influence of drugs"),
    ("MVA", "2A", "e-cart and e-rickshaw"),
    ("ida", "10", "Grounds for dissolution of marriage"),
    ("ida", "3", "Interpretation-clause"),
]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """The real markdown corpus, chunked into a throwaway parent store."""
    store = ParentStoreManager(store_path=tmp_path_factory.mktemp("parents"))
    parents, _ = DocumentChunker().create_chunks(config.MARKDOWN_DIR)
    store.save_many(parents)
    return store


def _first_section_heading(text):
    """A chapter's first section also carries the '# Chapter: n' line above it."""
    return next((ln.strip() for ln in (text or "").splitlines() if ln.startswith("## Section")), None)


def test_golden_sections_resolve_to_the_right_text(corpus):
    index = SectionIndex(corpus)
    misses = []
    for statute, section, title in GOLDEN:
        heading = _first_section_heading(index.text(statute, section))
        if heading != f"## Section {section}: {title}":
            misses.append((statute, section, heading))
    assert not misses, f"{len(misses)}/{len(GOLDEN)} golden sections wrong: {misses}"


def test_a_section_split_into_parts_comes_back_whole(corpus):
    index = SectionIndex(corpus)
    parts = index.find("MVA", "2")
    assert len(parts) > 1
    text = index.text("MVA", "2")
    assert _first_section_heading(text) == "## Section 2: Definitions"
    # Later parts are continuation text without the heading; all must be there, in order.
    positions = [text.index(corpus.load_content(pid)["content"].strip()[:80]) for pid in parts]
    assert positions == sorted(positions)


def test_chapter_headings_are_not_sections(corpus):
    assert SectionIndex(corpus).find("ipc", "Chatper") == []


@pytest.mark.parametrize("raw", ["378", "s. 378", "S.378", "Section 378", "sec 378", " 378 ", "378."])
def test_section_numbers_are_normalised(raw):
    assert normalise_section(raw) == "378"


def test_lettered_sections_match_case_insensitively(corpus):
    assert SectionIndex(corpus).find("ipc", "498a") == SectionIndex(corpus).find("IPC", "498A")


# --- The tool, the ledger and the gate ----------------------------------------
def _lookup_tool(corpus):
    from rag_agent.tools import ToolFactory

    tools = ToolFactory(collection=None, parent_store=corpus, statutes=["MVA", "cpc", "crpc", "ida", "ipc"]).create_tools()
    return next(t for t in tools if t.name == "lookup_section")


def _call(tool, **args):
    return tool.invoke({"type": "tool_call", "id": "l1", "name": tool.name, "args": args})


def test_lookup_tool_returns_the_section_and_feeds_the_ledger(corpus):
    msg = _call(_lookup_tool(corpus), statute="IPC.pdf", section="s. 379")
    assert "## Section 379: Punishment for theft" in msg.content
    ledger = ResearchLedger.from_state(ResearchLedger.record([msg]))
    assert ledger.retrieved and ledger.retrieved <= ledger.offered


def test_lookup_satisfies_the_parent_retrieval_gate(corpus, monkeypatch):
    from langchain_core.messages import AIMessage
    from rag_agent import guardrail
    from rag_agent.guardrail import GuardrailVerdict
    from rag_agent.review import review

    monkeypatch.setattr(guardrail, "evaluate", lambda premises, draft: GuardrailVerdict(True, "ok"))
    msg = _call(_lookup_tool(corpus), statute="ipc", section="379")
    state = {**ResearchLedger.record([msg]), "messages": [msg, AIMessage(content="Up to three years.")]}
    assert not review(state).retry


def test_unknown_section_and_statute_say_what_to_do(corpus):
    tool = _lookup_tool(corpus)
    missing = _call(tool, statute="ipc", section="9999")
    assert missing.content.startswith("SECTION_NOT_FOUND") and "search_child_chunks" in missing.content
    assert ResearchLedger.record([missing])["parents_retrieved"] == set()
    unknown = _call(tool, statute="bns", section="303")
    assert unknown.content.startswith("UNKNOWN_STATUTE") and "ipc" in unknown.content


def test_the_model_is_told_to_use_it():
    from rag_agent.prompts import get_orchestrator_prompt

    assert "lookup_section" in get_orchestrator_prompt()
