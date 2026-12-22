from core.chat_interface import (
    find_msg_idx,
    format_rewrite_content,
    make_message,
    parse_rewrite_json,
    render,
)


def test_parse_json_embedded_in_prose():
    buf = 'here you go {"is_clear": true, "questions": ["a"]} thanks'
    assert parse_rewrite_json(buf) == {"is_clear": True, "questions": ["a"]}


def test_parse_partial_json_returns_none():
    assert parse_rewrite_json('{"is_clear": tr') is None


def test_parse_no_json_returns_none():
    assert parse_rewrite_json("still thinking...") is None


def test_format_streaming_placeholder():
    assert format_rewrite_content("{partial") == "⏳ Analyzing query..."


def test_format_clear_query_lists_rewrites():
    out = format_rewrite_content('{"is_clear": true, "questions": ["q1", "q2"]}')
    assert "Query is clear" in out and "- q1" in out and "- q2" in out


def test_format_unclear_query_shows_clarification():
    out = format_rewrite_content(
        '{"is_clear": false, "clarification_needed": "Which statute do you mean?"}'
    )
    assert "unclear" in out.lower()
    assert "Which statute" in out


def test_format_ignores_literal_no_clarification():
    out = format_rewrite_content('{"is_clear": false, "clarification_needed": "no"}')
    assert "Clarification needed" not in out


def test_find_msg_idx():
    msgs = [make_message("a"), make_message("b", node="rewrite_query")]
    assert find_msg_idx(msgs, "rewrite_query") == 1
    assert find_msg_idx(msgs, "missing") is None


def test_render_titles_sections_and_leaves_plain_content():
    text = render([make_message("body", title="🛠️ tool"), make_message("answer")])
    assert "### 🛠️ tool" in text
    assert text.rstrip().endswith("answer")



# --- structured output must not render as a phantom tool ---------------------
def _render_events(*events):
    from core.chat_interface import ChatInterface

    class FakeRag:
        ready = True

        def stream(self, question, thread_id=None):
            yield from events

    last = ""
    for text in ChatInterface(FakeRag()).chat("q", []):
        last = text
    return last


def test_rewrite_analysis_fragments_build_one_panel():
    from core.turn_stream import Analysis

    text = _render_events(
        Analysis("rewrite", '{"is_clear": true, "questions": '),
        Analysis("rewrite", '["what is wrongful gain"]}'),
    )
    assert text.count("Query Analysis") == 1
    assert "what is wrongful gain" in text
    assert "QueryAnalysis" not in text


def test_unclear_query_surfaces_the_clarification():
    from core.turn_stream import Analysis

    text = _render_events(Analysis("rewrite", '{"is_clear": false, "clarification_needed": "Which statute?"}'))
    assert "Which statute" in text


def test_tool_events_render_running_then_result():
    from core.turn_stream import AnswerText, ToolFinished, ToolStarted

    text = _render_events(
        ToolStarted("c1", "search_child_chunks"),
        ToolFinished("c1", "Parent ID: ipc_parent_1"),
        AnswerText("Theft is defined in s.378."),
    )
    assert "Parent ID: ipc_parent_1" in text and "Running" not in text
    assert text.rstrip().endswith("Theft is defined in s.378.")
