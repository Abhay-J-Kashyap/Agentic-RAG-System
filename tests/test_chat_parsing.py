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
def test_structured_output_deltas_populate_the_analysis_panel():
    """Regression: with_structured_output is function calling under the hood,
    so Mistral streams QueryAnalysis as tool-call arg deltas with empty content.
    The old dispatch checked content first, so these fell through to the tool
    branch and rendered as a '🛠️ QueryAnalysis' card while the panel stayed empty.
    """
    from langchain_core.messages import AIMessageChunk

    from core.chat_interface import ChatInterface

    ci = ChatInterface.__new__(ChatInterface)
    messages, buffer = [], {}
    for fragment in ['{"is_clear": true, "questions": ', '["what is wrongful gain"]}']:
        chunk = AIMessageChunk(
            content="",
            tool_call_chunks=[
                {"name": "QueryAnalysis", "args": fragment, "id": "1", "index": 0,
                 "type": "tool_call_chunk"}
            ],
        )
        ci._handle_system_node(chunk, "rewrite_query", messages, buffer)

    idx = find_msg_idx(messages, "rewrite_query")
    assert idx is not None, "analysis panel never rendered"
    assert "what is wrongful gain" in messages[idx]["content"]
    assert "QueryAnalysis" not in str(messages), "schema name leaked to the user as a tool"


def test_content_style_structured_output_still_works():
    """Providers that stream JSON as content must keep working."""
    from langchain_core.messages import AIMessageChunk

    from core.chat_interface import ChatInterface

    ci = ChatInterface.__new__(ChatInterface)
    messages, buffer = [], {}
    ci._handle_system_node(
        AIMessageChunk(content='{"is_clear": false, "clarification_needed": "Which statute?"}'),
        "rewrite_query", messages, buffer,
    )
    assert "Which statute" in messages[find_msg_idx(messages, "rewrite_query")]["content"]


def test_empty_chunk_is_ignored():
    from langchain_core.messages import AIMessageChunk

    from core.chat_interface import ChatInterface

    ci = ChatInterface.__new__(ChatInterface)
    messages, buffer = [], {}
    ci._handle_system_node(AIMessageChunk(content=""), "rewrite_query", messages, buffer)
    assert messages == []
