"""Gradio 5/6 compatibility shim.

Gradio 6 reversed two APIs in opposite directions: `css` moved from `Blocks` to
`launch()`, and `Chatbot(type=)` was removed. Getting either wrong is a startup
TypeError, which this project has already shipped once. These tests assert the
shim resolves to exactly one valid answer whichever version is installed.
"""

import pytest

gr = pytest.importorskip("gradio")
from ui import compat  # noqa: E402


def test_css_goes_to_exactly_one_place():
    """Never both (double-applied) and never neither (silently unstyled)."""
    in_blocks = "css" in compat.blocks_kwargs("BODY{}")
    in_launch = "css" in compat.launch_kwargs("BODY{}")
    assert in_blocks != in_launch, f"blocks={in_blocks} launch={in_launch}"


def test_css_value_is_passed_through_intact():
    kwargs = {**compat.blocks_kwargs("BODY{}"), **compat.launch_kwargs("BODY{}")}
    assert kwargs["css"] == "BODY{}"


def test_blocks_accepts_what_the_shim_offers():
    gr.Blocks(title="t", **compat.blocks_kwargs("BODY{}")).__enter__().__exit__(None, None, None)


def test_chatbot_accepts_what_the_shim_offers():
    with gr.Blocks():
        gr.Chatbot(height=100, **compat.chatbot_kwargs())


def test_chat_interface_accepts_what_the_shim_offers():
    with gr.Blocks():
        bot = gr.Chatbot(**compat.chatbot_kwargs())
        gr.ChatInterface(fn=lambda m, h: "x", chatbot=bot, **compat.chat_interface_kwargs())


def test_messages_format_requested_only_when_supported():
    """On Gradio 5 the tuples default is deprecated so type must be set; on 6
    the argument no longer exists and passing it raises."""
    if compat.CHATBOT_ACCEPTS_TYPE:
        assert compat.chatbot_kwargs() == {"type": "messages"}
    else:
        assert compat.chatbot_kwargs() == {}


def test_describe_names_the_installed_version():
    assert gr.__version__ in compat.describe()
