"""Gradio 5 / 6 compatibility.

Gradio 6 reversed two APIs this app depends on, in opposite directions:

| | Gradio 5 | Gradio 6 |
|---|---|---|
| `css` | `Blocks(css=...)` — `launch(css=...)` raises | `launch(css=...)` — on `Blocks` it warns and is ignored |
| `Chatbot(type=...)` | required (`"tuples"` default is deprecated) | removed; passing it raises `TypeError` |

Pinning one version would work, but the app then breaks silently for anyone on
the other — and the `css` case in particular fails as a `TypeError` at startup,
which is exactly the bug this project already shipped once.

Detection is by signature introspection rather than a version-string parse.
Gradio 6's `Blocks.__init__` accepts `**kwargs`, so passing `css` there does not
raise — it warns and drops it. A version check would be equally correct today
but goes stale; the signature is the thing that actually determines behaviour.
"""

import inspect

import gradio as gr


def _accepts(func, name: str) -> bool:
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic wrappers
        return False
    return name in params


# Gradio 5 declares `css` on Blocks; Gradio 6 declares it on launch().
BLOCKS_ACCEPTS_CSS = _accepts(gr.Blocks.__init__, "css")
LAUNCH_ACCEPTS_CSS = _accepts(gr.Blocks.launch, "css")

# Gradio 6 dropped `type`: the messages format is the only one left.
CHATBOT_ACCEPTS_TYPE = _accepts(gr.Chatbot.__init__, "type")
CHAT_INTERFACE_ACCEPTS_TYPE = _accepts(gr.ChatInterface.__init__, "type")


def blocks_kwargs(css: str) -> dict:
    """Extra kwargs for `gr.Blocks(...)`."""
    return {"css": css} if BLOCKS_ACCEPTS_CSS else {}


def launch_kwargs(css: str) -> dict:
    """Extra kwargs for `demo.launch(...)`.

    Only one of `blocks_kwargs` / `launch_kwargs` returns the CSS, so styling is
    applied exactly once regardless of version.
    """
    if LAUNCH_ACCEPTS_CSS and not BLOCKS_ACCEPTS_CSS:
        return {"css": css}
    return {}


def chatbot_kwargs() -> dict:
    """On Gradio 5 the messages format must be requested explicitly; on 6 it is
    the only option and the argument no longer exists."""
    return {"type": "messages"} if CHATBOT_ACCEPTS_TYPE else {}


def chat_interface_kwargs() -> dict:
    return {"type": "messages"} if CHAT_INTERFACE_ACCEPTS_TYPE else {}


def describe() -> str:
    return (
        f"gradio {gr.__version__} "
        f"(css->{'Blocks' if BLOCKS_ACCEPTS_CSS else 'launch'}, "
        f"chatbot type arg: {'yes' if CHATBOT_ACCEPTS_TYPE else 'no'})"
    )
