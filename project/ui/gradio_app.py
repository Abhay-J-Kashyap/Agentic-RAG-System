import logging

import config
import gradio as gr
from core.chat_interface import ChatInterface
from rag_agent import guardrail
from ui import compat
from ui.css import custom_css

logger = logging.getLogger(__name__)


def create_gradio_ui(rag_system):
    knowledge_base = rag_system.knowledge_base
    chat_interface = ChatInterface(rag_system)

    def format_file_list():
        files = knowledge_base.document_names()
        if not files:
            return "📭 No documents available in the knowledge base"
        return "\n".join(files)

    def upload_handler(files, progress=gr.Progress()):
        if not files:
            return None, format_file_list()

        report = knowledge_base.add_files(
            files, progress=lambda p, desc: progress(p, desc=desc)
        )
        if report.indexed:
            rag_system.refresh_tools()  # make new statutes searchable by name
        summary = f"✅ Added: {len(report.indexed)} | Skipped: {len(report.skipped)}"
        if report.failed:
            summary += f" | ❌ Failed: {', '.join(report.failed)}"
            gr.Warning(summary)
        else:
            gr.Info(summary)
        return None, format_file_list()

    def clear_handler():
        knowledge_base.clear()
        rag_system.refresh_tools()
        gr.Info("🗑️ Removed all documents")
        return format_file_list()

    def chat_handler(msg, hist):
        yield from chat_interface.chat(msg, hist)

    def clear_chat_handler():
        chat_interface.clear_session()

    def run_grounding_check(draft, context):
        """Manually score a draft against a context snippet with the same NLI
        model and thresholds the live guardrail uses."""
        if not context.strip() or not draft.strip():
            return "❌ Provide both the retrieved context and the draft response."

        try:
            verdict = guardrail.evaluate([context], draft)
        except Exception as exc:
            logger.exception("Manual grounding check failed")
            return f"❌ Check failed: {exc}"

        status = "✅ PASS — guardrail would allow this" if verdict.passed else "❌ FAIL — guardrail would block this"
        lines = [
            f"**Verdict:** {status}",
            "",
            f"**Reason:** {verdict.reason}",
            "",
            f"**Max contradiction:** {verdict.max_contradiction:.4f} "
            f"(fail above {config.GUARDRAIL_CONTRADICTION_THRESHOLD})",
            f"**Max entailment:** {verdict.max_entailment:.4f} "
            f"(fail below {config.GUARDRAIL_MIN_ENTAILMENT})",
            f"**Premise chunks scored:** {verdict.premise_count}",
        ]
        if verdict.per_chunk:
            lines += ["", "**Per-chunk scores:**", "", "| chunk | contradiction | entailment | neutral |", "|---|---|---|---|"]
            lines += [
                f"| {c['chunk']} | {c['contradiction']:.3f} | {c['entailment']:.3f} | {c['neutral']:.3f} |"
                for c in verdict.per_chunk
            ]
        return "\n".join(lines)

    # Gradio 5 takes `css` here; Gradio 6 takes it on launch(). ui/compat.py
    # resolves which, so exactly one of the two receives it.
    with gr.Blocks(
        title="Agentic RAG — Indian Legal Statutes", **compat.blocks_kwargs(custom_css)
    ) as demo:
        gr.Markdown(
            "# ⚖️ Agentic RAG — Indian Legal Statutes\n"
            "Research assistance over IPC, CrPC, CPC, MVA and IDA. "
            "**Not legal advice.** Always verify against the official text."
        )

        with gr.Tab("Documents", elem_id="doc-management-tab"):
            gr.Markdown("## Add New Documents")
            gr.Markdown("Upload PDF or Markdown files. Duplicates are skipped automatically.")

            files_input = gr.File(
                label="Drop PDF or Markdown files here",
                file_count="multiple",
                type="filepath",
                height=200,
                show_label=False,
            )
            add_btn = gr.Button("Add Documents", variant="primary", size="md")

            gr.Markdown("## Current Documents in the Knowledge Base")
            file_list = gr.Textbox(
                value=format_file_list(),
                interactive=False,
                lines=7,
                max_lines=10,
                elem_id="file-list-box",
                show_label=False,
            )

            with gr.Row():
                refresh_btn = gr.Button("Refresh", size="md")
                clear_btn = gr.Button("Clear All", variant="stop", size="md")

            add_btn.click(
                upload_handler, [files_input], [files_input, file_list], show_progress="corner"
            )
            refresh_btn.click(format_file_list, None, file_list)
            clear_btn.click(clear_handler, None, file_list)

        with gr.Tab("Chat"):
            # Gradio 5 needs type="messages"; Gradio 6 removed the argument.
            chatbot = gr.Chatbot(
                height=600,
                placeholder="Ask about a section, offence, procedure or penalty.",
                show_label=False,
                **compat.chatbot_kwargs(),
            )
            gr.ChatInterface(
                fn=chat_handler, chatbot=chatbot, **compat.chat_interface_kwargs()
            )
            # Keep the graph checkpoint in sync when the transcript is cleared.
            chatbot.clear(clear_chat_handler, None, None)

        with gr.Tab("Grounding Check"):
            gr.Markdown(
                "## NLI grounding check\n"
                f"Scores a draft answer against a context snippet using "
                f"`{config.GUARDRAIL_MODEL}` — the same model and thresholds the live "
                "guardrail applies after every draft.\n\n"
                "A draft fails if any context chunk **contradicts** it, or if **no** "
                "chunk entails it. The second condition is what catches invented "
                "answers, which register as *neutral* rather than contradictory.\n\n"
                "*This is not RAGAS. For faithfulness/relevancy metrics over a "
                "dataset, run `python evals/run_eval.py`.*"
            )

            check_draft = gr.Textbox(label="Draft Response", lines=6)
            check_context = gr.Textbox(
                label="Retrieved Context (paste the raw source text)", lines=10
            )
            check_btn = gr.Button("Run Check", variant="primary")
            check_out = gr.Markdown(label="Result")

            check_btn.click(run_grounding_check, inputs=[check_draft, check_context], outputs=[check_out])

    return demo
