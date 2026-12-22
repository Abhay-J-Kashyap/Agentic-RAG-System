"""Gradio entry point.

    python project/app.py

Requires the API key for your configured LLM_PROVIDER (see .env.example).
Run `python scripts/ingest.py` first if the vector store is empty.
"""

import logging
import os
import sys
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_DIR.parent / ".env")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

from core.rag_system import RAGSystem  # noqa: E402
from ui import compat  # noqa: E402
from ui.css import custom_css  # noqa: E402
from ui.gradio_app import create_gradio_ui  # noqa: E402
from utils import configure_logging  # noqa: E402


def main():
    configure_logging(os.environ.get("LOG_LEVEL", "INFO"))

    rag_instance = RAGSystem()
    rag_instance.initialize()

    logging.getLogger(__name__).info("UI: %s", compat.describe())

    demo = create_gradio_ui(rag_instance)
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        **compat.launch_kwargs(custom_css),
    )


if __name__ == "__main__":
    main()
