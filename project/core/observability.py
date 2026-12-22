import logging
import os

import config

logger = logging.getLogger(__name__)


class Observability:
    """Optional Langfuse tracing. Degrades silently to a no-op."""

    def __init__(self):
        self._handler = None
        self._enabled = config.LANGFUSE_ENABLED

        if not self._enabled:
            return

        if not config.LANGFUSE_PUBLIC_KEY or not config.LANGFUSE_SECRET_KEY:
            logger.warning("Langfuse enabled but API keys are missing — skipping")
            self._enabled = False
            return

        try:
            from langfuse.langchain import CallbackHandler

            os.environ.setdefault("LANGFUSE_PUBLIC_KEY", config.LANGFUSE_PUBLIC_KEY)
            os.environ.setdefault("LANGFUSE_SECRET_KEY", config.LANGFUSE_SECRET_KEY)
            os.environ.setdefault("LANGFUSE_HOST", config.LANGFUSE_BASE_URL)

            self._handler = CallbackHandler()
            logger.info("Langfuse tracing active — sending to %s", config.LANGFUSE_BASE_URL)
        except ImportError:
            logger.warning("langfuse not installed — tracing disabled")
            self._enabled = False
        except Exception as exc:
            logger.warning("Could not initialize Langfuse: %s", exc)
            self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def get_handler(self):
        return self._handler

    def flush(self) -> None:
        if self._handler is None:
            return
        try:
            self._handler.flush()
        except Exception as exc:
            logger.debug("Langfuse flush failed: %s", exc)
