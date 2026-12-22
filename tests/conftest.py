import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

# config.py reads env at import; supply a dummy so tests never need a real key.
os.environ.setdefault("GOOGLE_API_KEY", "test-key-not-used")
# config.py loads .env on import; tests must never see the developer's real one.
os.environ["RAG_LOAD_DOTENV"] = "0"
# Conversations stay in memory: tests must never create conversations.sqlite.
os.environ["CONVERSATIONS_DB"] = "memory"
# Never download the reranker model in tests; they pass a fake scorer.
os.environ["RERANKER_ENABLED"] = "false"
