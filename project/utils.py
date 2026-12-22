import glob
import logging
import os
from functools import lru_cache
from pathlib import Path

import config
import tiktoken

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _encoding():
    """cl100k_base is not Gemini's tokenizer, but it is a stable, offline
    proxy — we only need a consistent signal for the compression threshold,
    not an exact token count."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover - network/cache failure
        logger.warning("tiktoken unavailable; falling back to character heuristic")
        return None


def estimate_context_tokens(messages: list) -> int:
    enc = _encoding()
    total = 0
    for msg in messages:
        content = getattr(msg, "content", None)
        if not content:
            continue
        text = str(content)
        total += len(enc.encode(text)) if enc else len(text) // 4
    return total


def pdf_to_markdown(pdf_path, output_dir) -> Path:
    import pymupdf
    import pymupdf4llm

    doc = pymupdf.open(pdf_path)
    md = pymupdf4llm.to_markdown(
        doc,
        page_separators=True,
        ignore_images=True,
        write_images=False,
    )
    md_cleaned = md.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")
    output_path = (Path(output_dir) / Path(doc.name).stem).with_suffix(".md")
    output_path.write_text(md_cleaned, encoding="utf-8")
    return output_path


def pdfs_to_markdowns(path_pattern: str, overwrite: bool = False) -> list:
    output_dir = Path(config.MARKDOWN_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for pdf_path in map(Path, glob.glob(path_pattern)):
        md_path = (output_dir / pdf_path.stem).with_suffix(".md")
        if overwrite or not md_path.exists():
            written.append(pdf_to_markdown(pdf_path, output_dir))
    return written


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
