import glob
import os
from pathlib import Path
from typing import List, Tuple

import config
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


# Bump when the chunking logic changes in a way that alters chunk boundaries or
# metadata. It is part of the index manifest, so existing indexes are flagged
# as stale and ingestion asks for --rebuild instead of mixing old and new chunks.
CHUNKER_VERSION = 1


def source_name(doc_stem: str) -> str:
    """The `source` metadata value for a document, e.g. 'ipc' -> 'ipc.pdf'.

    Written into every chunk, filtered on by statute scoping and shown to users
    and in citations, so it is defined here, once. Changing it requires a full
    re-ingest (`python scripts/ingest.py --rebuild`).
    """
    return f"{doc_stem}.pdf"


class DocumentChunker:
    """Parent-child chunking for structured legal markdown.

    Parents are header-delimited sections (so a proviso is never separated from
    the clause it modifies). Children are small windows over each parent, used
    only for retrieval — the agent then pulls the whole parent back.
    """

    def __init__(self):
        self.headers_to_split_on = config.HEADERS_TO_SPLIT_ON
        self._parent_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHILD_CHUNK_SIZE,
            chunk_overlap=config.CHILD_CHUNK_OVERLAP,
        )
        self._max_parent_size = config.MAX_PARENT_SIZE

    def create_chunks(self, path_dir: str = config.MARKDOWN_DIR) -> Tuple[List, List]:
        all_parents, all_children = [], []
        for doc_path_str in sorted(glob.glob(os.path.join(path_dir, "*.md"))):
            parents, children = self.create_chunks_single(Path(doc_path_str))
            all_parents.extend(parents)
            all_children.extend(children)
        return all_parents, all_children

    def create_chunks_single(self, md_path) -> Tuple[List, List]:
        doc_path = Path(md_path)
        text = doc_path.read_text(encoding="utf-8")
        parent_chunks = self._parent_splitter.split_text(text)
        split_parents = self._split_large_parents(parent_chunks)

        all_parents, all_children = [], []
        self._create_child_chunks(all_parents, all_children, split_parents, doc_path)
        return all_parents, all_children

    def _split_large_parents(self, chunks: List) -> List:
        """A section longer than MAX_PARENT_SIZE would blow the context window,
        so oversized parents are sub-split with generous overlap."""
        split_chunks = []
        for chunk in chunks:
            if len(chunk.page_content) <= self._max_parent_size:
                split_chunks.append(chunk)
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self._max_parent_size,
                    chunk_overlap=config.CHILD_CHUNK_OVERLAP,
                )
                split_chunks.extend(splitter.split_documents([chunk]))
        return split_chunks

    def _create_child_chunks(self, all_parent_pairs, all_child_chunks, parent_chunks, doc_path):
        for i, p_chunk in enumerate(parent_chunks):
            parent_id = f"{doc_path.stem}_parent_{i}"
            p_chunk.metadata.update(
                {"source": source_name(doc_path.stem), "parent_id": parent_id}
            )
            all_parent_pairs.append((parent_id, p_chunk))
            all_child_chunks.extend(self._child_splitter.split_documents([p_chunk]))
