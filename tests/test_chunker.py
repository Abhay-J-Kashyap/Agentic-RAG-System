import config
from document_chunker import DocumentChunker


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_parent_ids_and_metadata(tmp_path):
    md = _write(
        tmp_path,
        "ipc.md",
        "# Chapter I\n\n## Section 378\n\nWhoever intends to take...\n\n## Section 379\n\nPunishment...\n",
    )
    parents, children = DocumentChunker().create_chunks_single(md)

    assert [pid for pid, _ in parents] == [f"ipc_parent_{i}" for i in range(len(parents))]
    assert all(doc.metadata["source"] == "ipc.pdf" for _, doc in parents)
    assert children, "child chunks should be produced"
    assert all(c.metadata["parent_id"].startswith("ipc_parent_") for c in children)


def test_oversized_section_is_split(tmp_path):
    body = "clause text. " * (config.MAX_PARENT_SIZE // 5)
    md = _write(tmp_path, "cpc.md", f"# Chapter\n\n## Long Section\n\n{body}\n")
    parents, _ = DocumentChunker().create_chunks_single(md)
    assert len(parents) > 1
    assert all(len(doc.page_content) <= config.MAX_PARENT_SIZE + 50 for _, doc in parents)


def test_headers_come_from_config():
    assert DocumentChunker().headers_to_split_on == config.HEADERS_TO_SPLIT_ON


def test_directory_scan_is_deterministic(tmp_path):
    _write(tmp_path, "b.md", "# B\n\ntext b\n")
    _write(tmp_path, "a.md", "# A\n\ntext a\n")
    parents, _ = DocumentChunker().create_chunks(str(tmp_path))
    stems = [pid.rsplit("_parent_", 1)[0] for pid, _ in parents]
    assert stems == sorted(stems)
