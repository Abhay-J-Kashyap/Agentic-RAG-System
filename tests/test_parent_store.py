import json

import pytest
from db.parent_store_manager import InvalidParentIdError, ParentStoreManager


@pytest.fixture
def store(tmp_path):
    return ParentStoreManager(store_path=tmp_path / "parent_store")


def test_roundtrip(store):
    store.save("ipc_parent_7", "Whoever commits theft...", {"source": "ipc.pdf"})
    loaded = store.load_content("ipc_parent_7")
    assert loaded["content"].startswith("Whoever commits theft")
    assert loaded["metadata"]["source"] == "ipc.pdf"
    assert loaded["parent_id"] == "ipc_parent_7"


def test_json_suffix_is_tolerated(store):
    store.save("ipc_parent_7", "x", {})
    assert store.load_content("ipc_parent_7.json")["content"] == "x"


@pytest.mark.parametrize(
    "bad_id",
    [
        "../../../etc/passwd",
        "ipc_parent_7/../../secret",
        "/etc/passwd",
        "ipc_parent_",
        "not_an_id",
        "ipc_parent_abc",
        "",
    ],
)
def test_traversal_and_malformed_ids_rejected(store, bad_id):
    """Parent IDs come from LLM tool calls, so they are untrusted input."""
    with pytest.raises(InvalidParentIdError):
        store.load(bad_id)


def test_missing_id_raises_filenotfound(store):
    with pytest.raises(FileNotFoundError):
        store.load("ipc_parent_999")


def test_sort_key_orders_numerically_not_lexically():
    ids = ["ipc_parent_10", "ipc_parent_2", "ipc_parent_1"]
    assert sorted(ids, key=ParentStoreManager._get_sort_key) == [
        "ipc_parent_1",
        "ipc_parent_2",
        "ipc_parent_10",
    ]


def test_load_many_dedupes_and_skips_bad_ids(store):
    store.save("ipc_parent_2", "second", {})
    store.save("ipc_parent_1", "first", {})
    out = store.load_content_many(
        ["ipc_parent_2", "ipc_parent_1", "ipc_parent_2", "../evil", "ipc_parent_404"]
    )
    assert [d["content"] for d in out] == ["first", "second"]


def test_clear_store(store, tmp_path):
    store.save("ipc_parent_1", "x", {})
    assert store.count() == 1
    store.clear_store()
    assert store.count() == 0
