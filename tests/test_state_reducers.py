from rag_agent.graph_state import accumulate_or_reset, set_union


def test_accumulate_appends():
    assert accumulate_or_reset([{"a": 1}], [{"b": 2}]) == [{"a": 1}, {"b": 2}]


def test_accumulate_starts_from_empty():
    assert accumulate_or_reset([], [{"b": 2}]) == [{"b": 2}]


def test_reset_sentinel_clears_history():
    assert accumulate_or_reset([{"a": 1}, {"b": 2}], [{"__reset__": True}]) == []


def test_reset_sentinel_anywhere_in_batch_clears():
    assert accumulate_or_reset([{"a": 1}], [{"b": 2}, {"__reset__": True}]) == []


def test_empty_update_is_noop():
    assert accumulate_or_reset([{"a": 1}], []) == [{"a": 1}]


def test_set_union():
    assert set_union({"a"}, {"b", "a"}) == {"a", "b"}
    assert set_union(set(), set()) == set()
