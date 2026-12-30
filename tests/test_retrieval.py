import numpy as np
import pytest

from core.retrieval import retrieve


def test_direction_and_distance_have_different_nearest_neighbors():
    # A 与查询同向但很远，B 偏了一点却在附近。
    x = [[10, 0], [1, 1], [-1, 0]]
    ids = ["A", "B", "C"]
    q = [1, 0]
    cosine = retrieve(x, ids, q)
    distance = retrieve(x, ids, q, metric="euclidean")
    assert [key for key, _ in cosine] == ids
    assert [score for _, score in cosine] == pytest.approx([1, 1 / np.sqrt(2), -1])
    assert distance == [("B", 1.0), ("C", 2.0), ("A", 9.0)]


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_exclude_before_top_k_and_keep_ties_in_input_order(metric):
    x = [[1, 0], [1, 1], [1, -1]]
    ids = np.array(["self", "b", "a"])
    hits = retrieve(x, ids, x[0], metric=metric, sample_id="self", k=9)
    assert [key for key, _ in hits] == ["b", "a"]
    assert retrieve(x, ids, x[0], metric=metric, sample_id="self", k=1) == hits[:1]
    assert retrieve(x[:1], ids[:1], x[0], metric=metric, sample_id="self") == []


def test_zero_vectors_have_finite_cosine_scores():
    x = [[0, 0], [1, 0]]
    with np.errstate(divide="raise", invalid="raise"):
        assert retrieve(x, ["a", "b"], [0, 0]) == [("a", 0.0), ("b", 0.0)]
        assert retrieve(x, ["a", "b"], [1, 0]) == [("b", 1.0), ("a", 0.0)]


@pytest.mark.parametrize("invalid", [
    dict(train=[]), dict(train=[1, 2]), dict(query=[[1, 0]]), dict(query=[1]),
    dict(train=[[1, 0], [np.inf, 1]]), dict(query=[np.nan, 0]),
    dict(ids=["a"]), dict(ids=["a", "a"]), dict(ids=[" ", "b"]), dict(ids=[1, 2]),
    dict(metric="unknown"), dict(k=0), dict(k=1.5), dict(k=True),
])
def test_invalid_input(invalid):
    kwargs = dict(train=[[1, 0], [0, 1]], ids=["a", "b"], query=[1, 0])
    with pytest.raises(ValueError):
        retrieve(**(kwargs | invalid))
