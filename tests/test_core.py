import numpy as np
import pytest

from core.baseline import Baseline
from shared.adapter import Adapter
from shared.spec import DIMS


def test_query():
    x = np.array([[1, 1], [1, 1.1], [1, 1.2], [5, 5], [5, 5.1], [5, 5.2]])
    ids = list("abcdef")
    model = Baseline().fit(x, ["cat"] * 3 + ["dog"] * 3, ids)
    old_mean = model.scaler.mean_.copy()
    answer = model.query(x[0], sample_id="a")
    assert answer.label == "cat" and answer.hits[0][0] in ("b", "c")
    assert "a" not in dict(answer.hits)
    assert len(answer.hits) == 3
    model.query([1000, 1000])
    np.testing.assert_array_equal(model.scaler.mean_, old_mean)


@pytest.mark.parametrize("modality", DIMS)
def test_integration_shape(modality, monkeypatch):
    adapter = Adapter(modality)
    name = f"extract_{modality}_features"
    size = DIMS[modality]["all"]
    for vector in (np.zeros(size - 1, np.float32), np.zeros(size), np.full(size, np.nan, np.float32)):
        monkeypatch.setattr(adapter.api, name, lambda *a, **kw: vector)
        with pytest.raises(ValueError):
            adapter.features("unused")
