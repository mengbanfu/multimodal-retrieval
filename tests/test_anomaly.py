"""用合成坐标检查实现和分数方向，不能用这些结果推断真实图像或音频检出率。"""

import numpy as np
import pytest

from core.anomaly import AnomalyDetector


@pytest.fixture
def train():
    return np.random.default_rng(42).normal(size=(100, 2))


def test_score_order_and_calibration_do_not_retrain(train, monkeypatch):
    detector = AnomalyDetector(n_estimators=50).fit(train)
    query = np.array([[0, 0], [10, 10]])
    before = detector.scores(query)
    assert before.shape == (2,)
    assert before[0] < before[1]
    np.testing.assert_allclose(before, -detector.model.score_samples(query))
    validation = np.random.default_rng(123).normal(size=(25, 2))
    expected = np.quantile(detector.scores(validation), 0.95)
    trees = tuple(detector.model.estimators_)

    def forbid_fit(*args, **kwargs):
        pytest.fail("校准只能用已有的森林打分")

    monkeypatch.setattr(detector.model, "fit", forbid_fit)
    assert detector.calibrate(validation) == pytest.approx(expected)
    assert detector.threshold_ == pytest.approx(expected)
    assert tuple(detector.model.estimators_) == trees
    np.testing.assert_array_equal(detector.scores(query), before)
    flags = detector.flags(query)
    assert flags.dtype == np.bool_
    np.testing.assert_array_equal(flags, [False, True])


def test_boundary_and_refit(train):
    detector = AnomalyDetector(seed=3, n_estimators=10)
    with pytest.raises(RuntimeError, match="fit"):
        detector.scores(train)
    detector.fit(train)
    with pytest.raises(RuntimeError, match="calibrate"):
        detector.flags(train)
    val = np.array([[-0.7, 1.2], [1, 0], [0.1, 0.2]])
    threshold = detector.calibrate(val, quantile=0.5)
    assert threshold == np.median(detector.scores(val))
    np.testing.assert_array_equal(detector.flags(val), detector.scores(val) > threshold)
    detector.fit(train + 5)
    assert detector.threshold_ is None
    with pytest.raises(RuntimeError, match="calibrate"):
        detector.flags(val)


def test_reject_invalid_batches_and_quantiles(train):
    detector = AnomalyDetector(n_estimators=5)
    for bad in ([], [1, 2], [[1, 2]], [[np.nan], [2]], np.empty((3, 0))):
        with pytest.raises(ValueError):
            detector.fit(bad)
    detector.fit(train)
    for bad in (np.empty((0, 2)), [[2]], [1, 2], [[0, np.inf]]):
        with pytest.raises(ValueError):
            detector.calibrate(bad)
    for q in (-0.1, 1.01, np.nan):
        with pytest.raises(ValueError):
            detector.calibrate(train[:3], quantile=q)
