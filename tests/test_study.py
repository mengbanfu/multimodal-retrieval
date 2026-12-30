"""不依赖正式媒体。教学小例子和接入边界的回归测试。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.baseline import Baseline
from core.evaluation import Batch, check_splits, classification_metrics, retrieval_metrics
from shared.spec import DIMS, LEVELS
from tools.knn_walkthrough import IDS, Q, X, Y, manual_knn
from tools.study import study
from tools.study_data import course_splits, digits_splits, perturbations


@pytest.mark.parametrize("k,label", [(1, "cat"), (3, "dog"), (5, "cat")])
def test_manual_knn_and_retrieval_are_independent(k, label):
    model = Baseline(neighbors=k).fit(X, Y, IDS)
    np.testing.assert_allclose(model.scaler.mean_, [2, 30])
    np.testing.assert_allclose(model.scaler.var_, [2, 200])
    assert manual_knn(X, Y, Q, 1)[0] == "dog"
    winner, d, _ = manual_knn(model.train, Y, model.transform(Q[None, :])[0], k)
    np.testing.assert_allclose(d ** 2, [.5, 2, 1, 2.5, 9], atol=1e-5)
    assert model.query(Q, k=1).label == model.query(Q, k=4).label == label == winner
    assert model.query(Q, k=1).hits[0][0] == "C"
    assert model.query(Q, k=1, metric="euclidean").hits[0][0] == "A"


def test_metrics_with_known_answers():
    m = classification_metrics(["a", "a", "b", "b"], ["a", "a", "a", "b"], ["a", "b"])
    assert m["confusion"] == [[2, 0], [1, 1]] and m["accuracy"] == 0.75
    assert m["macro_f1"] == pytest.approx((4 / 5 + 2 / 3) / 2)
    queries = Batch(Q[None, :], np.array(["cat"]), np.array(["query"]))
    metrics, _ = retrieval_metrics(Baseline().fit(X, Y, IDS), queries, "euclidean")
    assert metrics["top1"] == 1 and metrics["precision_at_k"] == pytest.approx(1 / 3)


def test_learning_data_separation():
    train, val, test = digits_splits(True)
    check_splits(train, val, test)
    assert digits_splits()[2] is None
    with pytest.raises(ValueError, match="同一个"):
        check_splits(train, train)
    with pytest.raises(ValueError):
        Baseline(neighbors=6).fit(X, Y, IDS)
    with pytest.raises(ValueError):
        Baseline().fit(X, Y, IDS).query(np.array([[1, 2]]))


def test_practice_pipeline_has_frozen_threshold():
    args = SimpleNamespace(source="digits", step=5, test=False, neighbors=3, c=1.0, trees=5, quantile=.95)
    report = study(args, "all")
    json.dumps(report, allow_nan=False)
    cases = report["results"]
    assert len(cases) == 4
    assert len({case["anomaly"]["threshold"] for case in cases.values()}) == 1
    for case in cases.values():
        assert [row["id"] for row in case["queries"]] == report["val_ids"]
        for row in case["queries"]:
            assert all(sid in report["train_ids"] for sid, _ in row["cosine"])
    assert set(cases["clean"]["classification"]) == {"knn", "svm", "rf"}


@pytest.mark.parametrize("modality", ["image", "audio"])
def test_course_integration_on_fake_adapter(tmp_path, monkeypatch, modality):
    # 只测试选行和调用顺序，正式文件检查另见 test_data.py。
    import csv
    from shared.spec import FIELDS, LABELS
    seen, calls = [], []
    table = tmp_path / "data" / modality / "manifest.csv"
    table.parent.mkdir(parents=True)
    with table.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for split in ("train", "val", "test"):
            for label in LABELS:
                key = f"{split}_{label}"
                w.writerow([key, label, key, split, key, "synthetic", "test"])
    monkeypatch.setattr("tools.study_data.check", lambda *a, **kw: [])

    def features(path, feature):
        seen.append(path.name)
        return np.zeros(DIMS[modality][feature], np.float32)

    def transform(src, dst, op, level, *, seed):
        calls.append((src.name, op, level, seed))
        assert dst != src
        dst.write_bytes(b"stub")

    adapter = SimpleNamespace(name=modality, api=SimpleNamespace(READY=False),
                              features=features, transform=transform)
    with pytest.raises(ValueError, match="尚未完成"):
        course_splits(adapter, "all", root=tmp_path)
    adapter.api.READY = True
    (train, val, test), paths = course_splits(adapter, "all", root=tmp_path)
    assert test is None and not any(name.startswith("test") for name in seen)
    assert train.x.shape == (5, DIMS[modality]["all"])
    outputs = list(perturbations(val, adapter, paths))
    assert len(outputs) == sum(map(len, LEVELS[modality].values()))
    assert all(np.array_equal(batch.ids, val.ids) for _, batch in outputs)
    assert {row[0] for row in calls} == set(val.ids)
    assert len({row[-1] for row in calls}) == len(val.ids)
    (_, _, held_out), _ = course_splits(adapter, "all", True, root=tmp_path)
    assert set(held_out.ids).isdisjoint(train.ids) and set(held_out.ids).isdisjoint(val.ids)
