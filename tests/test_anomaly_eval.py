"""合成分数与临时目录验证，完全独立于真实数据。"""
import csv
import json

import numpy as np
import pytest

from core.anomaly_eval import EXTERNAL_FIELDS, evaluate_anomalies, load_external
from shared.spec import FIELDS


def test_manual_counts_and_rank_metrics():
    normal, abnormal = [0.1, 0.5, 0.9], [0.4, 0.8, 1.0]
    result = evaluate_anomalies(normal, abnormal, threshold=np.float64(0.5))
    assert (result["fp"], result["tn"], result["tp"], result["fn"]) == (1, 2, 2, 1)
    assert result["fpr"] == 1 / 3
    assert result["tpr"] == result["precision"] == result["f1"] == 2 / 3
    assert result["auroc"] == pytest.approx(6 / 9)
    assert result["ap"] == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    # 阈值等于最高分时不报警，原始分数的排序指标不变。
    high = evaluate_anomalies(normal, abnormal, threshold=1)
    assert high["precision"] is None and high["f1"] == high["tpr"] == 0
    for key in ("auroc", "ap"):
        assert high[key] == result[key]


@pytest.mark.parametrize("abnormal", [None, [], np.array([])])
def test_no_positive_examples(abnormal):
    result = evaluate_anomalies([0.1, 0.5, 1.0], abnormal, threshold=0.5)
    assert (result["n_normal"], result["n_abnormal"]) == (3, 0)
    assert result["fp"] == 1 and result["fpr"] == 1 / 3
    assert all(result[k] is None for k in ("tpr", "precision", "f1", "auroc", "ap"))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("normal, abnormal, threshold", [
    ([], [0.5], 0), ([np.nan], [], 0), ([0], [np.inf], 0), ([[0]], [], 0),
    ([0], [[0]], 0), ([0], [], np.nan), ([0], [], [0]),
])
def test_bad_inputs(normal, abnormal, threshold):
    with pytest.raises(ValueError):
        evaluate_anomalies(normal, abnormal, threshold=threshold)


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


@pytest.fixture
def external(tmp_path):
    data = tmp_path / "data" / "image"
    (data / "external").mkdir(parents=True)
    (data / "raw" / "cat").mkdir(parents=True)
    raw = "data/image/raw/cat/img_cat_001.png"
    (tmp_path / raw).write_bytes(b"known")
    _write(data / "manifest.csv", FIELDS, [["img_cat_001", "cat", "s1", "train", raw, "own", "own"]])
    path = "data/image/external/花.png"
    (tmp_path / path).write_bytes(b"external")
    table = data / "external" / "manifest.csv"
    row = ["ext1", "s2", path, "自采, 花", "本人"]
    config = dict(root=tmp_path, modality="image", known_ids=["prior"], known_sources=["earlier"])
    return table, row, config


def test_read_only_and_relative_paths(external):
    table, row, config = external
    _write(table, EXTERNAL_FIELDS, [row])
    original = table.read_bytes()
    assert load_external(table.relative_to(config["root"]), **config) == [dict(zip(EXTERNAL_FIELDS, row))]
    assert table.read_bytes() == original
    with pytest.raises(ValueError):
        load_external(table.parent.parent / "manifest.csv", **config)
    _write(table, EXTERNAL_FIELDS, [])
    assert load_external(table, **config) == []


@pytest.mark.parametrize("col, value", [
    (0, "prior"), (1, "earlier"), (0, "img_cat_001"), (1, "s1"), (4, " "),
    (2, "data/image/external/../raw/cat/img_cat_001.png"), (2, "data/image/external/missing.png"),
])
def test_invalid_and_known_rows(external, col, value):
    table, row, config = external
    row[col] = value
    _write(table, EXTERNAL_FIELDS, [row])
    with pytest.raises(ValueError, match="第 2 行"):
        load_external(table, **config)


def test_duplicates_and_copies(external):
    table, row, config = external
    for contents in (b"known", b"external"):
        (table.parent / "copy.png").write_bytes(contents)
        _write(table, EXTERNAL_FIELDS, [row, ["ext2", "s3", "data/image/external/copy.png", "src", "own"]])
        with pytest.raises(ValueError, match="内容重复"):
            load_external(table, **config)
    _write(table, EXTERNAL_FIELDS, [row, row])
    with pytest.raises(ValueError, match="source_id 重复"):
        load_external(table, **config)
