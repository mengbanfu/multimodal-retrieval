"""用手写数字和临时媒体文件验证异常检测流程。"""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.anomaly_eval import EXTERNAL_FIELDS
from shared.spec import FIELDS
from tools import check_anomalies as cli


def _engine(source):
    return SimpleNamespace(source=source, feature="all",
                           base=SimpleNamespace(transform=lambda x: x),
                           detector=SimpleNamespace(threshold_=0.5, scores=lambda x: x[:, 0]))


def _csv(path, fields, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def test_digits_check(tmp_path, monkeypatch):
    out = tmp_path / "手写数字"
    model = _engine("digits")
    monkeypatch.setattr(cli, "load_engine", lambda path: model)
    monkeypatch.setattr("sys.argv", ["check_anomalies", "mock", "--out", str(out)])
    cli.main()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_normal"] == summary["n_abnormal"] == 25
    assert "手写数字" in summary["scope"] and "5～9" in summary["scope"]
    with (out / "samples.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(set(r["sample_id"] for r in rows)) == len(rows) == 50
    assert {r["label"] for r in rows[:25]} == set("01234")
    assert {r["label"] for r in rows[25:]} == set("56789")
    with pytest.raises(FileExistsError):
        cli.run_check(model, out)
    model.feature = "profile"
    with pytest.raises(ValueError, match="all"):
        cli.run_check(model, tmp_path / "invalid")


@pytest.mark.parametrize("external", ["missing", "header", "labeled"])
def test_external_and_normal_scores_are_separate(tmp_path, monkeypatch, external):
    data = tmp_path / "data" / "audio"
    (data / "raw").mkdir(parents=True)
    known = []
    for split in ("train", "val", "test"):
        path = data / "raw" / f"{split}.wav"
        path.write_bytes(split.encode())
        known.append([split, "dog", split, split, path.relative_to(tmp_path).as_posix(), "src", "own"])
    _csv(data / "manifest.csv", FIELDS, known)
    if external != "missing":
        rows = []
        if external == "labeled":
            rows.append(["unknown", "separate", "data/audio/external/other.wav", "local", "own"])
        _csv(data / "external" / "manifest.csv", EXTERNAL_FIELDS, rows)
        (data / "external" / "other.wav").write_bytes(b"external")

    def features(path, feature):
        assert feature == "all"
        return np.array([{"test": .5, "other": .9}[path.stem]])

    monkeypatch.setattr(cli, "check", lambda *a, **kw: [])
    monkeypatch.setattr(cli, "Adapter", lambda name: SimpleNamespace(features=features))
    out = tmp_path / "result"
    summary = cli.run_check(_engine("audio"), out, root=tmp_path)
    assert summary["n_normal"] == 1 and summary["fpr"] == 0
    if external == "labeled":
        assert summary["n_abnormal"] == summary["tp"] == summary["tpr"] == 1
        assert summary["auroc"] == 1
    else:
        assert summary["n_abnormal"] == 0 and summary["tpr"] is None
        assert "仅计算正常误报率" in summary["scope"]
