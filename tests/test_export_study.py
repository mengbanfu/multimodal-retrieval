"""从实际的本地数字练习检查导出，临时目录之外不产生文件。"""
import csv
from types import SimpleNamespace

from PIL import Image
import pytest

from tools.export_study import export_study
from tools.study import study


def _run(step, feature="all"):
    args = SimpleNamespace(source="digits", step=step, test=False, neighbors=3, c=1.0,
                           trees=5, quantile=.95)
    return study(args, feature)


def _read(folder, name):
    path = folder / f"{name}.csv"
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_export_full_study(tmp_path):
    report = _run(5)
    out = export_study([report], tmp_path / "课程结果")
    queries = _read(out, "queries")
    candidates = _read(out, "candidates")
    summary = _read(out, "retrieval")
    assert len(queries) == 25 * 4 and len(candidates) == 25 * 4 * 2 * 3
    assert len(summary) == 8 and int(summary[0]["slots"]) == 75
    assert sum(int(v["count"]) for v in _read(out, "confusion")) == 25 * 4 * 3
    assert float(queries[0]["anomaly_score"]) == report["results"]["clean"]["queries"][0]["anomaly_score"]
    assert len(_read(out, "anomaly")) == 4
    for name in ("classification", "retrieval", "confusion", "robustness_pixel_noise"):
        with Image.open(out / "all" / f"{name}.png") as image:
            image.verify()
    with pytest.raises(ValueError, match="空目录"):
        export_study([report], out)


def test_classification_only_and_bad_input(tmp_path):
    report = _run(2)
    second = _run(2, "row")
    out = export_study([report, second], tmp_path / "sweep")
    assert (out / "features.png").is_file() and not (out / "retrieval.csv").exists()
    assert len(_read(out, "classification")) == 6
    second["results"]["clean"]["queries"].reverse()
    with pytest.raises(ValueError, match="不一致"):
        export_study([report, second], tmp_path / "mismatch")
    report["results"]["clean"]["classification"]["knn"]["accuracy"] = .99
    with pytest.raises(ValueError, match="准确率|accuracy"):
        export_study([report], tmp_path / "bad")
    report["feature"] = "../bad"
    with pytest.raises(ValueError, match="特征名"):
        export_study([report], tmp_path / "bad")
