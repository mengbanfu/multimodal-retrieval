"""用临时清单和模型替身验证配对规则与 CLI，不能把这些数值用作真实实验结果。"""
import csv
import json

import pytest

from shared.spec import FIELDS
from tools import pairs


class FakeEngine:
    def __init__(self, source):
        self.source = source
        self.calls = []

    def infer_file(self, path, *, algorithm):
        self.calls.append((path, algorithm))
        probs = {"cat": 0.8, "dog": 0.2} if self.source == "image" else {"dog": 0.6, "cat": 0.4}
        return {"label": "dog", "probabilities": probs}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    # 正式媒体检查已在 test_data 中覆盖，本测试专注配对表。
    monkeypatch.setattr(pairs, "check", lambda root, modality, full: [] if full else ["缺少 full"])
    for m in ("image", "audio"):
        path = tmp_path / "data" / m / "manifest.csv"
        path.parent.mkdir(parents=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            for i, split in enumerate(["val", "val", "train", "test"]):
                sid = f"{m}_{i}"
                writer.writerow([sid, "cat", f"orig_{sid}", split, "files/" + sid, "stub", "stub"])
    output = tmp_path / "配对.csv"
    return FakeEngine("image"), FakeEngine("audio"), output


def write_rows(path, *lines):
    path.write_text(",".join(pairs.FIELDS) + "\n" + "\n".join(lines), encoding="utf-8-sig")


def test_explicit_pairs_and_probability_labels(setup, tmp_path):
    image, audio, table = setup
    write_rows(table, "p1,image_0,audio_1,cat,事件记录甲", "p2,image_1,audio_0,cat,事件记录乙")
    report = pairs.evaluate_table(image, audio, table, root=tmp_path, algorithm="svm")
    assert report["n"] == 2 and report["split"] == "val"
    assert audio.calls == [(tmp_path / "files" / f"audio_{i}", "svm") for i in (1, 0)]
    assert report["image"]["correct"] == 2 and report["audio"]["correct"] == 0
    assert report["fusion"]["correct"] == 2 and report["conflicts"] == 2
    row = report["predictions"][0]
    assert row["evidence"] == "事件记录甲" and row["audio_source_id"] == "orig_audio_1"
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="test"):
        pairs.evaluate_table(image, audio, table, root=tmp_path, test=True)
    write_rows(table, "p3,image_3,audio_3,cat,事件记录丙")
    report = pairs.evaluate_table(image, audio, table, root=tmp_path, test=True)
    assert report["split"] == "test" and report["n"] == 1


@pytest.mark.parametrize("bad", [
    "p2,image_2,audio_1,cat,训练样本", "p2,image_1,audio_3,cat,跨集合",
    "p2,image_1,audio_1,cat, ", "p2,image_1,audio_1,dog,错误标签",
    "p2,image_1,audio_9,cat,编号不存在", "p2,image_1,audio_0,cat,音频复用",
    "p2,image_0,audio_1,cat,图片复用", "p1,image_1,audio_1,cat,配对重复",
])
def test_reject_before_inference(setup, tmp_path, bad):
    image, audio, table = setup
    write_rows(table, "p1,image_0,audio_0,cat,事件记录甲", bad)
    with pytest.raises(ValueError):
        pairs.evaluate_table(image, audio, table, root=tmp_path)
    assert not image.calls and not audio.calls


def test_cli_single_pair(setup, monkeypatch, tmp_path):
    image, audio, _ = setup
    engines = {"image": image, "audio": audio}
    monkeypatch.setattr(pairs, "load_engine", lambda path, expected_source: engines[expected_source])
    path = tmp_path / "out" / "result.json"
    cmd = ["i", "a", "--image-file", "file.jpg", "--audio-file", "file.wav",
           "--out", str(path), "--algorithm", "svm", "--alpha", "0.9"]
    pairs.main(cmd)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["image_label"] == "cat" and result["image"]["label"] == "dog"
    assert result["label"] == "cat" and result["alpha"] == .9 and result["conflict"]
    for extra in ([], ["--test"], ["--pairs", "table.csv"]):
        with pytest.raises(SystemExit):
            pairs.main(cmd + extra)
    assert len(image.calls) == len(audio.calls) == 1


def test_empty_and_wrong_manifest(setup, tmp_path, monkeypatch):
    image, audio, table = setup
    write_rows(table)
    with pytest.raises(ValueError, match="为空"):
        pairs.evaluate_table(image, audio, table, root=tmp_path)
    write_rows(table, "p1,image_0,audio_0,cat,事件记录甲")
    monkeypatch.setattr(pairs, "check", lambda *a, **kw: ["来源重复"])
    with pytest.raises(ValueError, match="来源重复"):
        pairs.evaluate_table(image, audio, table, root=tmp_path)
