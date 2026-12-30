"""组长集成测试。临时 PNG/WAV 是占位输入，真实队员代码没有被改写。"""
import csv
from importlib import import_module
import json
from pathlib import Path
import zlib

import numpy as np
import pytest

from core.archive import load_engine, save_engine
from core.engine import Engine
from shared.spec import DIMS, LABELS, MIN_PER_CLASS
from tools.leader import evaluate_saved, fit_model, sample_prediction
from tools.pairs import evaluate_table, infer_pair
from tools.project_pca import save_projection
from tools.study_data import digits_splits
from tools.svm_walkthrough import walkthrough


def test_binary_svm_decomposition():
    score, label = walkthrough()
    assert score == pytest.approx(-0.20847, abs=1e-4)
    assert label == "2"
    with pytest.raises(ValueError):
        walkthrough("not_a_validation_id")


def test_roundtrip_and_guardrails(tmp_path, monkeypatch):
    folder = tmp_path / "模型包"
    engine = fit_model("digits", "all", folder, trees=5)
    _, val, test = digits_splits(True)
    assert set(engine.val_ids).isdisjoint(test.ids)
    assert engine.pca.n_samples_ == 75
    assert engine.pca.n_features_in_ == 64
    before = sample_prediction(engine, "digit_283")
    assert before["label"] == "3" and before["true"] == "2"
    assert before["probabilities"]["3"] == pytest.approx(2 / 3)
    assert before["hits"][0]["label"] == "2"
    assert before["flagged"] is False
    with pytest.raises(FileExistsError):
        save_engine(engine, folder)
    with pytest.raises(ValueError, match="模态"):
        load_engine(folder, expected_source="image")
    with pytest.raises(ValueError):
        engine.infer(np.zeros(36))

    def forbidden(*args, **kwargs):
        raise AssertionError("重新加载或评估不应重训或重新选阈值")

    monkeypatch.setattr(Engine, "fit", forbidden)
    monkeypatch.setattr(type(engine.detector), "calibrate", forbidden)
    monkeypatch.setattr(type(engine.base), "fit", forbidden)
    loaded = load_engine(folder)
    assert sample_prediction(loaded, "digit_283") == before
    report = evaluate_saved(loaded, test=True, step=4)
    assert report["split"] == "test"
    assert [q["id"] for q in report["results"]["clean"]["queries"]] == test.ids.tolist()
    assert report["results"]["clean"]["anomaly"]["threshold"] == loaded.detector.threshold_
    projection = report["pca"]
    assert len(projection["points"]) == 100
    out = tmp_path / "对照"
    save_projection(projection, "digits", "all", out)
    assert (out / "pca.png").stat().st_size > 1000
    with (out / "pca.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 100
    with (folder / "engine.joblib").open("ab") as f:
        f.write(b"broken")
    with pytest.raises(ValueError, match="损坏"):
        load_engine(folder)


def test_course_inference_with_synthetic_fixtures(tmp_path, monkeypatch):
    from tests.test_data import DataTests
    fixture = DataTests()
    fixture.root = tmp_path
    engines, examples = {}, {}
    for source in ("image", "audio"):
        rows = fixture.make_set(source, n=MIN_PER_CLASS)
        training = next(r for r in rows if r["split"] == "train")
        examples[source] = [r for r in rows if r["split"] == "val" and r["label"] == LABELS[0]][0]
        processed = set()
        api = import_module(f"{source}.api")

        def features(path, feature_type, m=source, seen=processed):
            # 用可复现的模拟向量测试接口和持久化，不产生识别成绩。
            seen.add(Path(path).stem)
            rng = np.random.default_rng(zlib.crc32(Path(path).read_bytes()))
            return rng.standard_normal(DIMS[m][feature_type]).astype(np.float32)

        monkeypatch.setattr(api, "READY", True)
        monkeypatch.setattr(api, f"extract_{source}_features", features)
        out = tmp_path / "models" / source
        engine = fit_model(source, "all", out, trees=4, root=tmp_path)
        assert processed == {r["sample_id"] for r in rows if r["split"] != "test"}
        assert engine.base.train.shape == (75, DIMS[source]["all"])
        query = tmp_path / ("renamed" + Path(training["path"]).suffix)
        query.write_bytes((tmp_path / training["path"]).read_bytes())
        result = engine.infer_file(query, algorithm="svm")
        assert result["matched_train_id"] == training["sample_id"]
        assert sum(result["probabilities"].values()) == pytest.approx(1)
        assert all(x["id"] != training["sample_id"] and (tmp_path / x["path"]).is_file()
                   for x in result["hits"])
        engines[source] = engine

    pair = infer_pair(engines["image"], engines["audio"], tmp_path / examples["image"]["path"],
                      tmp_path / examples["audio"]["path"])
    assert set(pair["probabilities"]) == set(LABELS)
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("pair_id,image_id,audio_id,true,evidence\n" +
                     f"demo,{examples['image']['sample_id']},{examples['audio']['sample_id']},cat,"
                     "synthetic fixture only\n", encoding="utf-8")
    report = evaluate_table(engines["image"], engines["audio"], pairs, root=tmp_path)
    assert report["n"] == 1 and report["split"] == "val"
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError):
        evaluate_table(engines["image"], engines["audio"], pairs, root=tmp_path, test=True)
    # 已保存模型不能混用更新过的提取代码。
    (tmp_path / "image").mkdir()
    (tmp_path / "image" / "api.py").write_text("# new", encoding="utf-8")
    with pytest.raises(ValueError, match="特征代码"):
        load_engine(tmp_path / "models" / "image", root=tmp_path)
