"""仅保存和读取自己在本地训练的可信模型包。校验摘要用来发现损坏，不验证来源。"""
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn

from core.engine import Engine, SIZES
from shared.spec import ROOT, VERSION, SEED


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "sklearn": sklearn.__version__, "joblib": joblib.__version__, "api": VERSION}


def provenance(source, root=ROOT):
    """记录课程清单、训练/验证媒体与提取代码的版本。测试媒体不用于拟合。"""
    if source == "digits":
        return {"dataset": "sklearn.load_digits/0-4", "seed": SEED}
    if source not in ("image", "audio"):
        raise ValueError("未知数据源")
    manifest = root / "data" / source / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    hashes = {r["sample_id"]: digest(root / r["path"]) for r in rows if r["split"] in ("train", "val")}
    package = root / source
    code = {p.relative_to(root).as_posix(): digest(p) for p in package.rglob("*.py")
            if not p.name.startswith("test_")}
    return {"manifest": digest(manifest), "extractor": code, "media": hashes,
            "train_by_hash": {hashes[r["sample_id"]]: r["sample_id"] for r in rows
                              if r["split"] == "train"}}


def describe(engine):
    return {"format": 1, "source": engine.source, "feature": engine.feature,
            "dimensions": int(engine.base.train.shape[1]), "config": engine.config,
            "versions": versions(), "seed": SEED, "train_ids": engine.base.ids.tolist(),
            "val_ids": engine.val_ids, "classes": sorted(set(engine.base.labels.tolist())),
            "threshold": engine.detector.threshold_, "provenance": engine.provenance}


def save_engine(engine, folder):
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"保留已有模型，请改用新目录 {folder}")
    if not engine.provenance:
        raise ValueError("保存前请记录训练数据版本")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        payload = stage / "engine.joblib"
        joblib.dump(engine, payload, compress=3)
        meta = {**describe(engine), "sha256": digest(payload)}
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False,
                                                        allow_nan=False), encoding="utf-8")
        stage.rename(folder)
    return folder


def load_engine(folder, *, expected_source=None, root=ROOT):
    """加载本项目自行训练的目录。禁止把上传文件当作 joblib 模型。"""
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    source = meta["source"]
    if expected_source is not None and expected_source != source:
        raise ValueError("模型模态不匹配")
    if meta["format"] != 1 or meta["versions"] != versions():
        raise ValueError("模型格式或依赖版本不同，请在当前环境重新训练")
    if SIZES.get(source, {}).get(meta["feature"]) != meta["dimensions"]:
        raise ValueError("模型特征维度不匹配")
    if provenance(source, root) != meta["provenance"]:
        raise ValueError("数据清单、训练样本或特征代码已更新，请重新训练")
    payload = folder / "engine.joblib"
    if digest(payload) != meta.pop("sha256"):
        raise ValueError("模型文件损坏或与元数据不匹配")
    engine = joblib.load(payload)
    if not isinstance(engine, Engine) or describe(engine) != meta:
        raise ValueError("模型内容和元数据不一致")
    return engine
