"""同一个算法入口，两种数据来源。练习数据不落入课程 data/。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import numpy as np
from sklearn.datasets import load_digits

from core.evaluation import Batch, check_splits
from shared.adapter import Adapter
from shared.spec import DIMS, LEVELS, ROOT, SEED
from tools.check_data import check


def digit_view(batch, feature):
    """在同一批 8×8 手写数字上演示特征对照。行、列均值仍来自同一张图。"""
    if feature == "all":
        return batch
    images = batch.x.reshape(-1, 8, 8)
    row, col = images.mean(axis=2), images.mean(axis=1)
    views = {"row": row, "col": col, "profile": np.hstack([row, col])}
    if feature not in views:
        raise ValueError("digits 可选 row、col、profile 或 all")
    return Batch(views[feature], batch.y, batch.ids)


def digits_splits(include_test=False):
    """使用安装包自带的 0～4，按每类 15/5/5 模拟课设数据量。"""
    x, y = load_digits(n_class=5, return_X_y=True)
    rng = np.random.default_rng(SEED)
    index = np.stack([rng.permutation(np.flatnonzero(y == c))[:25] for c in range(5)])

    def part(start, end):
        rows = index[:, start:end].ravel()
        return Batch(x[rows].astype(np.float32), y[rows].astype(str),
                     np.array([f"digit_{i}" for i in rows]))

    return part(0, 15), part(15, 20), part(20, 25) if include_test else None


def course_splits(adapter, feature, include_test=False, root=ROOT):
    """仅对指定集合调用特征函数。数据检查会校验原始文件与来源。"""
    m = adapter.name
    if not adapter.api.READY:
        raise ValueError(f"{m} 尚未完成。请先用 digits 练习，不会自动替换真实数据。")
    if feature not in DIMS[m]:
        raise ValueError(f"{m} 可用特征为 {list(DIMS[m])}")
    errors = check(root, m, full=True)
    if errors:
        raise ValueError("\n".join(errors))
    with (root / "data" / m / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    def part(split):
        items = [r for r in rows if r["split"] == split]
        x = np.stack([adapter.features(root / r["path"], feature) for r in items])
        return Batch(x, np.array([r["label"] for r in items]), np.array([r["sample_id"] for r in items]))

    parts = part("train"), part("val"), part("test") if include_test else None
    check_splits(*parts)
    paths = {r["sample_id"]: root / r["path"] for r in rows}
    return parts, paths


def perturbations(clean, adapter=None, paths=None, feature="all"):
    """一次只改一个因素。保持查询顺序和标签，分类器与检索库保持冻结。"""
    if adapter is None:
        # 数字像素范围为 0～16。相同噪声方向，不同强度。仅限练习。
        epsilon = np.random.default_rng(SEED).standard_normal(clean.x.shape)
        for sigma in (1, 3, 5):
            x = np.clip(clean.x + sigma * epsilon, 0, 16).astype(np.float32)
            yield f"pixel_noise_{sigma}", Batch(x, clean.y, clean.ids)
        return

    for op, levels in LEVELS[adapter.name].items():
        for level in levels:
            suffix = ".wav" if adapter.name == "audio" else (".jpg" if op == "jpeg" else ".png")
            vectors = []
            with TemporaryDirectory(prefix="lab4_") as folder:
                for sid in clean.ids:
                    # 不同样本使用不同噪声，同一编号跨强度与特征配置复用随机序列。
                    seed = zlib.crc32(sid.encode("utf-8"), SEED)
                    dst = Path(folder) / (str(sid) + suffix)
                    adapter.transform(paths[sid], dst, op, level, seed=seed)
                    vectors.append(adapter.features(dst, feature))
            yield f"{op}_{level}", Batch(np.stack(vectors), clean.y, clean.ids)
