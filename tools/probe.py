"""组长联调。无参数检查合成向量，指定模态时只读取 train 和 val 的特征。"""
import argparse

import numpy as np

from core.baseline import Baseline
from shared.adapter import Adapter
from shared.spec import DIMS, LABELS, SEED
from tools.study_data import course_splits


def smoke():
    rng = np.random.default_rng(SEED)
    for m, dims in DIMS.items():
        x = rng.standard_normal((15, dims["all"])).astype(np.float32)
        ids = [f"demo_{i}" for i in range(len(x))]
        model = Baseline().fit(x, np.repeat(LABELS, 3), ids)
        result = model.query(x[0], sample_id=ids[0])
        if len(result.hits) != 3 or any(name == ids[0] for name, _ in result.hits):
            raise RuntimeError("检索候选错误")
        print(f"[OK] {m} · {x.shape} → 标准化 → KNN / 余弦 Top-3，已排除查询编号")
    print("以上为随机向量的接线测试，不代表识别性能。")


def validate(modality, feature):
    adapter = Adapter(modality)
    try:
        (train, val, _), _paths = course_splits(adapter, feature)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    model = Baseline().fit(train.x, train.y, train.ids)
    labels = dict(zip(train.ids, train.y))
    correct = retrieved = 0
    for x, sid, label in zip(val.x, val.ids, val.y):
        result = model.query(x, sample_id=sid)
        correct += int(result.label == label)
        retrieved += int(labels[result.hits[0][0]] == label)
    print(f"{modality}/{feature} · 仅验证集 · 训练数 {len(train.ids)} · 验证数 {len(val.ids)}")
    print(f"KNN 正确 {correct}/{len(val.ids)} · 检索首项同类 {retrieved}/{len(val.ids)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=list(DIMS), nargs="?")
    parser.add_argument("--feature", default="all")
    args = parser.parse_args()
    smoke() if args.modality is None else validate(args.modality, args.feature)
