"""用已保存的模型与固定阈值做一次独立异常评估，仅在确定方案后使用。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

from core.anomaly_eval import evaluate_anomalies, load_external
from core.archive import load_engine
from shared.adapter import Adapter
from shared.spec import ROOT, SEED
from tools.check_data import check
from tools.study_data import digits_splits


def _digits():
    # 已知 0～4 的编号来自五类子集。未知 5～9 来自完整库，用另一种编号以免混淆。
    test = digits_splits(True)[2]
    x, y = load_digits(return_X_y=True)
    rng = np.random.default_rng(SEED)
    indices = [i for c in range(5, 10) for i in rng.permutation(np.flatnonzero(y == c))[:5]]
    normal = list(zip(test.ids, test.y, test.x))
    abnormal = [(f"full_digit_{i}", str(y[i]), x[i]) for i in indices]
    return normal, abnormal


def _course(engine, root):
    modality = engine.source
    errors = check(root, modality, full=True)
    if errors:
        raise ValueError("\n".join(errors))
    data = root / "data" / modality
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        known = list(csv.DictReader(f))
    table = data / "external" / "manifest.csv"
    external = load_external(table, root=root, modality=modality,
                             known_ids=[r["sample_id"] for r in known],
                             known_sources=[r["source_id"] for r in known]) if table.exists() else []
    adapter = Adapter(modality)

    def sample(row):
        return row["sample_id"], row.get("label", "external"), adapter.features(
            root / row["path"], engine.feature)

    return [sample(r) for r in known if r["split"] == "test"], [sample(r) for r in external]


def run_check(engine, out: Path, root=ROOT) -> dict:
    """样本只通过 transform 与 scores，禁止用它们重新确定阈值。"""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"请使用新的输出目录 {out}")
    if engine.source == "digits":
        if engine.feature != "all":
            raise ValueError("手写数字演示要求使用 all 特征模型")
        normal, abnormal = _digits()
        scope = "教学演示。正常为手写数字 0～4，类别外为 5～9，各类 5 个。"
    elif engine.source in ("image", "audio"):
        normal, abnormal = _course(engine, Path(root).resolve())
        scope = "课程数据。正常为五类测试集，类别外来自单独登记的人工样本。"
    else:
        raise ValueError("仅支持 digits、image 或 audio")

    rows = normal + abnormal
    if not normal:
        raise ValueError("独立正常测试集为空")
    threshold = engine.detector.threshold_
    scores = engine.detector.scores(engine.base.transform(np.stack([r[2] for r in rows])))
    n = len(normal)
    metrics = evaluate_anomalies(scores[:n], scores[n:], threshold=threshold)
    if not abnormal:
        scope += "未提供类别外样本，仅计算正常误报率。"
    summary = dict(source=engine.source, feature=engine.feature, split="test", scope=scope, **metrics)

    out.mkdir(parents=True, exist_ok=False)
    with (out / "samples.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "feature", "sample_id", "label", "is_abnormal", "score",
                         "threshold", "flagged"])
        for i, ((sid, label, _), score) in enumerate(zip(rows, scores, strict=True)):
            writer.writerow([engine.source, engine.feature, sid, label, int(i >= n), float(score),
                             threshold, int(score > threshold)])
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="自己训练的可信模型目录")
    parser.add_argument("--out", required=True, type=Path, help="新建输出目录，保留历史结果")
    args = parser.parse_args()
    try:
        summary = run_check(load_engine(args.model), args.out)
    except (OSError, ValueError, csv.Error, NotImplementedError) as exc:
        parser.exit(1, f"评估失败 · {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    print("已保存", args.out)


if __name__ == "__main__":
    main()
