"""第 2～5 课。默认只使用本机教学数据、只看验证集，逐步增加比较项。"""
import argparse
from datetime import datetime
import json
import platform

import numpy as np
import sklearn

from core.anomaly import AnomalyDetector
from core.engine import train_models, SIZES
from core.evaluation import classification_metrics, retrieval_metrics
from shared.adapter import Adapter
from shared.spec import DIMS, LABELS, ROOT, SEED
from tools.study_data import course_splits, digit_view, digits_splits, perturbations


def evaluate(models, queries, classes, *, step, detector=None):
    """用同一批查询比较所有分类器。检索和异常评分共用同一套标准化坐标。"""
    rows = [{"id": str(i), "true": str(y)} for i, y in zip(queries.ids, queries.y)]
    report = {"classification": {}, "queries": rows}
    for name, model in models.items():
        predicted = model.predict(queries.x)
        metrics = classification_metrics(queries.y, predicted, classes)
        report["classification"][name] = metrics
        print(f"  {name:4s} 正确 {metrics['correct']}/{metrics['n']}  "
              f"准确率 {metrics['accuracy']:.1%}  Macro-F1 {metrics['macro_f1']:.3f}")
        for row, label in zip(rows, predicted):
            row[name] = str(label)

    base = models["knn"]
    if step >= 3:
        report["retrieval"] = {}
        for metric in ("cosine", "euclidean"):
            summary, hits = retrieval_metrics(base, queries, metric)
            report["retrieval"][metric] = summary
            print(f"  {metric:9s} 首项同类 {summary['first_correct']}/{summary['n']}  "
                  f"Precision@3 {summary['precision_at_k']:.1%}")
            for row, top in zip(rows, hits):
                row[metric] = top

    if step >= 4:
        scores = detector.scores(base.transform(queries.x))
        flags = scores > detector.threshold_
        print(f"  异常阈值 {detector.threshold_:.4f}  超过阈值 {flags.sum()}/{len(scores)}")
        report["anomaly"] = {"threshold": detector.threshold_, "n_flagged": int(flags.sum())}
        for row, score, flag in zip(rows, scores, flags):
            row.update(anomaly_score=float(score), flagged=bool(flag))
    return report


def study(args, feature, *, engine=None):
    adapter = paths = None
    if engine is not None and (engine.source, engine.feature) != (args.source, feature):
        raise ValueError("评估数据与模型的来源、特征需一致")
    if args.source == "digits":
        train, val, test = digits_splits(args.test)
        train = digit_view(train, feature)
        classes = list("01234")
    else:
        adapter = Adapter(args.source)
        (train, val, test), paths = course_splits(adapter, feature, args.test)
        classes = list(LABELS)

    original = test if args.test else val
    clean = digit_view(original, feature) if adapter is None else original
    split = "test" if args.test else "val"
    print(f"\n{args.source}/{feature}   train {train.x.shape}   {split} {clean.x.shape}")
    if engine is None:
        models = train_models(train, neighbors=args.neighbors, c=args.c, trees=args.trees)
    else:
        if train.ids.tolist() != engine.base.ids.tolist() or val.ids.tolist() != engine.val_ids:
            raise ValueError("数据划分与训练时不一致")
        if (not np.array_equal(train.y, engine.base.labels)
                or not np.allclose(engine.base.transform(train.x), engine.base.train, atol=1e-5)):
            raise ValueError("训练集特征或标签已变，请检查提取逻辑")
        models = engine.models
    detector = None
    if args.step >= 4:
        base = models["knn"]
        if engine is not None:
            detector = engine.detector
        else:
            detector = AnomalyDetector(seed=SEED).fit(base.train)
            calibration = digit_view(val, feature) if adapter is None else val
            detector.calibrate(base.transform(calibration.x), quantile=args.quantile)
        print("正常验证集定阈值。报警数不代表异常检出率。")

    print("原始查询")
    results = {"clean": evaluate(models, clean, classes, step=args.step, detector=detector)}
    if args.step == 2:
        m = results["clean"]["classification"]["knn"]
        print("KNN 混淆矩阵，行是真值，列是预测，顺序", classes)
        print(np.array(m["confusion"]))
    if args.step == 5:
        # 模型、标准化器、检索库和异常阈值都固定。只替换查询集。
        for name, batch in perturbations(original, adapter, paths, feature):
            if adapter is None:
                batch = digit_view(batch, feature)
            print(name)
            results[name] = evaluate(models, batch, classes, step=args.step, detector=detector)

    extra = {}
    if engine is not None:
        from tools.project_pca import projection
        extra = {"pca": projection(engine, clean, split), "provenance": engine.provenance}
    return {"source": args.source, "feature": feature, "split": split, "seed": SEED, **extra,
            "settings": vars(args), "train_ids": train.ids.tolist(), "val_ids": val.ids.tolist(),
            "train_labels": train.y.tolist(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scikit-learn": sklearn.__version__},
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=(2, 3, 4, 5), help="2 分类，3 加检索，4 加异常，5 加扰动")
    parser.add_argument("--source", default="digits", choices=("digits", *DIMS))
    parser.add_argument("--feature", default="all", help="单一配置，或 sweep 比较各单特征与拼接")
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--c", type=float, default=1.0, help="SVM 误差惩罚")
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--test", action="store_true", help="仅在参数冻结后使用测试集")
    parser.add_argument("--save", action="store_true", help="在 artifacts/study 下保存本次 JSON")
    args = parser.parse_args()
    if args.source == "digits":
        print("练习数据 · sklearn 手写数字 0～4，与实验四真实成绩无关。")
    features = list(SIZES[args.source]) if args.feature == "sweep" else [args.feature]
    try:
        reports = [study(args, f) for f in features]
    except (ValueError, FileNotFoundError, NotImplementedError) as exc:
        parser.exit(1, f"无法评估 · {exc}\n")
    if args.save:
        directory = ROOT / "artifacts" / "study"
        directory.mkdir(exist_ok=True, parents=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = directory / f"{args.source}_{reports[0]['split']}_{stamp}.json"
        with path.open("x", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2, allow_nan=False)
        print("已保存", path)


if __name__ == "__main__":
    main()
