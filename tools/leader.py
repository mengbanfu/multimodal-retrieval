"""组长命令行。demo 是本地教学，fit、infer、evaluate 可直接接入两位队员的模块。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

from core.archive import load_engine, provenance, save_engine
from core.classification import ALGORITHMS
from core.engine import Engine, SIZES
from core.fusion import evaluate_pairs
from shared.adapter import Adapter
from shared.spec import ROOT
from tools.study import study
from tools.study_data import course_splits, digit_view, digits_splits


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def fit_model(source, feature, out, *, root=ROOT, **config):
    """仅拟合 train、校准 val。训练包保留相对路径，移动整个项目仍可检索。"""
    if source == "digits":
        train, val, _ = digits_splits()
        train, val = digit_view(train, feature), digit_view(val, feature)
        paths = None
    else:
        (train, val, _), paths = course_splits(Adapter(source), feature, root=root)
        paths = {key: path.relative_to(root).as_posix() for key, path in paths.items()}
    engine = Engine.fit(source, feature, train, val, paths=paths, provenance=provenance(source, root),
                        **config)
    save_engine(engine, out)
    # 用一个未参加训练的样本核对磁盘往返，包含标签、概率、检索、异常和坐标。
    loaded = load_engine(out, expected_source=source, root=root)
    for name in ALGORITHMS:
        original = engine.infer(val.x[0], algorithm=name)
        restored = loaded.infer(val.x[0], algorithm=name)
        if original != restored:
            raise RuntimeError(f"{name} 加载前后结果不同")
    print(f"[OK] 已保存并复核 {source}/{feature}，训练 {len(train.ids)}，校准 {len(val.ids)}。{out}")
    return loaded


def evaluate_saved(engine, *, test=False, step=5):
    args = SimpleNamespace(source=engine.source, feature=engine.feature, step=step,
                           test=test, save=True, **engine.config)
    return study(args, engine.feature, engine=engine)


def deliver(reports, out):
    from tools.export_study import export_study
    write_json(out / "results.json", reports)
    export_study(reports, out / "export")
    print("逐条结果、CSV 与图表", out)


def practice_fusion(models):
    """同一张手写数字的行、列均值分开建模，只演练配对流程。"""
    _, val, _ = digits_splits()
    row, col = digit_view(val, "row"), digit_view(val, "col")
    pairs = []
    for i, sid in enumerate(val.ids):
        a = models["row"].infer(row.x[i], algorithm="rf")
        b = models["col"].infer(col.x[i], algorithm="rf")
        pairs.append(dict(pair_id=str(sid), image_id=f"row_{sid}", audio_id=f"col_{sid}",
                          true=str(val.y[i]), image=a["probabilities"], audio=b["probabilities"]))
    report = evaluate_pairs(pairs)
    return {"scope": "手写数字教学。image 和 audio 字段在此分别代表行均值和列均值，不能作为图声融合结果。",
            "algorithm": "rf", "split": "val", **report}


def demo(out):
    from tools.check_anomalies import run_check
    print("仅使用本机数字教学数据。所有输出都与实验四正式结果分开。")
    models = {}
    reports = []
    for feature in SIZES["digits"]:
        model = fit_model("digits", feature, out / "models" / feature)
        models[feature] = model
        reports.append(evaluate_saved(model, step=5 if feature == "all" else 2))
    deliver(reports, out)
    write_json(out / "two_views.json", practice_fusion(models))
    run_check(models["all"], out / "novelty")
    case = sample_prediction(models["all"], "digit_283")
    write_json(out / "example.json", case)
    print("[OK] 教学演练完成", out)


def sample_prediction(engine, sample_id, **options):
    if engine.source != "digits":
        raise ValueError("真实模态请用 --file 指定文件")
    _, val, _ = digits_splits()
    val = digit_view(val, engine.feature)
    if sample_id not in val.ids:
        raise ValueError(f"仅演练验证集，编号可选 {list(val.ids)}")
    i = list(val.ids).index(sample_id)
    return {"id": sample_id, "true": str(val.y[i]), **engine.infer(val.x[i], **options)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    demo_parser = commands.add_parser("demo", help="数字练习，四套模型、CSV 和图表")
    demo_parser.add_argument("--out", type=Path)
    fit = commands.add_parser("fit", help="保存可重复使用的模型包")
    fit.add_argument("source", choices=SIZES)
    fit.add_argument("--feature", default="all")
    fit.add_argument("--neighbors", type=int, default=3)
    fit.add_argument("--trees", type=int, default=100)
    fit.add_argument("--c", type=float, default=1.)
    fit.add_argument("--quantile", type=float, default=.95)
    fit.add_argument("--out", type=Path, required=True)
    infer = commands.add_parser("infer", help="加载自训模型并运行一次推理")
    infer.add_argument("model", type=Path)
    data = infer.add_mutually_exclusive_group(required=True)
    data.add_argument("--sample", help="数字练习，例如 digit_283")
    data.add_argument("--file", type=Path, help="真实图像或 WAV")
    infer.add_argument("--algorithm", choices=ALGORITHMS, default="knn")
    infer.add_argument("--metric", choices=["cosine", "euclidean"], default="cosine")
    infer.add_argument("--top-k", type=int, default=3)
    evaluate = commands.add_parser("evaluate", help="使用已保存模型，默认验证集")
    evaluate.add_argument("model", type=Path)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--test", action="store_true", help="冻结参数后使用正式测试集")
    args = parser.parse_args()
    try:
        if args.task == "fit":
            fit_model(args.source, args.feature, args.out, neighbors=args.neighbors,
                      c=args.c, trees=args.trees, quantile=args.quantile)
        elif args.task == "infer":
            engine = load_engine(args.model)
            options = dict(algorithm=args.algorithm, metric=args.metric, k=args.top_k)
            result = (sample_prediction(engine, args.sample, **options) if args.sample
                      else engine.infer_file(args.file, **options))
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            out = args.out or ROOT / "artifacts" / "leader" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out.mkdir(parents=True, exist_ok=False)
            if args.task == "demo":
                demo(out)
            else:
                engine = load_engine(args.model)
                deliver([evaluate_saved(engine, test=args.test)], out)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"无法完成 {args.task} · {exc}\n")


if __name__ == "__main__":
    main()
