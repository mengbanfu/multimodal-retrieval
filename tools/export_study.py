"""离线导出 study 的 JSON。例：python -m tools.export_study run.json --out artifacts/tables"""
import argparse
from collections import defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
import re

from core.charts import draw_reports
from core.evaluation import classification_metrics


def _same(actual, saved):
    """从逐条结果复算，提前发现记录被改动或混入其他实验。"""
    for key, value in actual.items():
        matches = isclose(value, saved[key]) if isinstance(value, float) else value == saved[key]
        if not matches:
            raise ValueError(f"逐条记录与汇总不一致，检查 {key}")


def _rows(reports):
    tables = defaultdict(list)
    first = reports[0]
    reference = [(q["id"], q["true"]) for q in first["results"]["clean"]["queries"]]
    if not reference or len(set(i for i, _ in reference)) != len(reference):
        raise ValueError("查询集为空或编号重复")
    n = len(reference)
    seen = set()
    for r in reports:
        f = r["feature"]
        if not re.fullmatch("[a-z0-9_]+", f) or f in seen:
            raise ValueError("特征名无效或重复")
        seen.add(f)
        if any(r[k] != first[k] for k in ("source", "split", "seed", "train_ids", "train_labels", "val_ids")):
            raise ValueError("只能比较相同数据、种子和划分的实验")
        if any(r["settings"].get(k) != first["settings"].get(k) for k in ("neighbors", "c", "trees")):
            raise ValueError("对比特征需要固定分类器参数")
        labels = dict(zip(r["train_ids"], r["train_labels"], strict=True))
        if len(labels) != len(r["train_ids"]) or any(i in labels for i, _ in reference):
            raise ValueError("训练样本重复或与查询样本重叠")
        if r["split"] == "val" and [i for i, _ in reference] != r["val_ids"]:
            raise ValueError("验证集编号不符")
        if r["split"] == "test" and any(i in r["val_ids"] for i, _ in reference):
            raise ValueError("测试与验证样本重叠")
        for condition, case in r["results"].items():
            queries = case["queries"]
            if [(q["id"], q["true"]) for q in queries] != reference:
                raise ValueError("不同条件下的查询编号、顺序或标签不一致")
            info = {k: r[k] for k in ("source", "split", "feature", "seed")}
            info.update({k: r["settings"].get(k) for k in ("neighbors", "c", "trees", "quantile")})
            info["condition"] = condition
            classes = case["classification"]
            for name, metrics in classes.items():
                order = metrics["classes"]
                _same(classification_metrics([q["true"] for q in queries],
                                             [q[name] for q in queries], order), metrics)
                fields = {k: metrics[k] for k in ("n", "correct", "accuracy", "macro_f1")}
                tables["classification"].append(dict(info, method=name, **fields))
                for actual, counts in zip(order, metrics["confusion"]):
                    for pred, count in zip(order, counts):
                        tables["confusion"].append(dict(info, method=name, true=actual,
                                                        predicted=pred, count=count))
            for q in queries:
                fields = {key: q[key] for key in ("id", "true", *classes)}
                tables["queries"].append(dict(info, **fields, anomaly_score=q.get("anomaly_score"),
                                              flagged=q.get("flagged")))
            if "anomaly" in case:
                threshold = case["anomaly"]["threshold"]
                flags = [q["anomaly_score"] > threshold for q in queries]
                if flags != [q["flagged"] for q in queries] or sum(flags) != case["anomaly"]["n_flagged"]:
                    raise ValueError("异常阈值与报警记录不符")
                tables["anomaly"].append(dict(info, n=n, **case["anomaly"]))

            for method, metrics in case.get("retrieval", {}).items():
                k = metrics["k"]
                relevant = top1 = 0
                for q in queries:
                    hits = q[method]
                    if k <= 0 or len(hits) != k or len({h[0] for h in hits}) != k:
                        raise ValueError("检索候选数不符或编号重复")
                    for rank, (sid, score) in enumerate(hits, 1):
                        if not isfinite(score):
                            raise ValueError("检索分值必须有限")
                        match = q["true"] == labels[sid]
                        relevant += match
                        top1 += match and rank == 1
                        tables["candidates"].append(dict(info, method=method, id=q["id"], rank=rank,
                            candidate_id=sid, label=labels[sid], score=score, same_class=match))
                _same(dict(n=n, relevant=relevant, first_correct=top1, top1=top1/n,
                           precision_at_k=relevant/(n*k)), metrics)
                tables["retrieval"].append(dict(info, method=method, slots=n*k, **metrics))
    return tables


def export_study(reports, out: Path):
    """校验后导出。无检索或异常检测数据时不生成对应的汇总表。"""
    out = Path(out)
    if not isinstance(reports, list) or not reports:
        raise ValueError("请提供非空的 study 结果列表")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("请使用空目录，保留已有的实验记录")
    tables = _rows(reports)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out / f"{name}.csv").open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    draw_reports(reports, out)
    from tools.project_pca import save_projection
    for r in reports:
        if "pca" in r:
            save_projection(r["pca"], r["source"], r["feature"], out / r["feature"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.json_path.read_text(encoding="utf-8-sig"))
        print("已导出", export_study(data, args.out))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"导出失败，请检查 study 文件和输出路径。{exc}\n")
