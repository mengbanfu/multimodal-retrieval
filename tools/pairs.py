"""使用两个本地自训模型做单对推理，或通过同一事件的显式配对表比较三种决策。"""
import argparse
import csv
import json
from pathlib import Path

from core.archive import load_engine
from core.classification import ALGORITHMS
from core.fusion import evaluate_pairs, fuse
from shared.spec import ROOT
from tools.check_data import check

FIELDS = ("pair_id", "image_id", "audio_id", "true", "evidence")


def infer_pair(image_engine, audio_engine, image_file, audio_file, *, algorithm="rf", alpha=0.5):
    """模型由调用者加载，可复用。单对输出仅供展示，不会计入正式评估。"""
    if image_engine.source != "image" or audio_engine.source != "audio":
        raise ValueError("请依次传入图像和音频模型")
    image = image_engine.infer_file(image_file, algorithm=algorithm)
    audio = audio_engine.infer_file(audio_file, algorithm=algorithm)
    # SVC 的 predict 可能与概率最大类不同。保留原预测，融合单独使用概率。
    result = fuse(image["probabilities"], audio["probabilities"], alpha=alpha)
    return {**result, "algorithm": algorithm, "image": image, "audio": audio}


def _manifest(root, modality):
    errors = check(root, modality, full=True)
    if errors:
        raise ValueError(f"{modality} 正式清单未通过校验\n" + "\n".join(errors))
    with (root / "data" / modality / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        return {row["sample_id"]: row for row in csv.DictReader(f)}


def _paired_rows(path, root, split):
    # 不按编号、文件顺序或类别猜测对应关系。evidence 由采集者记录并人工核实。
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"配对表头应为 {','.join(FIELDS)}")
        rows = list(reader)
    if not rows:
        raise ValueError("配对表为空，请先核对同一事件的图像和音频")
    manifests = {m: _manifest(root, m) for m in ("image", "audio")}
    seen = {field: set() for field in ("pair_id", "image_id", "audio_id")}
    for n, row in enumerate(rows, 2):
        if None in row or any(not (v or "").strip() or v != v.strip() for v in row.values()):
            raise ValueError(f"配对表第 {n} 行需完整填写各列及同一事件依据 evidence，去掉首尾空格")
        for field, used in seen.items():
            if row[field] in used:
                raise ValueError(f"第 {n} 行 {field} 重复，每份素材只能参与一对")
            used.add(row[field])
        for modality, table in manifests.items():
            sid = row[f"{modality}_id"]
            item = table.get(sid)
            if item is None or item["split"] != split or item["label"] != row["true"]:
                raise ValueError(f"第 {n} 行 {sid} 必须属于 {modality} 的 {split} 集且与 true 一致")
            row[f"{modality}_path"] = root / item["path"]
            row[f"{modality}_source_id"] = item["source_id"]
    return rows


def evaluate_table(image_engine, audio_engine, pairs, *, algorithm="rf", alpha=0.5,
                   test=False, root=ROOT):
    """仅接收同一划分的配对表。默认验证集，冻结算法和权重后再单独评估测试表。"""
    split = "test" if test else "val"
    rows = _paired_rows(pairs, Path(root), split)
    inputs = []
    for row in rows:
        result = infer_pair(image_engine, audio_engine, row["image_path"], row["audio_path"],
                            algorithm=algorithm, alpha=alpha)
        inputs.append({**row, "image": result["image"]["probabilities"],
                       "audio": result["audio"]["probabilities"]})
    report = evaluate_pairs(inputs, alpha=alpha)
    for item, raw in zip(report["predictions"], inputs):
        for key in ("evidence", "image_source_id", "audio_source_id", "image", "audio"):
            item[key] = raw[key]
    return {**report, "split": split, "algorithm": algorithm,
            "decision_rule": "argmax_probability", "paired_by": "explicit_event_evidence"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_model", type=Path)
    parser.add_argument("audio_model", type=Path)
    parser.add_argument("--image-file", type=Path)
    parser.add_argument("--audio-file", type=Path)
    parser.add_argument("--pairs", type=Path, help="每行必须注明同一事件配对依据，见 docs/pairs_template.csv")
    parser.add_argument("--test", action="store_true", help="仅限测试集配对表，默认使用验证集")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="rf")
    parser.add_argument("--alpha", type=float, default=0.5, help="图像权重，音频权重为 1-alpha")
    parser.add_argument("--out", type=Path, help="可选，写入新的 JSON 文件")
    args = parser.parse_args(argv)
    if args.pairs and (args.image_file or args.audio_file):
        parser.error("配对表与单对文件两种模式请选择其一")
    if not args.pairs and (args.test or not (args.image_file and args.audio_file)):
        parser.error("单对模式需同时提供 --image-file、--audio-file，--test 仅用于 --pairs")
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha 必须在 [0, 1] 内")
    if args.out and args.out.exists():
        parser.error("保留已有文件，请指定新的 --out 路径")
    try:
        image = load_engine(args.image_model, expected_source="image")
        audio = load_engine(args.audio_model, expected_source="audio")
        options = dict(algorithm=args.algorithm, alpha=args.alpha)
        if args.pairs:
            result = evaluate_table(image, audio, args.pairs, test=args.test, **options)
        else:
            result = infer_pair(image, audio, args.image_file, args.audio_file, **options)
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
            print(f"已保存 {args.out}")
        else:
            print(text)
    except (ValueError, OSError, csv.Error, NotImplementedError) as exc:
        parser.exit(1, f"配对分析失败 · {exc}\n")


if __name__ == "__main__":
    main()
