"""在阈值已固定的前提下评价异常分。类别外样本与五分类清单分开。"""
import csv
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


EXTERNAL_FIELDS = ("sample_id", "source_id", "path", "source", "license")


def _scores(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name}应为一维有限数值数组")
    return values


def evaluate_anomalies(normal_scores, abnormal_scores=None, *, threshold: float) -> dict:
    """分数严格大于阈值才报警。正类为已标注的异常，未定义的指标写为 None。"""
    normal = _scores(normal_scores, "正常分数")
    abnormal = _scores([] if abnormal_scores is None else abnormal_scores, "异常分数")
    if not len(normal):
        raise ValueError("至少需要一个正常样本才能计算误报率")
    threshold = np.asarray(threshold, dtype=float)
    if threshold.ndim != 0 or not np.isfinite(threshold):
        raise ValueError("阈值应为有限标量")

    fp = int(np.count_nonzero(normal > threshold))
    tp = int(np.count_nonzero(abnormal > threshold))
    tn, fn = len(normal) - fp, len(abnormal) - tp
    result = dict(threshold=float(threshold), n_normal=len(normal), n_abnormal=len(abnormal),
                  tp=tp, fp=fp, tn=tn, fn=fn, fpr=fp / len(normal), tpr=None,
                  precision=None, f1=None, auroc=None, ap=None)
    if not len(abnormal):
        return result

    # TPR/FPR 只看固定阈值下的结果，AUROC 和 AP 需要全部原始分数。
    truth = np.r_[np.zeros(len(normal)), np.ones(len(abnormal))]
    scores = np.r_[normal, abnormal]
    result.update(tpr=tp / len(abnormal), precision=tp / (tp + fp) if tp + fp else None,
                  f1=2 * tp / (2 * tp + fp + fn),
                  auroc=float(roc_auc_score(truth, scores)),
                  ap=float(average_precision_score(truth, scores)))
    return result


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def load_external(csv_path: Path, *, root: Path, modality: str, known_ids, known_sources) -> list[dict]:
    """只读类别外清单，排除重复编号、同源样本、重复文件和越界路径。"""
    if modality not in ("image", "audio"):
        raise ValueError("外部样本仅支持 image 或 audio")
    root = Path(root).resolve()
    data = root / "data" / modality
    external = data / "external"
    table = (root / csv_path).resolve()
    if external.resolve() != external or not table.is_relative_to(external):
        raise ValueError(f"类别外清单必须放在 {external}")

    ids = {str(v).strip() for v in known_ids}
    sources = {str(v).strip() for v in known_sources}
    digests = set()
    # 检查所有已知集合，防止只换文件名、来源或编号后重复使用同一份原始数据。
    known = data / "manifest.csv"
    if known.is_file():
        with known.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, strict=True):
                path = (root / row["path"]).resolve()
                if not path.is_relative_to(data / "raw") or not path.is_file():
                    raise ValueError(f"已知清单中的原始文件无效 {row['path']}")
                ids.add(row["sample_id"].strip())
                sources.add(row["source_id"].strip())
                digests.add(_digest(path))

    rows = []
    with table.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != list(EXTERNAL_FIELDS):
            raise ValueError(f"类别外清单表头应为 {','.join(EXTERNAL_FIELDS)}")
        for raw in reader:
            line = f"类别外清单第 {reader.line_num} 行"
            if None in raw or any(not (v or "").strip() for v in raw.values()):
                raise ValueError(f"{line} 有缺失字段或多余列")
            row = {key: value.strip() for key, value in raw.items()}
            if row["sample_id"] in ids or row["source_id"] in sources:
                raise ValueError(f"{line} 的 sample_id 或 source_id 重复")
            relative = Path(row["path"])
            path = (root / relative).resolve()
            if (relative.anchor or ".." in relative.parts or "\\" in row["path"]
                    or not path.is_relative_to(external) or not path.is_file() or path == table):
                raise ValueError(f"{line} 的 path 应为指向 {external} 下文件的项目相对路径")
            digest = _digest(path)
            if digest in digests:
                raise ValueError(f"{line} 文件内容重复")
            ids.add(row["sample_id"])
            sources.add(row["source_id"])
            digests.add(digest)
            rows.append(row)
    return rows
