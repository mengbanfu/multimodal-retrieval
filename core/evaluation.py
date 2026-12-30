"""共用评估。数据始终按行对齐，保存每条预测便于回查错例。"""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from core.retrieval import retrieve


@dataclass(frozen=True)
class Batch:
    x: np.ndarray
    y: np.ndarray
    ids: np.ndarray

    def __post_init__(self):
        if self.x.ndim != 2 or not self.x.size or not np.isfinite(self.x).all():
            raise ValueError("需要非空且有限的 N × D 特征矩阵")
        n = len(self.x)
        if self.y.shape != (n,) or self.ids.shape != (n,) or len(set(self.ids)) != n:
            raise ValueError("样本、标签和唯一编号必须一一对应")


def check_splits(train, val, test=None):
    """同一份训练集可以搭配不同查询集，不允许同一编号跨集合。"""
    seen = set()
    for batch in (train, val) if test is None else (train, val, test):
        if seen.intersection(batch.ids):
            raise ValueError("不同集合出现了同一个样本编号")
        seen.update(batch.ids)
        if train.x.shape[1] != batch.x.shape[1]:
            raise ValueError("各集合的特征维度必须一致")
        if set(batch.y) != set(train.y):
            raise ValueError("每个集合都应包含相同的已知类别")


def classification_metrics(truth, predicted, classes):
    matrix = confusion_matrix(truth, predicted, labels=classes)
    if matrix.sum() != len(truth):
        raise ValueError("混淆矩阵的类别不完整")
    return {
        "n": len(truth),
        "correct": int(matrix.trace()),
        "accuracy": float(matrix.trace() / len(truth)),
        "macro_f1": float(f1_score(truth, predicted, labels=classes, average="macro", zero_division=0)),
        "classes": list(classes),
        "confusion": matrix.tolist(),
    }


def retrieval_metrics(model, queries, metric, k=3):
    """一个查询产生 k 个候选，相关的定义为与查询真实类别相同。"""
    lookup = dict(zip(model.ids, model.labels))
    hits = []
    first_correct = relevant = 0
    for q, label, sid in zip(model.transform(queries.x), queries.y, queries.ids):
        top = retrieve(model.train, model.ids, q, metric=metric, k=k, sample_id=sid)
        if len(top) < k:
            raise ValueError("候选库过小，无法计算指定的 Precision@k")
        matches = [lookup[item_id] == label for item_id, _ in top]
        first_correct += int(matches[0])
        relevant += int(sum(matches))
        hits.append(top)
    n = len(hits)
    return {"n": n, "k": k, "first_correct": first_correct, "top1": first_correct / n,
            "relevant": relevant, "precision_at_k": relevant / (n * k)}, hits
