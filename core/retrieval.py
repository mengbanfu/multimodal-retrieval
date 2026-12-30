"""在同一个模态内检索。库向量和查询向量要用同一个训练集标准化器处理。"""
import numpy as np


def retrieve(train, ids, query, *, metric="cosine", k=3, sample_id=None) -> list[tuple[str, float]]:
    """返回前 k 个 (编号, 原始分值)。余弦越大越相近，欧氏距离越小越相近。"""
    # 一行对应一个样本。N 个候选，每个有 D 个特征，查询只有一个样本。
    x = np.asarray(train, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64)
    ids = np.asarray(ids, dtype=object)
    if x.ndim != 2 or not x.size or q.shape != (x.shape[1],):
        raise ValueError("检索库应为非空 (N, D) 矩阵，查询应为同维度的 (D,) 向量")
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("特征中不能含 NaN 或 Inf")
    if ids.shape != (len(x),) or not all(isinstance(s, str) and s.strip() for s in ids):
        raise ValueError("每行特征要对应一个非空字符串编号")
    if len(set(ids)) != len(ids):
        raise ValueError("样本编号不能重复")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k 必须是正整数")

    if metric == "cosine":
        # x @ q 一次得到 N 个内积。分母为 0 时约定相似度为 0。
        denominator = np.linalg.norm(x, axis=1) * np.linalg.norm(q)
        scores = np.divide(x @ q, denominator, out=np.zeros(len(x)), where=denominator > 0)
        scores = np.clip(scores, -1.0, 1.0)
        order = np.argsort(-scores, kind="stable")
    elif metric == "euclidean":
        # 每一行都减去 q，沿特征轴计算差向量的长度。
        scores = np.linalg.norm(x - q, axis=1)
        order = np.argsort(scores, kind="stable")
    else:
        raise ValueError("metric 只能是 cosine 或 euclidean")

    # 先排除查询本身再取前 k 个。同分时保留原始行序。
    if sample_id is not None:
        order = order[ids[order] != sample_id]
    return [(str(ids[i]), float(scores[i])) for i in order[:k]]
