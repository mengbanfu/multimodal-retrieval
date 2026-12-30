"""组长算法入口。每个模态、每种特征配置分别建立一个模型。"""
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from core.classification import make_classifier
from core.retrieval import retrieve
from shared.spec import SEED


@dataclass(frozen=True)
class Result:
    label: str
    hits: list[tuple[str, float]]  # 已按最相似优先排序。数值由 metric 决定


class Baseline:
    def __init__(self, algorithm="knn", *, neighbors=3, c=1.0, trees=100, seed=SEED):
        self.algorithm = algorithm
        self.params = dict(neighbors=neighbors, c=c, trees=trees, seed=seed)

    def fit(self, x, labels, ids):
        """每行是一张图或一段录音，每列是一项特征。只传训练集。"""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("训练矩阵应为非空、有限的 N × D")
        ids = np.asarray(ids, dtype=str)
        labels = np.asarray(labels)
        if ids.shape != (len(x),) or labels.shape != (len(x),) or len(set(ids)) != len(x):
            raise ValueError("编号需唯一，且标签、编号和向量须一一对应")
        model = make_classifier(self.algorithm, **self.params)
        if self.algorithm == "knn" and model.n_neighbors > len(x):
            raise ValueError("参与投票的邻居数不能超过训练样本数")

        # 每一列在训练集上计算均值和标准差。预测时复用这把尺子。
        scaler = StandardScaler().fit(x)
        train = scaler.transform(x)
        model.fit(train, labels)
        self.scaler, self.train, self.model = scaler, train, model
        self.ids, self.labels = ids.copy(), labels.copy()
        return self

    def transform(self, x):
        """批量输入 N × D。这里不能重新 fit，否则验证样本会改变坐标系。"""
        if not hasattr(self, "scaler"):
            raise RuntimeError("请先用训练集调用 fit")
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or not len(x) or x.shape[1] != self.train.shape[1] or not np.isfinite(x).all():
            raise ValueError(f"输入应为有限矩阵 N × {self.train.shape[1]}")
        return self.scaler.transform(x)

    def predict(self, x):
        z = self.transform(x)
        return self.model.predict(z)

    def query(self, vector, *, sample_id=None, k=3, metric="cosine"):
        """单样本同时分类和检索。k 仅控制检索条数，sample_id 仅从检索库排除自身。"""
        x = np.asarray(vector, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("query 只接收一维向量，批量分类请用 predict")
        z = self.transform(x[None, :])
        label = self.model.predict(z)[0]
        hits = retrieve(self.train, self.ids, z[0], metric=metric, k=k, sample_id=sample_id)
        return Result(str(label), hits)
