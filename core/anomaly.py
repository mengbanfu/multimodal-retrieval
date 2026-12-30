"""孤立森林。各批输入均用同一训练集拟合的标准化器转换，形状为 (样本数, 特征数)。"""

import numpy as np
from sklearn.ensemble import IsolationForest


def _matrix(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("请传入非空、数值有限的二维特征矩阵，单个样本用 (1, D)")
    return x


class AnomalyDetector:
    """用正常训练集建树，再用独立的正常验证集定阈值。"""

    def __init__(self, seed=42, n_estimators=100):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed)
        self.threshold_ = None

    def fit(self, x_train):
        train = _matrix(x_train)
        if len(train) < 2:
            raise ValueError("训练孤立森林至少需要两个样本")
        self.threshold_ = None  # 重新建树后，旧阈值不再适用。
        self.model.fit(train)
        return self

    def scores(self, x) -> np.ndarray:
        """每个样本一个分数，越大越异常。这个分数不是概率。"""
        if not hasattr(self.model, "estimators_"):
            raise RuntimeError("请先用正常训练样本调用 fit")
        x = _matrix(x)
        if x.shape[1] != self.model.n_features_in_:
            raise ValueError(f"需要 {self.model.n_features_in_} 维特征，收到 {x.shape[1]} 维")
        # 随机切分中越容易单独隔离的点，路径通常越短。sklearn 原始分数越低越异常。
        return -self.model.score_samples(x)

    def calibrate(self, x_val, *, quantile=0.95) -> float:
        """取正常验证分数的分位数。没有异常真值时，无法据此估计异常检出率。"""
        if not 0 <= quantile <= 1:
            raise ValueError("quantile 应在 0 到 1 之间")
        self.threshold_ = float(np.quantile(self.scores(x_val), quantile))
        return self.threshold_

    def flags(self, x) -> np.ndarray:
        """只有分数严格超过阈值才标为异常，返回一维布尔数组。"""
        if self.threshold_ is None:
            raise RuntimeError("请先用正常验证样本调用 calibrate")
        return self.scores(x) > self.threshold_
