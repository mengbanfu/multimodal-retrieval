"""分类、检索、异常检测和 PCA 共用训练数据与预处理参数。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from core.anomaly import AnomalyDetector
from core.baseline import Baseline
from core.classification import ALGORITHMS
from core.evaluation import check_splits
from core.retrieval import retrieve
from shared.spec import DIMS, LABELS, SEED

DIGIT_DIMS = {"row": 8, "col": 8, "profile": 16, "all": 64}
SIZES = {**DIMS, "digits": DIGIT_DIMS}


def train_models(train, *, neighbors=3, c=1.0, trees=100):
    return {name: Baseline(name, neighbors=neighbors, c=c, trees=trees).fit(
        train.x, train.y, train.ids) for name in ALGORITHMS}


@dataclass
class Engine:
    source: str
    feature: str
    models: dict
    detector: AnomalyDetector
    pca: PCA
    val_ids: list
    config: dict
    paths: dict
    provenance: dict

    @property
    def base(self):
        return self.models["knn"]

    @classmethod
    def fit(cls, source, feature, train, val, *, neighbors=3, c=1.0, trees=100,
            quantile=0.95, paths=None, provenance=None):
        """先按训练集建模，再用正常验证集定阈值。这里没有 test 参数。"""
        check_splits(train, val)
        if train.x.shape[1] != SIZES.get(source, {}).get(feature):
            raise ValueError("数据来源、特征配置与输入维度不一致")
        classes = set("01234" if source == "digits" else LABELS)
        if set(train.y) != classes:
            raise ValueError("类别与数据源约定不一致")
        if not 0 < quantile < 1:
            raise ValueError("异常分位数需在 0 和 1 之间")
        config = dict(neighbors=neighbors, c=c, trees=trees)
        models = train_models(train, **config)
        base = models["knn"]
        detector = AnomalyDetector(seed=SEED).fit(base.train)
        detector.calibrate(base.transform(val.x), quantile=quantile)
        # 只做展示。分类、检索与异常评分均保留原维度。
        if not np.any(np.var(base.train, axis=0)):
            raise ValueError("训练特征全部相同，无法解释主成分，请检查特征提取")
        pca = PCA(n_components=2, svd_solver="full").fit(base.train)
        locations = {str(sid): str(paths[sid]) for sid in train.ids} if paths else {}
        return cls(source, feature, models, detector, pca, val.ids.tolist(),
                   {**config, "quantile": quantile}, locations, provenance or {})

    def infer(self, vector, *, algorithm="knn", metric="cosine", k=3, sample_id=None):
        """输入一条原始特征向量。返回可直接转 JSON 的展示数据。"""
        if algorithm not in self.models:
            raise ValueError(f"分类器应从 {ALGORITHMS} 选择")
        x = np.asarray(vector, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("单样本推理只接收一维向量")
        z = self.base.transform(x[None, :])
        clf = self.models[algorithm].model
        label = str(clf.predict(z)[0])
        probs = {str(cls): float(p) for cls, p in zip(clf.classes_, clf.predict_proba(z)[0])}
        matches = retrieve(self.base.train, self.base.ids, z[0], metric=metric, k=k, sample_id=sample_id)
        labels = dict(zip(self.base.ids, self.base.labels))
        hits = [{"id": sid, "label": str(labels[sid]), "value": value, "path": self.paths.get(sid)}
                for sid, value in matches]
        score = float(self.detector.scores(z)[0])
        return {"source": self.source, "feature": self.feature, "algorithm": algorithm,
                "label": label, "probabilities": probs, "probability_label": max(probs, key=probs.get),
                "metric": metric, "hits": hits, "anomaly_score": score,
                "threshold": self.detector.threshold_, "flagged": score > self.detector.threshold_,
                "pca": self.pca.transform(z)[0].tolist()}

    def infer_file(self, path, *, sample_id=None, **options):
        """供后续上传入口使用。来源由模型决定，不混用图像和音频。"""
        from shared.adapter import Adapter
        from core.archive import digest
        if self.source == "digits":
            raise ValueError("digits 模型仅接收数字向量")
        adapter = Adapter(self.source)
        if not adapter.api.READY:
            raise ValueError(f"{self.source} 模块尚未启用")
        path = Path(path)
        # 文件改名后也能从检索库排除完全相同的原样本。分类不做留一法。
        identical = self.provenance.get("train_by_hash", {}).get(digest(path))
        if identical is not None and sample_id not in (None, identical):
            raise ValueError("指定编号与文件内容匹配的训练样本冲突")
        result = self.infer(adapter.features(path, self.feature),
                            sample_id=identical or sample_id, **options)
        result["matched_train_id"] = identical
        return result
