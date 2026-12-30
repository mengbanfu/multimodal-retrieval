"""第二步。用同一份训练数据更换分类方法，参数的含义见组长教程。"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from shared.spec import SEED

ALGORITHMS = ("knn", "svm", "rf")


def make_classifier(algorithm, *, neighbors=3, c=1.0, trees=100, seed=SEED):
    """仅创建分类器。标准化和训练统一放在 Baseline.fit。"""
    if algorithm == "knn":
        if not isinstance(neighbors, int) or isinstance(neighbors, bool) or neighbors < 1:
            raise ValueError("neighbors 必须是正整数")
        # 找欧氏距离最小的 k 个训练样本，每个样本一票。
        return KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean", weights="uniform")
    if algorithm == "svm":
        # RBF 将距离变为相似度。C 控制训练误差的惩罚力度。
        # predict 用原分类决策。图声融合另取 predict_proba 的估计概率。
        return SVC(kernel="rbf", C=c, gamma="scale", probability=True, random_state=seed)
    if algorithm == "rf":
        # 每棵树重抽样，每次分裂随机挑选一部分特征。
        return RandomForestClassifier(n_estimators=trees, max_features="sqrt",
                                      bootstrap=True, random_state=seed, n_jobs=1)
    raise ValueError(f"未知算法 {algorithm}，可用 {ALGORITHMS}")
