"""第一课。用五个教学点手写 KNN 的核心步骤，再和项目模型核对。"""
import argparse

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from core.baseline import Baseline

X = np.array([[1, 30], [3, 20], [0, 10], [2, 40], [4, 50]], dtype=np.float32)
Y = np.array(["cat", "dog", "dog", "cat", "cat"])
IDS = np.array(["A", "B", "C", "D", "E"])
Q = np.array([1, 20], dtype=np.float32)


def manual_knn(train, labels, q, k):
    # q 形状 (2,)，NumPy 会将它分别从训练集的每一行中减去。
    delta = train - q
    distances = np.sqrt(np.sum(delta ** 2, axis=1))
    nearest = np.argsort(distances, kind="stable")[:k]
    classes, counts = np.unique(labels[nearest], return_counts=True)
    winner = classes[np.argmax(counts)]
    return winner, distances, nearest


def run(neighbors=3, top_k=3):
    print("第一课 · 五个虚构样本，两个数值特征。查询点 Q =", Q.tolist())
    print("先猜一下，离 Q 最近的样本是哪一个？")
    model = Baseline(neighbors=neighbors).fit(X, Y, IDS)
    raw, d0, order0 = manual_knn(X, Y, Q, neighbors)
    z = model.transform(Q[None, :])[0]
    scaled, d1, order1 = manual_knn(model.train, Y, z, neighbors)
    print("训练集均值", model.scaler.mean_, "标准差", model.scaler.scale_.round(4))
    print("标准化后的 Q", z.round(4))
    print("编号  类别    原坐标     原始距离   标准化距离")
    for sid, label, x, a, b in zip(IDS, Y, X, d0, d1):
        print(f" {sid}    {label}    ({x[0]:.0f}, {x[1]:2.0f})     {a:7.3f}    {b:7.3f}")
    print("原始空间投票", IDS[order0], Y[order0], "→", raw)
    print("标准化后投票", IDS[order1], Y[order1], "→", scaled)
    before = KNeighborsClassifier(n_neighbors=neighbors).fit(X, Y).predict(Q[None, :])[0]
    answer = model.query(Q, k=top_k)
    if raw != before or scaled != answer.label:
        raise RuntimeError("手算与项目实现不一致，请检查排序和输入")
    print(f"手算和 sklearn 一致。分类使用 {neighbors} 票，检索展示 {top_k} 条。")
    for metric in ("euclidean", "cosine"):
        hits = model.query(Q, k=top_k, metric=metric).hits
        print(metric, [(sid, round(value, 4)) for sid, value in hits])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors", type=int, default=3, choices=(1, 3, 5))
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 6))
    args = parser.parse_args()
    run(args.neighbors, args.top_k)
