"""第二课。只取 2 和 3 单独建一台二分类 SVM，手算一个决策分数并和库实现核对。"""
import argparse

import numpy as np

from core.baseline import Baseline
from tools.study_data import digits_splits


def walkthrough(sample="digit_283", c=1.0):
    train, val, _ = digits_splits()
    mask = np.isin(train.y, ["2", "3"])
    model = Baseline("svm", c=c).fit(train.x[mask], train.y[mask], train.ids[mask])
    if sample not in val.ids or val.y[list(val.ids).index(sample)] not in {"2", "3"}:
        choices = val.ids[np.isin(val.y, ["2", "3"])]
        raise ValueError(f"请选择数字 2 或 3 的验证样本，候选为 {choices.tolist()}")
    i = list(val.ids).index(sample)
    z = model.transform(val.x[i:i+1])[0].astype(float)
    svm = model.model

    # 1. 与所有支持向量分别求平方距离。shape 从 (支持向量数, 64) 变成 (支持向量数,)。
    d2 = np.sum((svm.support_vectors_ - z) ** 2, axis=1)
    # 2. 本项目 gamma='scale'，训练矩阵已按训练列标准化。方差取整个标准化矩阵。
    gamma = 1 / (model.train.shape[1] * model.train.astype(float).var())
    similarities = np.exp(-gamma * d2)
    # 3. dual_coef_ 已把标签符号算在内，不能再乘一次 y。
    terms = svm.dual_coef_[0] * similarities
    bias = float(svm.intercept_[0])
    score = float(terms.sum() + bias)

    # 4. 只在这个二分类任务中使用正负号选标签，五分类不能套用此规则。
    predicted = svm.classes_[int(score >= 0)]
    reference = float(svm.decision_function(z[None, :])[0])
    np.testing.assert_allclose(score, reference, atol=1e-8)
    if predicted != svm.predict(z[None, :])[0]:
        raise RuntimeError("手算标签与库的结果不一致")

    print(f"教学子任务 · 2 对 3 · C={c:g} · 训练 {len(model.train)} 个 · 支持向量 {len(terms)} 个")
    print(f"样本 {sample}，真实标签 {val.y[i]}，gamma={gamma:.6f}")
    print("按贡献绝对值展示前 3 项。最后求和使用全部支持向量。")
    for j in np.argsort(-np.abs(terms))[:3]:
        sid = model.ids[svm.support_[j]]
        print(f"{sid:12} d²={d2[j]:.4f}  核值={similarities[j]:.5f}  "
              f"带符号权重={svm.dual_coef_[0, j]:+.5f}  贡献={terms[j]:+.5f}")
    print(f"贡献和 {terms.sum():+.6f}，偏置 {bias:+.6f}，决策分数 {score:+.6f}")
    print(f"对照 sklearn {reference:+.6f}，预测 {predicted}。分数不是概率。")
    return score, str(predicted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="digit_283")
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args()
    try:
        walkthrough(args.sample, args.c)
    except ValueError as exc:
        parser.error(str(exc))
