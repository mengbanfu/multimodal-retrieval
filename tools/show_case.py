"""把数字练习的一次 KNN 决策画出来。每次均从训练数据重新计算邻居和距离。"""
import argparse
from pathlib import Path

from matplotlib import font_manager
from matplotlib.figure import Figure
import numpy as np

from core.baseline import Baseline
from shared.spec import ROOT
from tools.study_data import digits_splits


def plot_case(sample="digit_283"):
    train, val, _ = digits_splits()
    if sample not in val.ids:
        raise ValueError(f"请选验证集的编号，可用 {', '.join(val.ids)}")
    idx = list(val.ids).index(sample)
    model = Baseline(neighbors=3).fit(train.x, train.y, train.ids)
    query, truth = val.x[idx], val.y[idx]
    answer = model.query(query, metric="euclidean", k=3)
    positions = [list(train.ids).index(sid) for sid, _ in answer.hits]
    votes = train.y[positions]
    font = font_manager.FontProperties(family=["Microsoft YaHei", "SimHei", "DejaVu Sans"])
    fig = Figure(figsize=(10, 4.45), dpi=150, facecolor="#f7f9fc")

    def text(x, y, s, size=12, color="#192c43", align="left", weight="normal"):
        fig.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                 fontproperties=font, weight=weight)

    text(.045, .897, f"真实标签 {truth}   /   KNN 预测 {answer.label}", 20, weight="bold")
    text(.955, .89, "手写数字练习   ·   标准化后的欧氏距离", 11, "#51657e", "right")
    for col, x in enumerate([.145, .395, .625, .855]):
        is_query = col == 0
        row = None if is_query else positions[col - 1]
        label = truth if is_query else train.y[row]
        values = query if is_query else train.x[row]
        sid = sample if is_query else train.ids[row]
        title = "待分类样本" if is_query else f"第 {col} 近    投 {label}"
        color = "#192c43" if is_query else ("#08665f" if label == truth else "#a63d1e")
        text(x, .735, title, 13, color, "center", "bold")
        ax = fig.add_axes([x - .079, .308, .158, .355])
        ax.imshow(values.reshape(8, 8), cmap="gray", interpolation="nearest", vmin=0, vmax=16)
        ax.set_axis_off()
        text(x, .25, sid, 11, "#526578", "center")
        caption = "查询点" if is_query else f"距离 {answer.hits[col - 1][1]:.3f}"
        text(x, .184, caption, 11, color, "center")
    text(.5, .073, "三票依次为 " + "、".join(votes) + f"    →    最终分类 {answer.label}", 14,
         "#164463", "center", "bold")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="digit_283")
    args = parser.parse_args()
    try:
        chart = plot_case(args.sample)
    except ValueError as exc:
        parser.error(str(exc))
    path = Path(ROOT) / "artifacts" / "study" / f"{args.sample}_knn.png"
    path.parent.mkdir(exist_ok=True, parents=True)
    chart.savefig(path)
    print(path)
