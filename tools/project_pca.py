"""用模型中已拟合的两条主轴投影。新样本只做 transform。"""
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from shared.spec import LABELS, NAMES


def projection(engine, queries, split):
    train = engine.base
    ratio = engine.pca.explained_variance_ratio_.astype(float).tolist()
    rows = []
    for name, vectors, ids, labels in [("train", train.train, train.ids, train.labels),
                                      (split, train.transform(queries.x), queries.ids, queries.y)]:
        points = engine.pca.transform(vectors)
        for sid, label, (x, y) in zip(ids, labels, points):
            rows.append(dict(sample_id=str(sid), split=name, label=str(label),
                             pc1=float(x), pc2=float(y)))
    return {"explained_variance_ratio": ratio, "points": rows}


def save_projection(data, source, feature, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows = data["points"]
    ratio = data["explained_variance_ratio"]
    with (out / "pca.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    palette = ("#00629b", "#c65508", "#00836c", "#7951a5", "#a73162")
    classes = list("01234") if source == "digits" else LABELS
    name = {"digits": "手写数字练习", "image": "图像", "audio": "音频"}[source]
    split = rows[-1]["split"]
    split_name = "验证集" if split == "val" else "测试集"
    n = sum(r["split"] == "train" for r in rows)
    with mpl.rc_context({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11}):
        fig = Figure(figsize=(9.8, 6.1), dpi=180)
        ax = fig.add_axes([.105, .135, .69, .687])
        fig.text(.065, .922, f"{name}  /  {feature}     前两个主成分", fontsize=17,
                 weight="bold", color="#162c44")
        fig.text(.065, .865, f"训练集 {n} 份拟合主轴，{split_name} {len(rows)-n} 份仅投影。"
                 f"两轴共解释 {sum(ratio):.1%} 的训练集方差。", color="#425771")
        ax.set_axisbelow(True)
        ax.grid(color="#e1e8ee", linewidth=.75)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#afbdca")
        handles = []
        for label, color, marker in zip(classes, palette, ("o", "s", "^", "D", "P")):
            for part in ("train", split):
                xy = np.array([[r["pc1"], r["pc2"]] for r in rows
                               if r["split"] == part and r["label"] == label])
                if len(xy):
                    ax.scatter(*xy.T, s=50 if part == "train" else 80, marker=marker,
                               facecolors="none" if part == "train" else color, edgecolors=color,
                               linewidths=1.25, zorder=3 if part == "train" else 4)
            handles.append(Line2D([], [], marker=marker, color=color, linestyle="none",
                                  markersize=8, label=NAMES.get(label, label)))
        ax.set(xlabel=f"PC1  ({ratio[0]:.1%})", ylabel=f"PC2  ({ratio[1]:.1%})")
        ax.margins(.09)
        legend = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.025, .98),
                           title="真实类别", frameon=False, labelspacing=.9)
        ax.add_artist(legend)
        ax.legend(handles=[Line2D([], [], marker="o", color="#30465b", linestyle="none",
                                  markerfacecolor=fill, markersize=8, label=key)
                           for fill, key in (("none", "训练集"), ("#30465b", split_name))],
                  loc="upper left", bbox_to_anchor=(1.025, .33), title="数据划分", frameon=False)
        fig.savefig(out / "pca.png")
