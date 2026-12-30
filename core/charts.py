"""由 study 的汇总结果绘制课程静态图，全部特征共用同一组样本。"""
from collections import defaultdict

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from shared.spec import NAMES


SOURCES = {"digits": "手写数字（教学）", "image": "图像", "audio": "音频"}
FEATURES = {"row": "行均值", "col": "列均值", "profile": "行列均值",
            "color": "颜色", "texture": "纹理", "edge": "边缘", "time": "时域",
            "spectrum": "频谱", "mfcc": "MFCC", "all": "全部特征"}
METHODS = {"knn": "KNN", "svm": "SVM", "rf": "随机森林", "cosine": "余弦相似度", "euclidean": "欧氏距离"}
COLORS = ["#226699", "#AE4B20", "#087565"]
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
         "figure.constrained_layout.h_pad": .12, "figure.constrained_layout.w_pad": .13,
         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#8A9FAE", "text.color": "#182E40", "axes.labelcolor": "#182E40",
         "xtick.color": "#374E63", "ytick.color": "#374E63"}


def _title(r, topic, features=False):
    split = {"val": "验证集", "test": "测试集"}[r["split"]]
    n = len(r["results"]["clean"]["queries"])
    feature = "" if features else f" · {FEATURES.get(r['feature'], r['feature'])}"
    return f"{topic}     |     {SOURCES[r['source']]}{feature} · {split} n={n}"


def _bars(r, folder, retrieval=False):
    name = "retrieval" if retrieval else "classification"
    data = r["results"]["clean"].get(name)
    if not data:
        return
    if retrieval:
        k = next(iter(data.values()))["k"]
        fields = [("top1", "首项同类率"), ("precision_at_k", f"Precision@{k}")]
    else:
        fields = [("accuracy", "准确率"), ("macro_f1", "Macro-F1")]
    fig = Figure(figsize=(9.6, 3.9), layout="constrained")
    fig.suptitle(_title(r, "检索方法对比" if retrieval else "分类器对比"), fontsize=14)
    for ax, (key, label) in zip(fig.subplots(1, 2), fields):
        bars = ax.barh([METHODS[m] for m in data], [d[key] for d in data.values()],
                       color=COLORS[:len(data)], height=.54)
        ax.set(title=label, xlim=(0, 1.19), xticks=np.arange(0, 1.01, .25))
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.22)
        ax.bar_label(bars, fmt="%.3f" if key == "macro_f1" else "{:.1%}", padding=5)
        if key != "macro_f1":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.savefig(folder / f"{name}.png", dpi=180)


def _heatmap(ax, matrix, columns, rows, limit, fmt):
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=limit, interpolation="nearest")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, format(value, fmt), ha="center", va="center",
                color="white" if value / limit >= .65 else "#102E45")
    return image


def _confusion(r, folder):
    data = r["results"]["clean"]["classification"]
    fig = Figure(figsize=(11.5, 4.3), layout="constrained")
    fig.suptitle(_title(r, "原始样本混淆矩阵"), fontsize=14)
    axes = fig.subplots(1, len(data), squeeze=False)[0]
    limit = max(np.max(d["confusion"]) for d in data.values())
    for ax, (method, values) in zip(axes, data.items()):
        classes = [NAMES.get(c, c) for c in values["classes"]]
        image = _heatmap(ax, values["confusion"], classes, classes, limit, "d")
        ax.set(title=METHODS[method], ylabel="真实类别", xlabel="预测类别")
    bar = fig.colorbar(image, ax=axes, label="样本数", shrink=.72)
    bar.locator = mpl.ticker.MaxNLocator(integer=True)
    bar.update_ticks()
    fig.savefig(folder / "confusion.png", dpi=180)


def _robustness(r, folder):
    # 横轴是独立的实验档位；清洁样本没有 JPEG quality 或有限 SNR，保留为单独参照。
    groups = defaultdict(list)
    for condition in r["results"]:
        if condition != "clean":
            operation, value = condition.rsplit("_", 1)
            groups[operation].append((condition, value))
    axes_names = {"pixel_noise": "噪声标准差（像素范围 0–16）", "jpeg": "JPEG 质量参数",
                  "resize": "宽和高的缩放比例", "resample": "采样率（Hz）",
                  "noise": "信噪比（dB）" if r["source"] == "audio" else "噪声标准差（像素范围 0–255）"}
    for op, cases in groups.items():
        conditions, levels = zip(*([("clean", "原样")] + cases))
        fig = Figure(figsize=(8.2, 4.7), layout="constrained")
        fig.suptitle(_title(r, "各档处理下的分类准确率"), fontsize=14)
        ax = fig.subplots()
        for i, name in enumerate(r["results"]["clean"]["classification"]):
            scores = [r["results"][c]["classification"][name]["accuracy"] for c in conditions]
            ax.plot(levels, scores, label=METHODS[name], color=COLORS[i], linewidth=2,
                    marker=["o", "^", "s"][i], linestyle=["-", "--", ":"][i], markersize=7)
        ax.set(ylim=(0, 1.05), ylabel="准确率", xlabel=axes_names[op] + "  ·  各档等距排列")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.26)
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
        fig.savefig(folder / f"robustness_{op}.png", dpi=180)


def draw_reports(reports, out):
    with mpl.rc_context(STYLE):
        for report in reports:
            folder = out / report["feature"]
            folder.mkdir()
            _bars(report, folder)
            _bars(report, folder, retrieval=True)
            _confusion(report, folder)
            _robustness(report, folder)
        if len(reports) > 1:
            fig = Figure(figsize=(8.9, 5), layout="constrained")
            fig.suptitle(_title(reports[0], "原始样本特征对比", features=True), fontsize=14)
            names = [FEATURES.get(r["feature"], r["feature"]) for r in reports]
            rows = [r["results"]["clean"]["classification"] for r in reports]
            methods = list(rows[0])
            for ax, key, title in zip(fig.subplots(1, 2), ["accuracy", "macro_f1"], ["准确率", "Macro-F1"]):
                matrix = [[d[m][key] for m in methods] for d in rows]
                _heatmap(ax, matrix, [METHODS[m] for m in methods], names, 1, ".3f")
                ax.set_title(title)
            fig.savefig(out / "features.png", dpi=180)
