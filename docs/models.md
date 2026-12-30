# 模型与评估

在仓库根目录运行 `python -m tools`。以下命令使用 Windows 本地虚拟环境。

## 训练与查询

```powershell
$py = ".\.venv\Scripts\python.exe"
$model = "artifacts/models/digits"
& $py -m tools fit digits --feature all --out $model
& $py -m tools infer $model --sample digit_283 --algorithm svm --metric cosine --top-k 3
```

如果已经按首页示例训练过模型，可以跳过 `fit`。`digits` 使用 scikit-learn 自带的数字 0 到 4，每类 15 个训练样本、5 个验证样本和 5 个测试样本。输入特征可选全部像素 `all`、行均值 `row`、列均值 `col` 或拼接均值 `profile`。

- `--algorithm` 选择分类器，支持 `knn`、`svm` 和 `rf`。三个模型在一次训练中生成。
- `--metric` 独立控制检索排序。`cosine` 按相似度降序，`euclidean` 按距离升序。`--top-k` 只改变返回条数。
- 异常检测用训练特征拟合 Isolation Forest，默认以验证集异常分数的第 95 百分位确定阈值。PCA 仅用于展示。

模型目录包含 `engine.joblib` 和 `metadata.json`。加载时检查依赖版本、数据来源和文件摘要。请只加载可信的本地模型。

## 批量评估

```powershell
& $py -m tools evaluate $model --out artifacts/eval/digits
& $py -m tools.check_anomalies $model --out artifacts/eval/novelty
```

`evaluate` 默认在验证集上运行。指定 `--test` 可评估测试集。结果目录中的 `results.json` 保存配置、指标和逐条查询结果，`export/` 包含 CSV 和图表。不同运行使用独立的输出目录。

`check_anomalies` 固定已有阈值。对于 `digits` 的 `all` 模型，正常样本取自数字 0 到 4 的测试集，类别外样本取自数字 5 到 9。媒体模型使用单独的[类别外样本清单](external_template.csv)。

## 接入媒体数据

`image` 和 `audio` 需要对应模块实现特征提取并启用 `READY`，同时通过[完整数据检查](../data/README.md)。媒体查询用 `--file` 指定本地路径，训练时按模态独立建模。

[融合评估](../tools/pairs.py) 使用两个分类器的类别概率。每个样本对都需要在[配对表](pairs_template.csv)的 `evidence` 字段记录同一事件的依据。
