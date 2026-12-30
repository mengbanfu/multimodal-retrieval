# Multimodal Retrieval

面向图像和音频的本地检索工具，基于 NumPy、scikit-learn 和 Streamlit。图像和音频各自建立索引，在同一模态内按余弦相似度或欧氏距离查找近邻。

检索引擎可以直接处理特征向量，支持 KNN、SVM、随机森林分类和 Isolation Forest 异常检测。当前预览页支持 JPEG、PNG 和 WAV 的预览与属性读取。两个媒体模块的特征提取、可视化和扰动处理仍在开发中。

## 快速开始

使用 Windows x64 和 Python 3.11。在仓库根目录打开 PowerShell，首次启动前运行安装脚本。

```powershell
.\setup.cmd
.\preview.cmd
```

预览页只监听本机。要单独运行检索引擎，可在 PowerShell 中使用 scikit-learn 自带的手写数字样本，无需下载数据集。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m tools fit digits --out artifacts/models/digits
& $py -m tools infer artifacts/models/digits --sample digit_283 --metric euclidean
```

返回的 JSON 包含预测类别 `label`、近邻列表 `hits`、异常分数 `anomaly_score` 和二维投影 `pca`。训练命令保留已有模型，再次训练时请指定新的输出目录。

## 使用自己的特征

`Baseline.fit` 接收形状为 `(样本数, 特征维数)` 的矩阵、类别和唯一编号。查询时传入同维度的向量，模型会复用训练集的标准化参数。

```python
from core.baseline import Baseline

vectors = [[0.8, 0.1], [0.7, 0.2], [0.1, 0.9], [0.2, 0.8]]
labels = ["cat", "cat", "dog", "dog"]
index = Baseline().fit(vectors, labels, ["a", "b", "c", "d"])

result = index.query([0.75, 0.08], metric="euclidean", k=2)
print(result.label, [key for key, distance in result.hits])  # cat ['a', 'b']
```

## 开发

[图像接口](docs/image.md) · [音频接口](docs/audio.md) · [数据格式与导入](data/README.md) · [模型与评估](docs/models.md)

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

欢迎向 `main` 提交 Pull Request。请在 PR 中简述改动和测试结果。原始媒体、训练模型和本地配置请保留在本机。
