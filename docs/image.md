# A 组员 · 图像模块开发说明

把一张图变成能交给分类器的向量。你负责图片来源、颜色、纹理和边缘特征、对应图表、压缩与加噪等变换。把白底、弱纹理、灰度图和拍摄场景的差异记录下来，最后我们一起解释它们怎样影响分类与检索。

**先交一版能跑的代码。** 先读一个文件、完成一种特征，再补其余特征和图表。前端最后三人一起调整。这份分工、数值和接口是组内约定，课程的最终要求仍以选题 PPT 第 8～9 页为准。

## 01　开工只需三步

1. 电脑准备 **Windows 64 位、Python 3.11 x64**（带 pip）。先完整解压，进入同时看得见 `setup.cmd` 和 `image` 文件夹的目录。第一次双击 `setup.cmd`，需联网安装依赖。在这里使用 PowerShell，以下命令都从这里执行。
2. 出现 `[OK] Lab 4 environment is ready.` 后运行下面两行。第一项会生成一个临时样本自测，第二项运行你的测试。IDE 解释器选 `.venv\Scripts\python.exe`，无需激活环境。
3. 双击 `preview.cmd`，上传一个图片文件，核对基础信息。图表、特征和变换会在你实现对应接口后逐项可用。关闭时在终端按 Ctrl+C。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module image --stage info
.\.venv\Scripts\python.exe -m pytest image -q
```

装包失败时，在已联网的终端重跑 `.\setup.cmd`，检查报错中的 Python 版本和包名。若提示找不到模块，先确认你在项目根目录，用上面的解释器和 `-m` 命令。不要直接双击 Python 文件。初始 `READY = False`，这时全量验收会拒绝通过，属于预期行为。

## 02　你只需要维护三个目录

| 位置 | 你来做什么 |
|---|---|
| `image/` | 补完 `api.py` 的公开函数，扩充 `test_local.py`。可增加内部 .py 文件，使用相对导入 |
| `data/image/` | 整理原始数据、填写 `manifest.csv`。扰动副本放到 `artifacts/image/`，不能混进原始库 |
| `handoff/image/` | 填写 `report.md`，附上图表、带参数的实测记录、来源署名及截图 |

组长维护 `shared/`、`tools/`、模型、主程序与依赖。你可以直接看 `shared/spec.py` 查键名与顺序。公用文件不用改，需要加依赖先在群里说。**本阶段不写页面、分类器或数据库。** 你的函数只收本地文件路径，不接收上传控件，不调用 `st.*`、`plt.show()`，也不在导入模块时读完整数据集。

## 03　选样和登记

第一轮每类至少 3 个独立来源，共 15 份。正式目标每类 25 份，共 125 份。两个模态采用完全相同的标签顺序，`cat` 猫、`dog` 狗、`bird` 鸟、`car` 汽车、`rain` 雨。相同编号不表示同一事件，组内不强求图声配对。

先各找 3 张主体清楚的猫、狗、鸟、汽车和雨景图片。可用自摄照片，或从 [Open Images 浏览器](https://storage.googleapis.com/openimages/web/visualizer/index.html) 选有来源记录、允许课程使用的素材。雨景要能看到明显降雨或雨丝，缺图时优先自行补拍。每类还要覆盖不同视角、远近和背景，避免一类全是白底、另一类全是截图。不要把水印、文字标签、边框当作特征线索。

- 原图仅收 JPG、JPEG、PNG，扩展名小写，短边至少 128 px。保留原分辨率，统一缩放留给特征函数。剔除拼图、同图裁切版、连续帧和主体类别冲突的图。
- 文件用 `img_<label>_<三位编号>.jpg` 或对应扩展名。例子有 `img_cat_001.jpg`、`img_car_012.png`。各类可从 001 独立编号。
- 一张原图只保留一个版本。同一视频的截图、同一场景连拍按同一来源处理，选其中一张。`source_id` 用原始图片 ID 或自摄批次编号。公开图片的 `source` 填详情链接和作者，`license` 写具体授权并保留署名要求。

**手工登记按以下步骤做。** 先放文件，如 `data/image/raw/cat/img_cat_001.jpg`。再执行第一行，打开 `data/image/manifest.csv`，补齐来源三列，保存为 UTF-8 CSV，关闭表格后执行第二行。每次加样本可以重新登记，新行暂放 train。已自动导入的文件可直接跑第二行。

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_data image
.\.venv\Scripts\python.exe -m tools.check_data image
```

| 列名 | 应填写的内容 |
|---|---|
| `sample_id / label` | 由文件名、文件夹自动生成，保留英文小写标签 |
| `source_id` | 同一原图、同一录音的唯一编号，整个模态不能重复。禁止给相同素材另编来源 |
| `split / path` | 工具填写，路径相对项目根目录，使用正斜杠 |
| `source / license` | 能找回原素材的记录、署名及许可。自采写具体采集编号和“本人自采，允许课程使用” |

**收齐且去重后只做一次正式划分。** 下列命令按标签分层，随机种子 42。每类 25 份时 train/val/test 各 15/5/5。脚本将初始清单备份为 `manifest.before-split.csv`，不会覆盖原备份。划分后若要换数据，先和组长同步，保持全组实验采用同一份清单。

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_data image --split
.\.venv\Scripts\python.exe -m tools.check_data image --full
```

## 04　四个公开函数

入口统一保留在 `image/api.py`。路径接受 `str` 和 `pathlib.Path`，包括中文和空格。缺文件抛 `FileNotFoundError`，参数不支持或无法解析的输入给出明确异常，禁止用全零向量掩盖读取失败。

```python
inspect_image(path) -> dict
extract_image_features(path, feature_type="all") -> np.ndarray
visualize_image(path) -> dict[str, np.ndarray]
transform_image(src, dst, operation, level, *, seed=42) -> None
```

### 读取信息

`inspect_image` 已提供可运行的起点，返回字典。`width`、`height` 是像素宽高，`channels` 是源通道数，`format` 为 JPEG 或 PNG，`size_bytes` 为文件字节数。试一下灰度图和透明 PNG，确认这里仍反映原始属性。

### 提取特征

特征使用固定预处理。Pillow 读取并按 EXIF 方向转正，带透明通道时在白底合成，转 RGB。统一双线性缩放至 64×64。灰度特征从这张 RGB 图转换成 8 位灰度后再算。

| 参数 | 计算方法 | 输出 |
|---|---|---|
| `color` | 分别统计 R、G、B 在 [0,256) 的 16 个等宽区间，每个通道除以像素总数，按 RGB 顺序连接 | 48 维 |
| `texture` | 8 位灰度上用 `local_binary_pattern`，P=8、R=1、method=uniform。统计编码 0～9 的频率并归一化 | 10 维 |
| `edge` | `skimage.feature.hog`，灰度图，9 个方向，cell 为 16×16 px，每个 block 含 2×2 个 cell，block_norm=L2-Hys，展平 | 324 维 |
| `all` | 依次拼接 color、texture、edge，最后转为 float32 | 382 维 |

**自己先算一遍。** 64×64 图像有 4×4 个 cell，重叠滑动产生 3×3 个 block。每个 block 含 4×9 个数，所以 HOG 长度是 3×3×4×9 = 324。对纯红图，R 通道的最后一格、G 和 B 的第一格都应接近 1。

接口只返回一维 `np.float32` 数组，默认形状 `(382,)`，数值都必须有限。不要附标签、列表、特征名或批次维。`feature_type` 未知时抛 `ValueError`。组长统一在训练集上拟合标准化器，你只负责单个样本内的预处理。

### 生成图表

| 返回键 | 图里应当能看出什么 |
|---|---|
| `color` | 三通道直方图，横轴为强度区间，纵轴为频率，图例标明 R/G/B |
| `texture` | LBP 编码图或颜色映射图，标清是纹理图 |
| `edge` | 与上述 HOG 参数对应的梯度可视化，适当拉伸显示对比度 |

可用 `hog(..., visualize=True)` 同时得到向量和显示图，两者用途不同。相同样本的原图和三张图并排检查，避免输出全黑或颜色通道颠倒。

每一项的值都是 `uint8` 格式的 RGB 图片，形状 `(高, 宽, 3)`。可使用下列方式转换 Matplotlib 图，再放进字典。坐标标签可用英文，避免缺少中文字体。

```python
from matplotlib.figure import Figure
from shared.plots import as_rgb

fig = Figure(figsize=(6, 3), tight_layout=True)
ax = fig.subplots()
# 在 ax 上绘制自己计算的实际数据
rgb = as_rgb(fig)
```

### 生成扰动文件

| operation | level | 输出约定 |
|---|---|---|
| `jpeg` | 90、50、20 | 从原图转 RGB，按 JPEG quality 保存为 .jpg，保持像素尺寸 |
| `resize` | 0.75、0.5、0.25 | 缩放原宽高，四舍五入且至少 1 px，使用 LANCZOS，保存缩小后的 .png |
| `noise` | 5、15、30 | RGB 的 0～255 像素尺度上加零均值高斯噪声，level 是标准差。先转浮点、再裁到 0～255，转 uint8 保存 .png |

例如 192×128 的输入用 0.5 缩放后文件应为 96×64，后续提取特征时再统一成 64×64。每次直接从原图生成，不要先压缩又加噪。

使用 `np.random.default_rng(seed)`。相同文件和参数要可复现。输出到调用者给出的 `dst`，不弹窗，不改源文件，返回 `None`。禁止把扰动版登记成新增独立样本。

## 05　怎么知道已经做对

建议先过 features，再做 visuals 和 transforms。变换检查会读取处理后的文件并再次提取特征。每完成一项就用对应命令检查。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module image --stage features
.\.venv\Scripts\python.exe -m tools.check_module image --stage visuals
.\.venv\Scripts\python.exe -m tools.check_module image --stage transforms
```

用一张边缘明显的汽车图，记录原图和 JPEG 质量 20 时文件大小、HOG 图和特征差异。再用灰度、透明、纯色和损坏文件检查边界。请补一个验证每通道直方图和为 1 的测试，另一个验证相同种子重复加噪结果一致。

先在训练样本上调试。**四项都过后**，在 `image/api.py` 把 `READY` 改为 `True`，再执行全量检查。脚本能检查形状、顺序、部分异常和变换输出，不能代替人工查看图表、听看样本和核对算法。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module image
.\.venv\Scripts\python.exe -m pytest image -q
.\.venv\Scripts\python.exe -m tools.check_data image --full
```

## 06　交回什么

- **首次联调**　基础信息检查通过，每类至少 3 份，给组长一条能复现的样本路径。执行 `.\.venv\Scripts\python.exe -m tools.pack image --pilot`，把 `returns/` 下带 pilot 的 ZIP 交给组长。此时可以还没做完全部特征。
- **正式联调**　补完代码、测试、数据、署名和报告小节。至少附一组原始与扰动对照图，记录样本编号、参数、现象、失败原因或尚未解决的问题。跑下方命令，发送新生成的 full 压缩包。发之前核对文件清单和素材使用范围。
- **联合验收**　组长接入分类、检索和异常检测后，我们在同一测试集上跑原样及各档扰动。你核对本模块的结果、补写分析，再一起调整前端、录制演示。不要提前编写识别准确率。

```powershell
.\.venv\Scripts\python.exe -m tools.pack image
```

回传工具只收你的 .py 源码、登记在清单里的原始文件、清单和 `handoff/image/` 中的 Markdown、文本、CSV、图片、PDF、DOCX 或 JSON。请把要展示的图从 artifacts 另存进 handoff。无需发送 .venv、缓存、整个下载库或别人的代码。打包失败时把第一条报错和运行命令一起发给组长。

**验收前自己能回答这几个问题就很好。** 为什么颜色相近的图片可能检索错误？LBP 和 HOG 各捕捉什么？为什么压缩后的尺寸不变，特征却可能改变？
