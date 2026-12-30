# B 组员 · 音频模块开发说明

把一段声音变成能交给分类器的向量。你负责录音来源、时域和频域特征、MFCC、可视化、降采样与加噪。保留原始采样率，检查预处理和噪声怎样改变波形与频谱，最后我们一起解释分类与检索的变化。

**先交一版能跑的代码。** 先读一个文件、完成一种特征，再补其余特征和图表。前端最后三人一起调整。这份分工、数值和接口是组内约定，课程的最终要求仍以选题 PPT 第 8～9 页为准。

## 01　开工只需三步

1. 电脑准备 **Windows 64 位、Python 3.11 x64**（带 pip）。先完整解压，进入同时看得见 `setup.cmd` 和 `audio` 文件夹的目录。第一次双击 `setup.cmd`，需联网安装依赖。在这里使用 PowerShell，以下命令都从这里执行。
2. 出现 `[OK] Lab 4 environment is ready.` 后运行下面两行。第一项会生成一个临时样本自测，第二项运行你的测试。IDE 解释器选 `.venv\Scripts\python.exe`，无需激活环境。
3. 双击 `preview.cmd`，上传一个录音文件，核对基础信息。图表、特征和变换会在你实现对应接口后逐项可用。关闭时在终端按 Ctrl+C。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module audio --stage info
.\.venv\Scripts\python.exe -m pytest audio -q
```

装包失败时，在已联网的终端重跑 `.\setup.cmd`，检查报错中的 Python 版本和包名。若提示找不到模块，先确认你在项目根目录，用上面的解释器和 `-m` 命令。不要直接双击 Python 文件。初始 `READY = False`，这时全量验收会拒绝通过，属于预期行为。

## 02　你只需要维护三个目录

| 位置 | 你来做什么 |
|---|---|
| `audio/` | 补完 `api.py` 的公开函数，扩充 `test_local.py`。可增加内部 .py 文件，使用相对导入 |
| `data/audio/` | 整理原始数据、填写 `manifest.csv`。扰动副本放到 `artifacts/audio/`，不能混进原始库 |
| `handoff/audio/` | 填写 `report.md`，附上图表、带参数的实测记录、来源署名及截图 |

组长维护 `shared/`、`tools/`、模型、主程序与依赖。你可以直接看 `shared/spec.py` 查键名与顺序。公用文件不用改，需要加依赖先在群里说。**本阶段不写页面、分类器或数据库。** 你的函数只收本地文件路径，不接收上传控件，不调用 `st.*`、`plt.show()`，也不在导入模块时读完整数据集。

## 03　选样和登记

第一轮每类至少 3 个独立来源，共 15 份。正式目标每类 25 份，共 125 份。两个模态采用完全相同的标签顺序，`cat` 猫、`dog` 狗、`bird` 鸟、`car` 汽车、`rain` 雨。相同编号不表示同一事件，组内不强求图声配对。

五类声音依次选猫叫、狗叫、鸟鸣、汽车喇叭和下雨声。汽车统一用喇叭声，避免混入发动机或一般道路背景。原始文件为可正常解码的 WAV，采样率至少 16 kHz，时长 1～10 秒，尽量使用 5 秒。剔除严重削波、听不见目标声、有明显人声或混杂多个目标的文件。相同长录音切出的片段保留一个。

**推荐路径 · 本机已有或自行下载 ESC-50。** 从 [ESC-50 官方仓库](https://github.com/karolpiczak/ESC-50#download) 下载并完整解压，找到同时包含 `audio`、`meta`、`LICENSE` 的文件夹。保留数据来源和 [原始署名](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE)。下面的导入工具只读这个本机文件夹，要求开发包里的音频清单和原始目录仍为空。把示例路径换成你的实际路径。

```powershell
.\.venv\Scripts\python.exe -m tools.select_esc50 "D:\Datasets\ESC-50-master"
```

工具选取 `cat / dog / chirping_birds / car_horn / rain`，转换为五个组内标签，按 [原始清单](https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv) 的 `src_file` 去重，复制每类 25 个文件，填写清单并保留 LICENSE。已导入就直接抽听、核对和检查，跳过手工登记。使用的是课程自选子集及组内划分，报告写明该点和 Piczak 的 [数据集论文](https://doi.org/10.1145/2733373.2806390)，不和官方五折成绩直接比较。若文件不合格，另选同类未用来源替换，同时更新清单。

**手工路径 · 自录或另有授权素材。** 直接放入各类文件夹，按 `aud_<label>_<三位编号>.wav` 命名。`source_id` 用原录音编号，`source` 填作者及原文件链接或自录记录，`license` 填真实授权。两条路径选一条。

**手工登记按以下步骤做。** 先放文件，如 `data/audio/raw/cat/aud_cat_001.wav`。再执行第一行，打开 `data/audio/manifest.csv`，补齐来源三列，保存为 UTF-8 CSV，关闭表格后执行第二行。每次加样本可以重新登记，新行暂放 train。已自动导入的文件可直接跑第二行。

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_data audio
.\.venv\Scripts\python.exe -m tools.check_data audio
```

| 列名 | 应填写的内容 |
|---|---|
| `sample_id / label` | 由文件名、文件夹自动生成，保留英文小写标签 |
| `source_id` | 同一原图、同一录音的唯一编号，整个模态不能重复。禁止给相同素材另编来源 |
| `split / path` | 工具填写，路径相对项目根目录，使用正斜杠 |
| `source / license` | 能找回原素材的记录、署名及许可。自采写具体采集编号和“本人自采，允许课程使用” |

**收齐且去重后只做一次正式划分。** 下列命令按标签分层，随机种子 42。每类 25 份时 train/val/test 各 15/5/5。脚本将初始清单备份为 `manifest.before-split.csv`，不会覆盖原备份。划分后若要换数据，先和组长同步，保持全组实验采用同一份清单。

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_data audio --split
.\.venv\Scripts\python.exe -m tools.check_data audio --full
```

## 04　四个公开函数

入口统一保留在 `audio/api.py`。路径接受 `str` 和 `pathlib.Path`，包括中文和空格。缺文件抛 `FileNotFoundError`，参数不支持或无法解析的输入给出明确异常，禁止用全零向量掩盖读取失败。

```python
inspect_audio(path) -> dict
extract_audio_features(path, feature_type="all") -> np.ndarray
visualize_audio(path) -> dict[str, np.ndarray]
transform_audio(src, dst, operation, level, *, seed=42) -> None
```

### 读取信息

`inspect_audio` 已提供可运行的起点，返回字典。`sample_rate` 是原始采样率 Hz，`channels` 是原声道数，`duration_s` 是样本帧数除以采样率得到的秒数，`format` 是 WAV 格式，`size_bytes` 为字节数。双声道不能把时长算成两倍。

### 提取特征

读取 WAV 为 float32，先对声道求平均，用带抗混叠的重采样统一到 16000 Hz。保留整个有效时段，无须裁切成固定长度。特征通过逐帧统计得到固定维度，不做逐文件峰值归一化。每帧 512 点，步长 160 点，center=False，频域用 Hann 窗。极短的输入可补零到一帧。分析降采样实验时，先在目标采样率保存文件，再按同一流程读入。

| 参数 | 计算方法与顺序 | 输出 |
|---|---|---|
| `time` | 帧内均方能量 E = mean(x²) 和过零率 Z。顺序为 E 均值、E 标准差、Z 均值、Z 标准差 | 4 维 |
| `spectrum` | 按频谱质心、带宽、85% 滚降频率的顺序，每项依次取帧均值和标准差，单位 Hz | 6 维 |
| `mfcc` | 40 个 Mel 滤波器，13 个 MFCC，含第 0 阶。先放 13 个均值，再放 13 个标准差 | 26 维 |
| `all` | 依次拼接 time、spectrum、mfcc，最后转为 float32 | 36 维 |

**自己先算一遍。** 两秒单声道 16 kHz 共 32000 点，按设置得到 1 + floor((32000−512) / 160) = 197 帧。MFCC 矩阵为 13×197，沿时间轴求均值和总体标准差（ddof=0），得到 26 个数。其他时长仍输出 26 个数。静音需要防止除零和 log(0)。

接口只返回一维 `np.float32` 数组，默认形状 `(36,)`，数值都必须有限。不要附标签、列表、特征名或批次维。`feature_type` 未知时抛 `ValueError`。组长统一在训练集上拟合标准化器，你只负责单个样本内的预处理。

### 生成图表

| 返回键 | 图里应当能看出什么 |
|---|---|
| `waveform` | 波形，时间用秒，纵轴为振幅 |
| `spectrum` | FFT 单边幅度谱，频率用 Hz。也可在同图加一幅时频图 |
| `mfcc` | MFCC 热力图，横轴为时间，纵轴为系数编号 |
| `energy` | 短时均方能量曲线 |
| `zcr` | 过零率曲线 |

生成图时注明分析采样率。检查一个 440 Hz 的测试正弦波，频谱主峰应当在 440 Hz 附近。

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
| `resample` | 8000、4000 | 抗混叠重采样，写出真正 8 kHz 或 4 kHz 的 WAV，时长基本不变 |
| `noise` | 20、10、0 | 参数是信噪比 SNR，单位 dB。在原采样率下加白噪声后写 WAV |

两个操作先转单声道。从原音频重新生成每一档。可用浮点 WAV 保存实验输出，避免裁剪使目标 SNR 失真。将随机噪声缩放为 `噪声 RMS = 信号 RMS × 10^(-SNR/20)`，静音时保留静音并说明。不要仅改 WAV 文件头。4 kHz 或 8 kHz 文件用于实验，不能作为原始样本登记。

使用 `np.random.default_rng(seed)`。相同文件和参数要可复现。输出到调用者给出的 `dst`，不弹窗，不改源文件，返回 `None`。禁止把扰动版登记成新增独立样本。

## 05　怎么知道已经做对

建议先过 features，再做 visuals 和 transforms。变换检查会读取处理后的文件并再次提取特征。每完成一项就用对应命令检查。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module audio --stage features
.\.venv\Scripts\python.exe -m tools.check_module audio --stage visuals
.\.venv\Scripts\python.exe -m tools.check_module audio --stage transforms
```

用同一段鸟鸣对照原始和 4 kHz 的实际采样率、时长及高频变化。试一份双声道、一份静音和一份损坏文件。请补一个验证不同长度都返回 36 维且数值有限的测试，以及一个验证降采样后时长误差小于 0.01 秒的测试。

先在训练样本上调试。**四项都过后**，在 `audio/api.py` 把 `READY` 改为 `True`，再执行全量检查。脚本能检查形状、顺序、部分异常和变换输出，不能代替人工查看图表、听看样本和核对算法。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module audio
.\.venv\Scripts\python.exe -m pytest audio -q
.\.venv\Scripts\python.exe -m tools.check_data audio --full
```

## 06　交回什么

- **首次联调**　基础信息检查通过，每类至少 3 份，给组长一条能复现的样本路径。执行 `.\.venv\Scripts\python.exe -m tools.pack audio --pilot`，把 `returns/` 下带 pilot 的 ZIP 交给组长。此时可以还没做完全部特征。
- **正式联调**　补完代码、测试、数据、署名和报告小节。至少附一组原始与扰动对照图，记录样本编号、参数、现象、失败原因或尚未解决的问题。跑下方命令，发送新生成的 full 压缩包。发之前核对文件清单和素材使用范围。
- **联合验收**　组长接入分类、检索和异常检测后，我们在同一测试集上跑原样及各档扰动。你核对本模块的结果、补写分析，再一起调整前端、录制演示。不要提前编写识别准确率。

```powershell
.\.venv\Scripts\python.exe -m tools.pack audio
```

回传工具只收你的 .py 源码、登记在清单里的原始文件、清单和 `handoff/audio/` 中的 Markdown、文本、CSV、图片、PDF、DOCX 或 JSON。请把要展示的图从 artifacts 另存进 handoff。无需发送 .venv、缓存、整个下载库或别人的代码。打包失败时把第一条报错和运行命令一起发给组长。

**验收前自己能回答这几个问题就很好。** 为什么降采样后再转回 16 kHz 不能恢复丢失的高频？MFCC 为什么要按时间汇总？SNR 越小，噪声为什么越明显？
