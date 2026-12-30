# 人工智能原理 · 实验四

**多模态智能内容理解与检索系统**

**A 组员**　[图像模块任务书](docs/image.md)　·　**B 组员**　[音频模块任务书](docs/audio.md)　·　**组长**　[后端操作](docs/组长后端操作.md)　·　[算法练习](docs/组长五步教程.md)

## 组员如何提交 PR

先 [Fork 到自己的 GitHub 账号](https://github.com/mengbanfu/ai-lab4-multimodal/fork)，保留仓库名。安装 Git 和 64 位 Python 3.11 后，打开 PowerShell。A 用 `image`，B 把下面的 `image` 改为 `audio`。

```powershell
$account = Read-Host "输入自己的 GitHub 用户名"
git clone "https://github.com/$account/ai-lab4-multimodal.git"
Set-Location ai-lab4-multimodal
$module = "image"
git switch -c "feat/$module"
.\setup.cmd
```

已经在开发包里写了代码的同学，把自己改过的文件复制到新仓库的同名位置。只迁移下方分工表中自己负责的三个目录，保留仓库里的公共代码。**仓库公开可见**，请检查清单、报告和截图中有无个人信息。原始素材、模型、ZIP 及不便公开的材料按任务书在组内另行交接。

改完后在同一窗口运行以下命令。检查暂存的文件和改动，确认无误后再提交。若重新打开 PowerShell，需先在仓库目录重新设置 `$module`。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module $module --stage info
.\.venv\Scripts\python.exe -m pytest $module -q
git add -- "$module/" "data/$module/manifest.csv" "handoff/$module/"
git diff --cached
git commit -m "更新 $module 模块和自测"
git push -u origin "feat/$module"
```

在自己的 Fork 点击 **Compare & pull request**，目标选 `mengbanfu/ai-lab4-multimodal` 的 `main`。在 PR 里写明做了哪些改动、跑过哪些检查和还缺什么。后续修改继续推送到同一分支即可更新这个 PR。

## 组长算法练习与接入

执行 `.\.venv\Scripts\python.exe -m tools.leader demo` 会在新目录复现教学流程，包含四套模型、CSV、PCA、分类与检索图、异常检测和双视图融合。用 `.\.venv\Scripts\python.exe -m tools.svm_walkthrough` 查看二分类 SVM 的逐项计算。

从 [组长五步教程](docs/组长五步教程.md) 开始。第一课运行 `.\.venv\Scripts\python.exe -m tools.knn_walkthrough --neighbors 1`。后续的算法使用本地手写数字练习，队员交付后切换数据源即可。公共接口仍为 v1.0。

代码通过 PR 合并。下文的 ZIP 流程供离线交接使用。教程中指向 `artifacts/` 的图表和模型仅保存在本机，克隆仓库后可运行对应示例生成。

## 先用十分钟跑一次

新电脑需 Windows x64 和 64 位 Python 3.11，双击 `setup.cmd` 安装锁定的依赖。安装需要联网，日常开发和特征计算用 CPU 即可。不要复制别人的虚拟环境。在本目录打开 PowerShell，逐行运行。

```powershell
.\.venv\Scripts\python.exe -m tools.doctor
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m tools.probe
.\preview.cmd
```

环境检查通过只说明依赖可用。测试覆盖工具、输入边界、基础信息和组长基线，合成数据全部在临时目录生成。probe 不带参数时用随机向量走通接口，不输出研究成绩。开发页只监听本机，上传文件只在临时目录处理。关闭时在终端按 Ctrl+C。

**当前交付边界**　组长端已实现三种分类器、两种检索度量、孤立森林、指标统计与批量扰动评估、模型保存和复用、单文件推理、PCA、图表和 CSV 导出，以及按真实配对验证融合效果的接口。已在手写数字上运行教学流程，另用临时媒体与模拟特征检验接入。真实图像和声音的实验、最终前端及课程报告尚未完成。

## 谁改哪些文件

| 负责人 | 允许直接编辑的位置 | 交接物 |
|---|---|---|
| A · [图像开发说明](docs/image.md) | `image/`、`data/image/`、`handoff/image/` | 颜色、LBP、HOG，382 维。JPEG 压缩、缩小、加噪及实测材料 |
| B · [音频开发说明](docs/audio.md) | `audio/`、`data/audio/`、`handoff/audio/` | 能量、过零率、频谱、MFCC，36 维。降采样、加噪及实测材料 |
| 组长 | `core/`、`shared/`、`tools/`、`tests/`、`app.py`、依赖和说明 | 分类、检索、异常检测、对照实验、集成与验收 |
| 三人最后一起 | 组长维护主入口，A、B 各自校对本模块显示和示例 | 页面优化、结果解读、复现、报告、演示视频 |

组长固定 `shared/spec.py` 中的标签、维数、图表键和扰动档位。确需修改时，先通知受影响的队员，再一起更新任务书和验收用例。`requirements.in` 是直接依赖，`requirements.txt` 是当前 Windows CPython 3.11 的完整版本表。后续统一增包，避免个人电脑上“能跑”却无法复现。

## 一条数据怎么走

```text
原始样本 → data/<模态>/manifest.csv → shared/adapter.py
                                      ├─ inspect     → 原始属性
                                      ├─ features    → 每个样本的一维特征
                                      ├─ visualize   → RGB 数组交给页面
                                      └─ transform   → 新文件，重走相同的特征流程

训练集 → 按模态和特征配置分别拟合标准化器、分类器、索引与异常模型
验证集 → 选择特征和参数、确定异常阈值
测试集 → 固定配置，比较原样与各档扰动的分类、检索和异常分数
```

公开入口均在 `image/api.py` 或 `audio/api.py`。`Adapter` 在调用时按需加载，另一位还未完成时也可以单独调试。下面是接入示例，在有对应数据且 A 完成特征后使用。

```python
from shared.adapter import Adapter
from shared.spec import ROOT

m = Adapter("image")
path = ROOT / "data/image/raw/cat/img_cat_001.jpg"
info = m.inspect(path)
x = m.features(path, "all")      # float32，形状 (382,)
plots = m.visualize(path)        # dict[str, RGB uint8]
out = ROOT / "artifacts" / "preview.jpg"
out.parent.mkdir(parents=True, exist_ok=True)
m.transform(path, out, "jpeg", 50, seed=42)
```

| 项目 | 图像 | 音频 |
|---|---|---|
| 原始输入 | jpg / jpeg / png，短边至少 128 px | wav，1～10 s，原采样率至少 16 kHz |
| 基础属性 | width, height, channels, format, size_bytes | sample_rate, channels, duration_s, format, size_bytes |
| 特征拼接 | color 48 + texture 10 + edge 324 | time 4 + spectrum 6 + mfcc 26 |
| 图表键 | color, texture, edge | waveform, spectrum, mfcc, energy, zcr |
| 处理操作 | jpeg，resize，noise（像素标准差） | resample，noise（SNR，dB） |

各模态分别训练。不能把图像 382 维与音频 36 维直接堆成同一个矩阵。`Baseline("knn", neighbors=3)` 也可以改用 `Baseline("svm")` 或 `Baseline("rf")`。`fit(X, labels, ids)` 学习训练集的标准化参数并训练模型，`query(x, sample_id=..., k=3, metric="cosine")` 返回 `Result(label, hits)`，hits 给出按相似程度排序的 (样本编号, 分数)。余弦相似度从大到小，欧氏距离从小到大。联调先做图搜图、声搜声。

## 数据冻结规则

全组统一 `cat / dog / bird / car / rain`。汽车的声音限定为喇叭声。图像可自采或筛选授权素材，音频可直接从本地 [ESC-50](https://github.com/karolpiczak/ESC-50) 导入，映射及操作详见 B 的任务书。按官方 [元数据](https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv) 的 src_file 去重，40 段猫叫只来自 27 份原始录音。因此本组建议每类 25 份独立来源，两种模态各 125 份，合计 250 份。该数量和下方的划分是组内决定。首次联调每类 3 份即可。

每条记录含 `sample_id,label,source_id,split,path,source,license`。清单是 UTF-8，相对项目根目录使用正斜杠。只收原始文件，每一来源在一个模态中保留一份。检查器能发现内容完全重复、来源编号重复、坏文件或错误划分，近重复、标签和授权需人工核对。两边的 001 不代表同一场景。

收齐后由对应队员运行 `tools.prepare_data <模态> --split` 一次。按标签分层，按来源排序后固定种子 42 打乱。每类 25 份分为 15/5/5，合计每模态 train 75、val 25、test 25。组长接收后保留原清单，禁止为提高分数重新抽样。原始资料由受控的本地数据包保存，Git 默认忽略 raw 与模型输出。若素材授权不允许转交，改为共享原始编号及可复现的本机导入说明，再由组长在有授权的电脑上复建。

## 收到 ZIP 后怎样合并

1. **先看包名。** pilot 是早期试接，只验证基础信息和初始样本。full 才进入正式联调。将收到的 ZIP 单独解压到新目录，如 `returns/incoming/image/`。先看代码、依赖及清单，保留原 ZIP。不要把压缩包直接覆盖到工作区。
2. **保留上一版。** 先把当前模态的三个目录另存备份。检查回传包只包含 `image/`、`data/image/`、`handoff/image/`，或 B 的三个对应目录。将这三处作为一整版更新。不要合并上次残留的原始文件和清单，不接收对方的 .venv 或主程序。
3. **分开验收。** 第一轮把下列全量检查换成 `--stage info` 和不带 `--full` 的数据检查。正式时依次跑下列命令。某一方还没交，先只跑到手的那一方。

```powershell
.\.venv\Scripts\python.exe -m tools.check_module image
.\.venv\Scripts\python.exe -m tools.check_data image --full
.\.venv\Scripts\python.exe -m tools.probe image --feature all

.\.venv\Scripts\python.exe -m tools.check_module audio
.\.venv\Scripts\python.exe -m tools.check_data audio --full
.\.venv\Scripts\python.exe -m tools.probe audio --feature all

.\.venv\Scripts\python.exe -m pytest -q
```

4. **查看真实样本。** probe 带模态参数时检查全清单，仅用 train 拟合、val 做第一次对照。打开预览页，各选一条训练样本，核对源属性、图表、实际变换效果、结果文件格式。再选一条边界样本。自动检查不判断图表是否有意义。
5. **最后统一页面。** 不改四个数据入口。组长接入算法选择、参数控制、相似度排名、异常分数、原样与扰动对比。A 校对图像展示，B 校对播放、频谱和单位。确认结果与命令行一致后再优化布局。

## 从算法练习到完整验收

| 顺序 | 实现 | 验收方式 |
|---|---|---|
| 1 | 对照 KNN、SVM 和随机森林 | 相同划分下比较单特征与 all，固定训练集拟合预处理。记录准确率、Macro-F1、混淆矩阵和分母 |
| 2 | 同一批训练向量建检索库，对照两种度量 | 测试查询与库按来源隔离，报告 Top-1 同类率和 Precision@3。余弦越大越近，欧氏距离越小越近 |
| 3 | Isolation Forest 异常检测 | 用干净 train 拟合，以 val 正常样本确定阈值。代码用负 score_samples 作为异常分，越大越异常。另备未参加训练的类别外示例，单独存放，不混入五类清单 |
| 4 | 批量实验与可视化 | 固定模型，对同一测试样本独立施加各档扰动，记录处理前后正确数、检索分数和异常分数，保存错例。不要因加噪就把样本标为异常真值 |
| 5 | 完成页面和验收 | 满足 PPT 第 8～9 页的文件上传、预览、基础信息、特征图、分类、检索、异常、鲁棒性以及算法和参数切换。归档源码、报告、运行截图、测试数据和演示视频 |

正式记录建议每行包含模态、样本编号、真实标签、特征配置、算法参数、扰动与级别、种子、预测标签、检索编号及分数、异常分及阈值。记录环境与清单版本。先在验证集作决定，再统一跑冻结的测试配置。每模态测试 25 份时，错一例就相差 4 个百分点，要给出分母和错例。图声融合是可选拓展，另备独立配对数据再评估，不能按编号硬配后报告提升。
