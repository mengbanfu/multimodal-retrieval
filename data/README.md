# 数据格式与导入

图像和音频各用一份 UTF-8 清单。仓库只提供目录结构和表头。原始文件保存在本机，路径相对仓库根目录，使用正斜杠。

| 模态 | 文件路径示例 | 要求 |
| --- | --- | --- |
| 图像 | `data/image/raw/cat/img_cat_001.jpg` | JPG、JPEG 或 PNG，短边至少 128 px |
| 音频 | `data/audio/raw/car/aud_car_001.wav` | WAV，至少 16 kHz，时长 1 至 10 秒 |

文件名由模态前缀、类别和至少三位的编号组成，扩展名小写。类别为 `cat`、`dog`、`bird`、`car`、`rain`，音频中的 `car` 指汽车喇叭声。

## 登记文件

将文件放入对应目录后，在仓库根目录执行以下命令。音频使用 `audio`。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m tools.prepare_data image
```

工具会在 `data/image/manifest.csv` 追加新文件的 `sample_id`、`label`、`path` 和初始划分 `split=train`。补齐其余三列后运行 `& $py -m tools.check_data image`。

| 字段 | 内容 |
| --- | --- |
| `source_id` | 原图或原始录音的唯一标识。同一来源在同一模态中只保留一个样本 |
| `source` | 可追溯的来源记录，如公开素材的链接及作者 |
| `license` | 素材许可及署名要求 |

检查器验证文件内容、格式、路径和来源编号。基础检查要求每类至少 3 个独立来源。近重复、类别和素材许可需要另行核对。

## 从 ESC-50 导入音频

[导入脚本](../tools/select_esc50.py) 读取本地 [ESC-50](https://github.com/karolpiczak/ESC-50) 目录。仅在音频清单和原始文件目录为空时运行，路径替换为包含 `audio`、`meta` 和 `LICENSE` 的目录。

```powershell
& $py -m tools.select_esc50 "D:\Datasets\ESC-50-master"
& $py -m tools.check_data audio
```

脚本按原始录音 `src_file` 去重，从 `cat`、`dog`、`chirping_birds`、`car_horn` 和 `rain` 各取 25 个样本，复制音频并写入清单。许可文件保存在本地 `handoff/audio/ESC50_LICENSE.txt`。后续划分使用本项目的随机种子，与 ESC-50 官方五折划分不同。

## 划分数据

完整检查要求每类至少 25 个独立来源。登记完成后执行一次划分，工具会保留 `manifest.before-split.csv` 备份。

```powershell
& $py -m tools.prepare_data image --split
& $py -m tools.check_data image --full
```

工具按类别对 `source_id` 排序，再使用种子 42 打乱。每类 25 个样本时，训练、验证、测试分别为 15、5、5 个。变换生成的副本不要放入 `raw/`。两种模态的编号独立分配，编号相同不表示来自同一事件。
