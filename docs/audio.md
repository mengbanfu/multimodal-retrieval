# 音频接口

[`audio.api`](../audio/api.py) 接收本地 WAV 路径（`str` 或 `pathlib.Path`）。目前仅 `inspect_audio` 可用，`READY = False`。特征、可视化和变换接口尚未实现，以下为接口约定。

## 文件信息

`inspect_audio(path)` 返回字典，包含原始采样率 `sample_rate`（Hz）、声道数 `channels`、时长 `duration_s`（秒）、格式 `format` 和字节数 `size_bytes`。时长等于采样帧数除以采样率，与声道数无关。文件不存在时抛出 `FileNotFoundError`。[数据清单与录音要求](../data/README.md)

## 特征

`extract_audio_features(path, feature_type="all")` 返回一维 `np.float32` 数组，所有元素必须有限。未知特征抛出 `ValueError`，缺失文件抛出 `FileNotFoundError`。

以 `float32` 读取整段录音，按声道求平均，抗混叠重采样至 16 kHz。保留原始响度差异，不做逐文件峰值归一化。每帧 512 点，步长 160 点，`center=False`，频域分析使用 Hann 窗。短于一帧时补零至 512 点。沿时间轴计算总体标准差（`ddof=0`），静音段需处理除零和对数零值。

| `feature_type` | 维数 | 计算与排列 |
| --- | ---: | --- |
| `time` | 4 | 帧均方能量 `mean(x²)` 的均值、标准差，随后是过零率的均值、标准差 |
| `spectrum` | 6 | 依次计算频谱质心、带宽、85% 滚降频率，每项按均值、标准差排列，单位 Hz |
| `mfcc` | 26 | 40 个 Mel 滤波器，取第 0 至 12 阶 MFCC。先放 13 个均值，再放 13 个标准差 |
| `all` | 36 | 依次拼接 `time`、`spectrum`、`mfcc` |

`visualize_audio(path)` 返回字典。键 `waveform`、`spectrum`、`mfcc`、`energy`、`zcr` 分别对应波形、FFT 单边幅度谱、MFCC 热力图、短时均方能量和过零率曲线。图中注明分析采样率，时间用秒，频率用 Hz。每张图都是非空的 RGB `uint8` 数组，形状为 `(H, W, 3)`。Matplotlib 图可用 [`as_rgb`](../shared/plots.py) 转换。

## 音频变换

`transform_audio(src, dst, operation, level, *, seed=42)` 每次从原始录音混合为单声道，写入新 WAV 文件，返回 `None`。保留源文件，源路径与目标路径相同时抛出 `ValueError`。

| `operation` | `level` | 输出 |
| --- | --- | --- |
| `resample` | 8000、4000 | 抗混叠重采样，按目标采样率（Hz）写入 WAV，保持时长。提取特征时再统一到 16 kHz |
| `noise` | 20、10、0 | 保持原采样率，按指定信噪比（dB）添加白噪声。静音输入保持静音 |

使用 `np.random.default_rng(seed)` 生成噪声，将其均方根幅值缩放至 `RMS(signal) × 10^(-level/20)`。可采用浮点 WAV 避免削波改变实际信噪比。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest audio -q
.\.venv\Scripts\python.exe -m tools.check_module audio --stage info
```

[`check_module`](../tools/check_module.py) 使用 2 秒、16 kHz 的 440 Hz 正弦波。将 `info` 换为 `features`、`visuals` 或 `transforms` 可分别测试其余接口。变换测试会检查输出采样率、时长误差（小于 0.01 秒）并重新提取 36 维特征。四项通过后将 `READY` 设为 `True`，去掉 `--stage info` 运行完整检查。
