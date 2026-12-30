# 图像接口

[`image.api`](../image/api.py) 接收本地 JPEG 或 PNG 路径（`str` 或 `pathlib.Path`）。目前仅 `inspect_image` 可用，`READY = False`。特征、可视化和变换接口尚未实现，以下为接口约定。

## 文件信息

`inspect_image(path)` 返回字典，包含原始宽高 `width`、`height`（px）、通道数 `channels`、格式 `format` 和字节数 `size_bytes`。灰度图与透明 PNG 保留源文件的通道数。文件不存在时抛出 `FileNotFoundError`。[数据清单与原图要求](../data/README.md)

## 特征

`extract_image_features(path, feature_type="all")` 返回一维 `np.float32` 数组，所有元素必须有限。未知特征抛出 `ValueError`，缺失文件抛出 `FileNotFoundError`。

按 EXIF 方向校正图像，在白底合成透明通道，转为 RGB 后用双线性插值缩放至 64 × 64。纹理和边缘使用从该结果转换的 8 位灰度图。

| `feature_type` | 维数 | 计算与排列 |
| --- | ---: | --- |
| `color` | 48 | R、G、B 各在 [0, 256) 上统计 16 个等宽区间的像素频率。各通道独立归一化，按 RGB 顺序拼接 |
| `texture` | 10 | `local_binary_pattern` 使用 `P=8`、`R=1`、`method="uniform"`，按编码 0 至 9 统计相对频率 |
| `edge` | 324 | `skimage.feature.hog` 使用 9 个方向、16 × 16 px 的 cell、2 × 2 个 cell 的 block 和 `L2-Hys` 归一化。按 3 × 3 个 block 展平 |
| `all` | 382 | 依次拼接 `color`、`texture`、`edge` |

`visualize_image(path)` 返回字典。键 `color`、`texture`、`edge` 分别对应 RGB 三通道直方图、LBP 编码图和 HOG 梯度图。每张图都是非空的 RGB `uint8` 数组，形状为 `(H, W, 3)`。Matplotlib 图可用 [`as_rgb`](../shared/plots.py) 转换。

## 图像变换

`transform_image(src, dst, operation, level, *, seed=42)` 从原图生成新文件，返回 `None`。保留源文件，源路径与目标路径相同时抛出 `ValueError`。

| `operation` | `level` | 输出 |
| --- | --- | --- |
| `jpeg` | 90、50、20 | 转 RGB，指定 JPEG 质量，保持原始尺寸，保存为 JPG |
| `resize` | 0.75、0.5、0.25 | 按比例缩放原始宽高，四舍五入且至少为 1 px，使用 LANCZOS 插值，保存为 PNG |
| `noise` | 5、15、30 | 在 0 至 255 的 RGB 浮点值上叠加零均值高斯噪声，`level` 为标准差。使用 `np.random.default_rng(seed)`，裁剪至有效范围后转为 `uint8` 并保存为 PNG |

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest image -q
.\.venv\Scripts\python.exe -m tools.check_module image --stage info
```

[`check_module`](../tools/check_module.py) 以合成图像检查接口。将 `info` 换为 `features`、`visuals` 或 `transforms` 可分别测试其余接口。变换测试会对输出文件重新提取特征，例如 192 × 128 的图像缩小一半后文件尺寸应为 96 × 64，默认特征仍为 382 维。四项通过后将 `READY` 设为 `True`，去掉 `--stage info` 运行完整检查。
