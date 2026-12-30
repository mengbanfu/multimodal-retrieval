"""A · 图像模块公开入口。可将细节拆到本包的其他文件，用相对导入。"""
from pathlib import Path

import numpy as np
from PIL import Image

from shared.spec import DIMS, SEED

READY = False  # 四个单项检查都通过以后再设为 True
PathLike = str | Path


def inspect_image(path: PathLike) -> dict:
    """读取原文件属性。已给出最小实现，请实测并补充边界测试。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as pic:
        return dict(width=pic.width, height=pic.height, channels=len(pic.getbands()),
                    format=pic.format, size_bytes=path.stat().st_size)


def extract_image_features(path: PathLike, feature_type: str = "all") -> np.ndarray:
    """按 color / texture / edge 顺序拼接，返回一维 float32。"""
    if feature_type not in DIMS["image"]:
        raise ValueError(f"未知特征 {feature_type}")
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    raise NotImplementedError("待实现图像特征提取")


def visualize_image(path: PathLike) -> dict[str, np.ndarray]:
    """返回 color、texture、edge 对应的 RGB uint8 图。"""
    raise NotImplementedError("待实现特征可视化")


def transform_image(src: PathLike, dst: PathLike, operation: str, level: float,
                    *, seed: int = SEED) -> None:
    """jpeg、resize、noise。输出到 dst，保留 src。"""
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("请把处理结果写到新文件")
    raise NotImplementedError("待实现扰动处理")
