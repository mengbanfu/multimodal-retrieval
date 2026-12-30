"""B · 音频模块公开入口。可将细节拆到本包的其他文件，用相对导入。"""
from pathlib import Path

import numpy as np
import soundfile as sf

from shared.spec import DIMS, SEED

READY = False  # 四个单项检查都通过以后再设为 True
PathLike = str | Path


def inspect_audio(path: PathLike) -> dict:
    """读取原文件属性。已给出最小实现，请实测并补充边界测试。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    info = sf.info(path)
    return dict(sample_rate=info.samplerate, duration_s=info.frames / info.samplerate,
                channels=info.channels, format=info.format, size_bytes=path.stat().st_size)


def extract_audio_features(path: PathLike, feature_type: str = "all") -> np.ndarray:
    """按 time / spectrum / mfcc 顺序拼接，返回一维 float32。"""
    if feature_type not in DIMS["audio"]:
        raise ValueError(f"未知特征 {feature_type}")
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    raise NotImplementedError("待实现音频特征提取")


def visualize_audio(path: PathLike) -> dict[str, np.ndarray]:
    """返回 waveform、spectrum、mfcc、energy、zcr 对应的 RGB uint8 图。"""
    raise NotImplementedError("待实现特征可视化")


def transform_audio(src: PathLike, dst: PathLike, operation: str, level: float,
                    *, seed: int = SEED) -> None:
    """resample、noise。输出到 dst，保留 src。"""
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("请把处理结果写到新文件")
    raise NotImplementedError("待实现扰动处理")
