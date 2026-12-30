"""独立验收一个模态的公开接口。所有合成样本和输出只存在于临时目录。"""

import argparse
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from shared.spec import DIMS, SEED, VISUALS

STAGES = ("info", "features", "visuals", "transforms", "all")


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _expect(error, function, *args):
    try:
        function(*args)
    except error:
        return
    raise AssertionError(f"{function.__name__} 对无效输入应抛出 {error.__name__}")


def _fixture(folder, modality):
    if modality == "image":
        src = folder / "彩色样本.png"
        y, x = np.indices((128, 192))
        rgb = np.stack([x, 2 * y, (x + y) % 256], axis=-1).astype(np.uint8)
        Image.fromarray(rgb).save(src)
        expected = dict(width=192, height=128, channels=3)
    else:
        import soundfile as sf

        src = folder / "声音样本.wav"
        t = np.arange(32000) / 16000
        sf.write(src, 0.4 * np.sin(2 * np.pi * 440 * t), 16000)
        expected = dict(sample_rate=16000, channels=1, duration_s=2.0)
    return src, dict(expected, size_bytes=src.stat().st_size)


def _vector(value, size, name):
    _require(isinstance(value, np.ndarray), f"{name} 必须返回 numpy.ndarray")
    _require(value.dtype == np.float32 and value.shape == (size,),
             f"{name} 需要 float32 ({size},)，实际为 {value.dtype} {value.shape}")
    _require(np.isfinite(value).all(), f"{name} 含 NaN 或 Inf")
    return value


def _transforms(transform, extract, src, modality, size):
    cases = ([("jpeg", 50, ".jpg"), ("resize", 0.5, ".png"), ("noise", 15, ".png")]
             if modality == "image" else [("resample", 8000, ".wav"), ("noise", 10, ".wav")])
    for op, level, suffix in cases:
        dst = src.with_name(op + suffix)
        _require(transform(src, dst, op, level, seed=SEED) is None, f"{op} 应返回 None")
        _require(dst.is_file(), f"{op} 没有写出指定文件 {dst.name}")
        if modality == "image":
            with Image.open(dst) as result:
                result.load()
                _require(result.format == ("JPEG" if op == "jpeg" else "PNG"),
                         f"{op} 的文件内容和扩展名不一致")
                if op == "resize":
                    _require(result.size == (96, 64), "resize 到 0.5 后应为 96×64")
                if op == "noise":
                    with Image.open(src) as original:
                        _require(not np.array_equal(result, original), "图像加噪前后相同")
        else:
            import soundfile as sf

            samples, sr = sf.read(dst)
            _require(sr == (8000 if op == "resample" else 16000), f"{op} 的实际采样率错误")
            _require(abs(len(samples) / sr - 2) < 0.01, f"{op} 改变了音频时长")
            if op == "noise":
                _require(not np.array_equal(samples, sf.read(src)[0]), "音频加噪前后相同")
        _vector(extract(dst), size, f"{op} 处理后的默认特征")


def check(module, modality: str, stage: str = "all"):
    """单项允许开发中的模块。全部验收还要求显式声明 READY = True。"""
    if modality not in DIMS or stage not in STAGES:
        raise ValueError("请检查模态和验收阶段")
    if stage == "all":
        _require(getattr(module, "READY", False) is True,
                 f"{modality}/api.py 尚未声明 READY = True。开发时可先用 --stage info 等单项检查。")
    dims = DIMS[modality].copy()
    total = dims.pop("all")
    with TemporaryDirectory(prefix="lab4_") as folder:
        src, expected = _fixture(Path(folder), modality)
        original = src.read_bytes()
        missing = src.with_name("不存在" + src.suffix)
        if stage in ("all", "info"):
            inspect = getattr(module, f"inspect_{modality}")
            info = inspect(src)
            _require(isinstance(info, dict), "基础信息应为 dict")
            for key, value in expected.items():
                _require(info.get(key) == value, f"{key} 应为 {value}，实际为 {info.get(key)}")
            _require(isinstance(info.get("format"), str) and info["format"].strip(),
                     "format 应为非空字符串")
            _expect(FileNotFoundError, inspect, missing)
        if stage in ("all", "features", "transforms"):
            extract = getattr(module, f"extract_{modality}_features")
        if stage in ("all", "features"):
            parts = [_vector(extract(src, name), n, name) for name, n in dims.items()]
            combined = np.concatenate(parts)
            for vector in (extract(src), extract(src, feature_type="all")):
                _require(np.allclose(_vector(vector, total, "all"), combined),
                         "all 需按顺序拼接 " + " → ".join(dims))
            _expect(ValueError, extract, src, "unknown")
            _expect(FileNotFoundError, extract, missing)
        if stage in ("all", "visuals"):
            plots = getattr(module, f"visualize_{modality}")(src)
            _require(isinstance(plots, dict), "可视化结果应为 dict")
            for key in VISUALS[modality]:
                plot = plots.get(key)
                _require(isinstance(plot, np.ndarray) and plot.dtype == np.uint8
                         and plot.ndim == 3 and plot.shape[-1] == 3 and plot.size,
                         f"{key} 缺失或格式错误，应为非空 RGB uint8 [H, W, 3] 数组")
        if stage in ("all", "transforms"):
            _transforms(getattr(module, f"transform_{modality}"), extract, src, modality, total)
        _require(src.is_file() and src.read_bytes() == original, "原始样本被修改或删除")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=DIMS)
    parser.add_argument("--stage", choices=STAGES, default="all")
    args = parser.parse_args()
    try:
        check(importlib.import_module(f"{args.modality}.api"), args.modality, args.stage)
    except Exception as exc:
        parser.exit(1, f"[FAIL] {args.modality}/{args.stage} {type(exc).__name__} {exc}\n")
    print(f"[PASS] {args.modality}/{args.stage} 合成样本接口检查通过")


if __name__ == "__main__":
    main()
