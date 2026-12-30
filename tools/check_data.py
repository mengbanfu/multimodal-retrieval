"""核对一个模态的数据清单和原始文件。只读检查，不修改数据或划分。"""

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from shared.spec import FIELDS, LABELS, MIN_PER_CLASS
from tools.prepare_data import assign

SPLITS = ("train", "val", "test")
PREFIX = {"image": "img", "audio": "aud"}
FORMATS = {"image": {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}, "audio": {".wav": "WAV"}}


def _check_media(path: Path, modality: str) -> None:
    if modality == "image":
        with Image.open(path) as image:
            if image.format != FORMATS[modality][path.suffix]:
                raise ValueError("图像实际格式与扩展名不一致")
            if min(image.size) < 128:
                raise ValueError(f"图像短边需至少 128 像素，当前为 {image.size}")
            image.load()
    else:
        import soundfile as sf

        with sf.SoundFile(path) as audio:
            if audio.format not in ("WAV", "WAVEX"):
                raise ValueError("音频实际格式不是 WAV")
            if audio.samplerate < 16000:
                raise ValueError(f"采样率需至少 16000 Hz，当前为 {audio.samplerate} Hz")
            if not 1 <= audio.frames / audio.samplerate <= 10:
                raise ValueError("音频时长需在 1 至 10 秒之间")
            if len(audio.read(dtype="float32")) != audio.frames:
                raise ValueError("音频未能完整解码")


def _file_path(root: Path, modality: str, row: dict) -> Path:
    label, sample_id = row["label"], row["sample_id"]
    if label not in LABELS:
        raise ValueError(f"label 应为 {', '.join(LABELS)} 之一")
    if row["split"] not in SPLITS:
        raise ValueError("split 应为 train、val 或 test")
    prefix = f"{PREFIX[modality]}_{label}_"
    if not re.fullmatch(prefix + r"[0-9]{3,}", sample_id):
        raise ValueError(f"sample_id 应采用 {prefix}001 这样的格式，编号至少三位")
    base = f"data/{modality}/raw/{label}/{sample_id}"
    if row["path"] not in [base + ext for ext in FORMATS[modality]]:
        raise ValueError(f"path 应为 {base} 加上 {', '.join(FORMATS[modality])} 中的一种后缀")
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"文件不存在或超出项目目录 {row['path']}")
    return path


def check(root: Path, modality: str, full: bool = False) -> list[str]:
    """返回错误列表。默认检查每类 3 条的联调集，full 检查正式交付。"""
    if modality not in PREFIX:
        return ["modality 应为 image 或 audio"]
    root = Path(root).resolve()
    manifest = root / "data" / modality / "manifest.csv"
    errors = []
    seen = {}
    counts = Counter()
    records = []
    try:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != list(FIELDS):
                return [f"{manifest} 表头应为 {','.join(FIELDS)}"]
            for row in reader:
                line = reader.line_num
                try:
                    if None in row:
                        raise ValueError("列数过多，含逗号的字段需用双引号包裹")
                    missing = [key for key in FIELDS if not (row[key] or "").strip()]
                    if missing:
                        raise ValueError(f"请填写 {', '.join(missing)}")
                    path = _file_path(root, modality, row)
                    _check_media(path, modality)
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").digest()
                    keys = [
                        ("sample_id", row["sample_id"]),
                        ("source_id", row["source_id"].strip()),
                        ("文件内容", digest),
                    ]
                    for key, value in keys:
                        if (key, value) in seen:
                            raise ValueError(f"{key} 与第 {seen[key, value]} 行重复")
                    seen.update(dict.fromkeys(keys, line))
                    counts[row["label"], row["split"]] += 1
                    records.append(row)
                except (ValueError, OSError, RuntimeError, SyntaxError, Image.DecompressionBombError) as exc:
                    errors.append(f"第 {line} 行 ({row['sample_id']}) {exc}")
    except (OSError, UnicodeError, csv.Error) as exc:
        return [f"无法读取 {manifest}，请检查文件路径、UTF-8 编码及 CSV 格式。{exc}"]

    minimum = MIN_PER_CLASS if full else 3
    for label in LABELS:
        total = sum(counts[label, split] for split in SPLITS)
        if total < minimum:
            errors.append(f"{label} 有效样本 {total} 个，至少需要 {minimum} 个独立来源")
        if full:
            for split in SPLITS:
                if not counts[label, split]:
                    errors.append(f"{label} 缺少 {split} 样本")
    if full and not errors:
        actual = [r["split"] for r in records]
        assign(records)
        if actual != [r["split"] for r in records]:
            errors.append(f"正式清单划分不匹配，请核对来源并用 python -m tools.prepare_data {modality} --split 统一划分")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=PREFIX)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="lab4 目录")
    parser.add_argument("--full", action="store_true",
                        help=f"正式检查，要求每类至少 {MIN_PER_CLASS} 个来源、三个集合齐全")
    args = parser.parse_args()
    errors = check(args.root, args.modality, args.full)
    if errors:
        print(*errors, sep="\n")
        return 1
    stage = "正式" if args.full else "联调"
    print(f"{args.modality} {stage}数据检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
