"""可选。只读队员本机的 ESC-50 解压目录，在空的音频项目里导入 5 × 25 段。"""
import argparse
import csv
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from shared.spec import FIELDS, MIN_PER_CLASS, ROOT

MAPPING = {"cat": "cat", "dog": "dog", "chirping_birds": "bird",
           "car_horn": "car", "rain": "rain"}


def select(rows):
    chosen = []
    seen = set()
    for category, label in MAPPING.items():
        pool = sorted((row for row in rows if row["category"] == category),
                      key=lambda r: (r["take"], r["filename"]))
        by_fold = {str(i): [] for i in range(1, 6)}
        for row in pool:
            key = row["src_file"].strip()
            if not key or key in seen:
                continue
            seen.add(key)
            by_fold[row["fold"]].append(row)
        # 轮流取原来的五折，避免只取文件名靠前的一折。
        ordered = [group[i] for i in range(len(pool)) for group in by_fold.values() if i < len(group)]
        if len(ordered) < MIN_PER_CLASS:
            raise ValueError(f"{category} 只有 {len(ordered)} 个独立来源，请检查下载版本")
        for i, row in enumerate(ordered[:MIN_PER_CLASS], 1):
            chosen.append((label, f"aud_{label}_{i:03}", row))
    return chosen


def run(folder: Path, root: Path = ROOT):
    folder = folder.resolve()
    target = root / "data" / "audio"
    manifest = target / "manifest.csv"
    license_dest = root / "handoff" / "audio" / "ESC50_LICENSE.txt"
    if (manifest.read_text(encoding="utf-8-sig").strip() != ",".join(FIELDS)
            or any(p.is_file() and p.name != ".gitkeep" for p in (target / "raw").rglob("*"))
            or license_dest.exists()):
        raise ValueError("仅支持初始空目录。若已有样本，请继续手工登记，保留原有工作。")
    with (folder / "meta" / "esc50.csv").open(encoding="utf-8-sig", newline="") as f:
        chosen = select(list(csv.DictReader(f)))
    with TemporaryDirectory(dir=target) as temp:
        stage = Path(temp)
        copyfile(folder / "LICENSE", stage / "LICENSE.txt")
        with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            for label, sid, row in chosen:
                name = row["filename"]
                if not name.endswith(".wav") or Path(name).name != name or ":" in name:
                    raise ValueError("不合法的文件名")
                source = folder / "audio" / name
                if not source.resolve().is_relative_to(folder / "audio"):
                    raise ValueError(name)
                dest = stage / "raw" / label / f"{sid}.wav"
                dest.parent.mkdir(parents=True, exist_ok=True)
                copyfile(source, dest)
                license_id = "CC BY" if row["esc10"].lower() == "true" else "CC BY-NC"
                writer.writerow([sid, label, "fs_" + row["src_file"], "train",
                                 f"data/audio/raw/{label}/{sid}.wav", "ESC-50/" + name, license_id])
        for p in (stage / "raw").glob("*/*.wav"):
            dest = target / p.relative_to(stage)
            dest.parent.mkdir(parents=True, exist_ok=True)
            p.rename(dest)
        license_dest.parent.mkdir(parents=True, exist_ok=True)
        (stage / "LICENSE.txt").rename(license_dest)
        (stage / "manifest.csv").replace(manifest)
    print(f"已导入 {len(chosen)} 条，请抽听、核对署名，再运行数据检查和划分。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="包含 meta、audio 和 LICENSE 的本机文件夹")
    try:
        run(parser.parse_args().folder)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"导入失败 · {exc}") from None
