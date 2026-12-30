"""登记原始样本。收齐并核对来源后，单独运行 --split 划分数据。"""

import argparse
import csv
import io
import random
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from shared.spec import FIELDS, LABELS, ROOT, SEED


def _scan(root: Path, modality: str) -> dict[str, dict]:
    prefix, suffixes = {"image": ("img", (".jpg", ".jpeg", ".png")),
                        "audio": ("aud", (".wav",))}[modality]
    raw = root / "data" / modality / "raw"
    found = {}
    for file in sorted(raw.rglob("*")):
        if not file.is_file() or file.name.lower() in {"thumbs.db", "desktop.ini", ".ds_store", ".gitkeep"}:
            continue
        label = file.parent.name
        if (file.parent.parent != raw or label not in LABELS or file.suffix not in suffixes
                or not re.fullmatch(rf"{prefix}_{label}_[0-9]{{3,}}", file.stem)):
            raise ValueError(f"请检查目录、文件名和小写扩展名：{file.relative_to(root)}")
        if file.stem in found:
            raise ValueError(f"存在同编号的多个文件：{file.stem}")
        found[file.stem] = dict(sample_id=file.stem, label=label, split="train",
                                path=file.relative_to(root).as_posix())
    return found


def assign(rows: list[dict]) -> None:
    groups = {label: [] for label in LABELS}
    seen = set()
    for row in rows:
        key = row["source_id"].strip()
        if not key or key in seen:
            raise ValueError(f"{row['sample_id']} 的 source_id 为空或重复，请核对来源")
        seen.add(key)
        groups[row["label"]].append(row)

    rng = random.Random(SEED)
    for label, group in groups.items():
        if len(group) < 3:
            raise ValueError(f"{label} 至少需要三个独立来源")
        group.sort(key=lambda row: row["source_id"].strip())
        rng.shuffle(group)
        n = max(1, round(len(group) / 5))
        for i, row in enumerate(group):
            row["split"] = "val" if i < n else "test" if i < 2 * n else "train"


def prepare(root: Path, modality: str, split: bool = False) -> str:
    manifest = root / "data" / modality / "manifest.csv"
    original = manifest.read_bytes() if manifest.exists() else b""
    rows = []
    if original:
        reader = csv.DictReader(io.StringIO(original.decode("utf-8-sig"), newline=""), strict=True)
        if tuple(reader.fieldnames or ()) != tuple(FIELDS):
            raise ValueError(f"请保留清单原表头：{','.join(FIELDS)}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("清单列数有误，请检查逗号和引号")

    pending = _scan(root, modality)
    for row in rows:
        item = pending.pop(row["sample_id"], None)
        if not item or item["path"] != row["path"] or item["label"] != row["label"]:
            raise ValueError(f"{row['sample_id']} 重复、文件缺失或路径与类别不符，请先核对清单")

    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=FIELDS)
    if split:
        if pending:
            raise ValueError("有未登记文件，请先去掉 --split 登记样本并填写来源")
        previous = [row["split"] for row in rows]
        assign(rows)
        if previous == [row["split"] for row in rows]:
            return "划分与当前清单一致，未改动文件。"
        backup = manifest.with_name("manifest.before-split.csv")
        if backup.exists():
            raise ValueError(f"旧备份已存在，请先另存并移走 {backup.name} 再重新划分")
        with backup.open("xb") as out:
            out.write(original)
        writer.writeheader()
        writer.writerows(rows)
        data = text.getvalue().encode("utf-8")
        message = f"按类别划分了 {len(rows)} 条记录，原清单已保存到 {backup.name}。"
    else:
        if original and not pending:
            return "没有待登记的新样本，未改动文件。"
        if not original:
            writer.writeheader()
        elif not original.endswith((b"\n", b"\r")):
            text.write("\r\n")
        writer.writerows(pending.values())
        data = original + text.getvalue().encode("utf-8")
        message = f"新增 {len(pending)} 条，请填写 source_id、source 和 license，收齐后再用 --split。"

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=manifest.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        temp.write_bytes(data)
        temp.replace(manifest)
    finally:
        temp.unlink(missing_ok=True)
    return message


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("image", "audio"))
    parser.add_argument("--split", action="store_true", help="收齐后按来源固定划分，不登记新文件")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        print(prepare(args.root, args.modality, args.split))
    except (OSError, csv.Error, ValueError) as error:
        parser.exit(1, f"未更新清单：{error}\n")


if __name__ == "__main__":
    main()
