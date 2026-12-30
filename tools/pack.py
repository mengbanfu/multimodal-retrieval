"""只打包指定模态的代码、手册材料和已登记数据。不发送文件。"""
import argparse
import csv
from datetime import datetime
import importlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from shared.spec import ROOT, DIMS
from tools.check_data import check as check_data
from tools.check_module import check as check_api


def members(root: Path, modality: str):
    if modality not in DIMS:
        raise ValueError(modality)
    manifest = root / "data" / modality / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        paths = [root / row["path"] for row in csv.DictReader(stream)]
    paths.append(manifest)
    allowed = {".md", ".txt", ".csv", ".png", ".jpg", ".jpeg", ".pdf", ".docx", ".json"}
    for base, suffixes in [(root / modality, {".py"}), (root / "handoff" / modality, allowed)]:
        paths.extend(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in suffixes
                     and not any(part.startswith((".", "~")) for part in p.relative_to(base).parts))
    for path in sorted(paths):
        if not path.resolve().is_relative_to(root.resolve()) or path.resolve() != path.absolute():
            raise ValueError(f"禁止打包链接或目录外文件 {path}")
        yield path.relative_to(root).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=DIMS)
    parser.add_argument("--pilot", action="store_true", help="首次联调，只查信息接口及每类三份数据")
    args = parser.parse_args()
    m = args.modality
    module = importlib.import_module(f"{m}.api")
    check_api(module, m, "info" if args.pilot else "all")
    errors = check_data(ROOT, m, full=not args.pilot)
    if errors:
        raise SystemExit("\n".join(errors))
    names = list(members(ROOT, m))
    stage = "pilot" if args.pilot else "full"
    output = ROOT / "returns" / f"{m}_{stage}_{datetime.now():%Y%m%d_%H%M%S_%f}.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name in names:
            z.write(ROOT / name, name)
    print(f"[OK] {output} · {len(names)} 个文件。发送前请检查来源授权、报告和截图。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"[FAIL] {type(exc).__name__} · {exc}") from None
