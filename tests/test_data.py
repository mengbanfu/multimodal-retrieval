"""临时生成小型测试文件，避免混入正式样本。"""

import csv
import tempfile
import unittest
import wave
from pathlib import Path

from PIL import Image

from shared.spec import FIELDS, LABELS, MIN_PER_CLASS
from tools.check_data import check
from tools.prepare_data import assign


def make_wav(path, value, sr=16000, seconds=1):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        w.writeframes(bytes([value, 0]) * (sr * seconds))


class DataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save(self, rows):
        with self.manifest.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def make_set(self, modality="image", n=3):
        image = modality == "image"
        prefix, ext = ("img", ".png") if image else ("aud", ".wav")
        self.manifest = self.root / "data" / modality / "manifest.csv"
        rows = []
        for label in LABELS:
            for i in range(1, n + 1):
                name = f"{prefix}_{label}_{i:03}"
                path = f"data/{modality}/raw/{label}/{name}{ext}"
                file = self.root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                if image:
                    Image.new("L", (128, 128), len(rows)).save(file)
                else:
                    make_wav(file, len(rows))
                split = "train" if n == 3 else ("train", "val", "test")[i % 3]
                rows.append(dict(sample_id=name, label=label, source_id=f"s{len(rows)}",
                                 split=split, path=path, source="本地, 测试", license="测试"))
        if n != 3:
            assign(rows)
        self.save(rows)
        return rows

    def test_pilot_and_full(self):
        self.make_set()
        self.assertEqual(check(self.root, "image"), [])
        self.assertIn(str(MIN_PER_CLASS), " ".join(check(self.root, "image", full=True)))
        rows = self.make_set(n=MIN_PER_CLASS)
        self.assertEqual(check(self.root, "image", full=True), [])
        rows[0]["split"] = "train" if rows[0]["split"] != "train" else "val"
        self.save(rows)
        self.assertIn("划分不匹配", " ".join(check(self.root, "image", full=True)))
        for row in rows:
            if row["label"] == "dog":
                row["split"] = "train"
        self.save(rows)
        self.assertIn("dog 缺少 test", " ".join(check(self.root, "image", full=True)))

    def test_rows_and_duplicates(self):
        rows = self.make_set()
        rows[1].update(source_id=rows[0]["source_id"], split="val")
        (self.root / rows[2]["path"]).write_bytes((self.root / rows[0]["path"]).read_bytes())
        rows[3]["path"] = "../outside.png"
        rows[4]["license"] = " "
        rows[5]["split"] = "valid"
        rows[6]["sample_id"] = "img_123"
        rows[7]["label"] = "other"
        (self.root / rows[8]["path"]).write_bytes(b"broken")
        Image.new("L", (127, 128)).save(self.root / rows[9]["path"])
        self.save(rows)
        errors = " ".join(check(self.root, "image"))
        for text in ("第 3 行", "source_id 与第 2 行重复", "文件内容 与第 2 行重复",
                     "path", "license", "split", "sample_id", "label", "第 10 行", "短边"):
            self.assertIn(text, errors)

    def test_audio(self):
        rows = self.make_set("audio")
        self.assertEqual(check(self.root, "audio"), [])
        make_wav(self.root / rows[0]["path"], 1, sr=8000)
        make_wav(self.root / rows[1]["path"], 1, seconds=11)
        (self.root / rows[2]["path"]).write_bytes(b"broken")
        errors = " ".join(check(self.root, "audio"))
        for text in ("16000", "时长", "第 4 行"):
            self.assertIn(text, errors)
