"""只测试登记和划分，空媒体文件是临时占位。"""

import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from shared.spec import FIELDS, LABELS
from tools.prepare_data import prepare


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "数据目录"

    def samples(self, modality, n):
        base = self.root / "data" / modality
        prefix, ext = ("img", "jpg") if modality == "image" else ("aud", "wav")
        for label in LABELS:
            folder = base / "raw" / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(1, n + 1):
                (folder / f"{prefix}_{label}_{i:03}.{ext}").touch()
        prepare(self.root, modality)
        return base / "manifest.csv"

    @staticmethod
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def fill(path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, source_id="src_" + row["sample_id"],
                                     source="自采,测试", license="自有"))

    def test_append_preserves_original_bytes_and_skips_known_files(self):
        path = self.samples("audio", 1)
        self.fill(path, self.read(path))
        original = path.read_bytes().rstrip()
        path.write_bytes(original)
        file = path.parent / "raw/cat/aud_cat_002.wav"
        file.touch()
        with self.assertRaisesRegex(ValueError, "未登记"):
            prepare(self.root, "audio", True)
        self.assertEqual(path.read_bytes(), original)
        prepare(self.root, "audio")
        self.assertTrue(path.read_bytes().startswith(original))
        prepare(self.root, "audio")
        rows = self.read(path)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1]["path"], "data/audio/raw/cat/aud_cat_002.wav")
        self.assertEqual(rows[-1]["source_id"], "")

    def test_split_reproducible_and_backup_protected(self):
        path = self.samples("image", 30)
        backup = path.with_name("manifest.before-split.csv")
        rows = self.read(path)
        self.fill(path, rows)
        original = path.read_bytes()
        prepare(self.root, "image", True)
        self.assertEqual(backup.read_bytes(), original)
        expected = {r["source_id"]: r["split"] for r in self.read(path)}
        for label in LABELS:
            counts = Counter(r["split"] for r in self.read(path) if r["label"] == label)
            self.assertEqual(counts, dict(train=18, val=6, test=6))
        prepare(self.root, "image", True)
        self.fill(path, reversed(rows))
        with self.assertRaisesRegex(ValueError, "旧备份"):
            prepare(self.root, "image", True)
        self.assertEqual(backup.read_bytes(), original)
        backup.rename(backup.with_suffix(".saved"))
        prepare(self.root, "image", True)
        self.assertEqual(expected, {r["source_id"]: r["split"] for r in self.read(path)})

    def test_incomplete_or_duplicate_sources_fail_before_writing(self):
        path = self.samples("audio", 3)
        with self.assertRaisesRegex(ValueError, "source_id"):
            prepare(self.root, "audio", True)
        self.fill(path, self.read(path))
        original = path.read_bytes().replace(b"src_aud_cat_002", b"src_aud_cat_001")
        path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "source_id"):
            prepare(self.root, "audio", True)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(path.with_name("manifest.before-split.csv").exists())
