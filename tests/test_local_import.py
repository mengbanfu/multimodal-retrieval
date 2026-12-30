"""以临时的五类小录音模拟本机 ESC-50 文件夹，检查从导入到数据验收。"""
import csv
from collections import Counter
import numpy as np
import pytest
import soundfile as sf

from shared.spec import FIELDS, LABELS, MIN_PER_CLASS
from tools.check_data import check
from tools.prepare_data import prepare
from tools.select_esc50 import MAPPING, run


def test_local_esc_import(tmp_path):
    esc = tmp_path / "演示库"
    project = tmp_path / "lab4"
    (esc / "meta").mkdir(parents=True)
    (esc / "audio").mkdir()
    (esc / "LICENSE").write_text("test only", encoding="utf-8")
    table = project / "data" / "audio" / "manifest.csv"
    table.parent.mkdir(parents=True)
    table.write_text(",".join(FIELDS) + "\n", encoding="utf-8")
    with (esc / "meta" / "esc50.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("filename", "src_file", "take", "category", "esc10", "fold"))
        for i, cat in enumerate(MAPPING):
            for j in range(MIN_PER_CLASS):
                idx = i * MIN_PER_CLASS + j
                name = f"demo_{idx}.wav"
                y = np.sin(2 * np.pi * (220 + idx) * np.arange(16000) / 16000)
                sf.write(esc / "audio" / name, y, 16000)
                writer.writerow([name, idx, "A", cat, "False", j % 5 + 1])
                writer.writerow(["skip.wav", idx, "B", cat, "False", j % 5 + 1])
    run(esc, project)
    assert check(project, "audio") == []
    with pytest.raises(ValueError):
        run(esc, project)
    prepare(project, "audio", split=True)
    assert check(project, "audio", full=True) == []
    with table.open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    for label in LABELS:
        assert Counter(r["split"] for r in data if r["label"] == label) == dict(train=15, val=5, test=5)
