from shared.spec import FIELDS
from tools.pack import members


def test_handoff_isolated(tmp_path):
    files = ["image/api.py", "image/test_local.py", "handoff/image/report.md",
             "data/image/raw/cat/img_cat_001.png"]
    excluded = ["audio/api.py", "core/baseline.py", ".venv/demo.py", "image/__pycache__/cache.pyc",
                "handoff/image/.env", "handoff/audio/report.md", "data/image/raw/unlisted.png"]
    for name in files + excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    manifest = "data/image/manifest.csv"
    (tmp_path / manifest).write_text(",".join(FIELDS) + "\nimg_cat_001,cat,x,train," +
                                     files[-1] + ",self,self\n", encoding="utf-8")
    assert set(members(tmp_path, "image")) == set(files + [manifest])
