"""组长用。由文档和初始接口生成两份独立开发包。只在分发初始模板时运行。"""
from html import escape
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import markdown

from shared.spec import ROOT, LABELS, FIELDS, VERSION

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6f9;color:#172936;font:16px/1.85 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:970px;margin:30px auto;padding:40px 65px 65px;background:white;border-radius:12px}
header{font-size:14px;font-weight:700;letter-spacing:.08em;color:var(--ink)}
h1,h2,h3{line-height:1.4;letter-spacing:.01em} h1{font-size:31px;margin:10px 0 20px}
h2{font-size:23px;margin:42px 0 14px;padding-top:21px;border-top:1px solid #d6e0e7;color:var(--ink)}
h3{font-size:19px;margin:30px 0 8px} p,li{margin:10px 0}
ul,ol{padding-left:1.55em} a{color:var(--ink);text-underline-offset:3px}
nav{display:flex;flex-wrap:wrap;gap:6px 16px;margin:12px 0 25px;font-size:14px}
nav a{text-decoration:none} nav a:hover{text-decoration:underline}
code{font: .92em/1.65 Consolas,monospace;color:#10405a;background:#edf3f7;padding:2px 4px;border-radius:3px;overflow-wrap:anywhere}
pre{color:#ecf5ff;background:#122937;border-radius:8px;overflow:auto;padding:16px;margin:15px 0}
pre code{background:none;color:inherit;padding:0;font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere}
table{border-spacing:0;width:100%;line-height:1.67;font-size:15px;margin:18px 0}
td,th{padding:10px 12px;border-bottom:1px solid #dde6ec;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:#edf3f7}td:first-child{min-width:112px}
strong{color:#173d55}button{float:right;background:white;color:var(--ink);border:1px solid #b8ccd3;padding:5px 12px;border-radius:6px;cursor:pointer}
@media(max-width:740px){main{margin:0;padding:22px 16px}h1{font-size:24px}h2{font-size:20px}table{font-size:14px}td,th{padding:7px}td:first-child{min-width:60px}body{font-size:15px}}
@media print{@page{margin:15mm}body{background:white;font-size:11pt}main{padding:0;margin:0;max-width:none}button,nav{display:none}pre,pre code{color:black;background:#f4f7f9}pre,tr{break-inside:avoid}h1,h2,h3{break-after:avoid}a{color:black}table{font-size:10.5pt}}
"""


def article(path: Path, color: str):
    title = path.read_text(encoding="utf-8").splitlines()[0][2:]
    md = markdown.Markdown(extensions=["fenced_code", "tables", "toc"],
                           extension_configs={"toc": {"permalink": False, "toc_depth": "2-2"}})
    content = md.convert(path.read_text(encoding="utf-8"))
    links = "".join(f'<a href="#{v["id"]}">{escape(v["name"])}</a>' for v in md.toc_tokens)
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>:root{{--ink:{color}}}{STYLE}</style></head>
<body><main><header><button onclick="window.print()">打印 / PDF</button>人工智能原理　 /　 实验四　　 v{VERSION}</header>
<nav>{links}</nav>{content}</main></body></html>'''


def build(dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    common = ["app.py", "setup.cmd", "preview.cmd", "requirements.in", "requirements.txt",
              "shared/__init__.py", "shared/spec.py", "shared/plots.py", "shared/adapter.py",
              "tools/__init__.py", "tools/check_module.py", "tools/doctor.py",
              "tools/prepare_data.py", "tools/check_data.py", "tools/pack.py", ".gitignore"]
    for m, tag, accent in [("image", "A_图像", "#006758"), ("audio", "B_音频", "#3056a3")]:
        doc = article(ROOT / "docs" / f"{m}.md", accent)
        (dest / f"{tag}_任务说明.html").write_text(doc, encoding="utf-8")
        archive = dest / f"{tag}_开发包.zip"
        names = common + [f"{m}/__init__.py", f"{m}/api.py", f"{m}/test_local.py"]
        if m == "audio":
            names.append("tools/select_esc50.py")
        base = f"lab4_{m}/"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for name in names:
                z.write(ROOT / name, base + name)
            z.writestr(base + "00_先读任务说明.html", doc)
            z.writestr(base + f"data/{m}/manifest.csv", ",".join(FIELDS) + "\n")
            for label in LABELS:
                z.writestr(base + f"data/{m}/raw/{label}/.gitkeep", "")
            report = f"handoff/{m}/report.md"
            z.write(ROOT / report, base + report)
        print(f"[OK] {archive}")


if __name__ == "__main__":
    build(ROOT.parent / "发给队员")
