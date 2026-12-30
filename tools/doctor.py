"""开发环境自检，与队员实现进度、数据是否交齐无关。"""
import importlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import struct
import sys

from shared.spec import DIMS, ROOT


def main():
    print("Python", sys.version.split()[0], sys.executable)
    if sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8:
        raise SystemExit("请使用 64 位 Python 3.11")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, pin = line.split("==")
        try:
            installed = version(name)
        except PackageNotFoundError:
            raise SystemExit(f"未安装 {name}，请运行 setup.cmd") from None
        if installed != pin:
            raise SystemExit(f"{name} 需要 {pin}，本机为 {installed}，请运行 setup.cmd")
    for name in ("numpy", "scipy", "sklearn", "skimage.feature", "PIL.Image", "librosa",
                 "soundfile", "numba", "matplotlib", "streamlit", "pandas", "pytest"):
        importlib.import_module(name)
    active = [m for m in DIMS if (ROOT / m / "api.py").is_file()]
    if not active:
        raise SystemExit("没有发现任何模态入口，请完整解压开发包。")
    print("[OK] 环境依赖可用。当前开发目录", ", ".join(active))
    print("这一步只检查环境，不计为功能验收。")


if __name__ == "__main__":
    main()
