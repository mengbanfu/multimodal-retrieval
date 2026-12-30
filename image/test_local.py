"""请在这个文件里补充测试。运行 python -m pytest image -q。"""
import pytest

from .api import inspect_image


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_image(tmp_path / "缺失.png")
