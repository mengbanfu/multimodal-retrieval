"""音频模块测试。"""
import pytest

from .api import inspect_audio


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_audio(tmp_path / "缺失.wav")
