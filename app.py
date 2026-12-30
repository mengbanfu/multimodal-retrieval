"""Streamlit 媒体预览与特征检查。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from shared.adapter import Adapter
from shared.spec import DIMS, LEVELS, ROOT, VISUALS

st.set_page_config(page_title="Multimodal Retrieval · 媒体预览", layout="wide")
st.title("Multimodal Retrieval · 媒体预览")
st.caption("预览图像或录音，查看文件属性。上传的文件仅在本地临时目录中处理。")
names = {"image": "图像", "audio": "音频"}
available = [m for m in DIMS if (ROOT / m / "api.py").is_file()]
m = st.radio("选择模块", available, format_func=names.get, horizontal=True)
adapter = Adapter(m)
is_pic = m == "image"
types = ["png", "jpg", "jpeg"] if is_pic else ["wav"]
upload = st.file_uploader("上传本地样本", type=types, key=m)
if upload is None:
    st.info("选择 JPG 或 PNG 图像。" if is_pic else "选择 WAV 音频。")
    st.stop()


def show(path):
    if is_pic:
        st.image(path.read_bytes(), width=320)
    else:
        st.audio(path.read_bytes(), format="audio/wav")
    st.json(adapter.inspect(path))


with TemporaryDirectory(prefix="media_preview_") as folder:
    path = Path(folder) / ("input" + Path(upload.name).suffix.lower())
    path.write_bytes(upload.getvalue())
    try:
        show(path)
        task = st.selectbox("检查项目", ["基础信息", "特征向量", "特征图", "扰动前后对比"], key=f"{m}_task")
        if task == "特征向量":
            kind = st.selectbox("特征", DIMS[m], index=3)
            x = adapter.features(path, kind)
            st.write(f"{kind} · {x.size} 维 · {x.dtype}")
            st.line_chart(x)
        elif task == "特征图":
            plots = adapter.visualize(path)
            for key in VISUALS[m]:
                st.image(plots[key], caption=key)
        elif task == "扰动前后对比":
            op = st.selectbox("处理方法", list(LEVELS[m]))
            level = st.select_slider("参数", options=LEVELS[m][op])
            ext = (".jpg" if op == "jpeg" else ".png") if is_pic else ".wav"
            dst = path.with_name("output" + ext)
            adapter.transform(path, dst, op, level, seed=42)
            st.subheader("处理后")
            show(dst)
            st.download_button("另存处理结果", dst.read_bytes(), file_name=dst.name)
    except NotImplementedError as exc:
        st.info(f"{exc}。")
    except Exception as exc:
        st.error(f"检查失败 · {type(exc).__name__} · {exc}")
