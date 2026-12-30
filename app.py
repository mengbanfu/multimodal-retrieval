"""临时联调页。交付界面的导航、布局和统一配色留到两端接通后再做。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from shared.adapter import Adapter
from shared.spec import DIMS, LEVELS, ROOT, VISUALS

st.set_page_config(page_title="实验四 · 模块预览", layout="wide")
st.title("实验四 · 模块预览")
st.caption("开发用页面  /  这里检查文件、特征和扰动。分类、检索与异常检测由组长后续接入。")
names = {"image": "图像", "audio": "音频"}
available = [m for m in DIMS if (ROOT / m / "api.py").is_file()]
m = st.radio("选择模块", available, format_func=names.get, horizontal=True)
adapter = Adapter(m)
is_pic = m == "image"
types = ["png", "jpg", "jpeg"] if is_pic else ["wav"]
upload = st.file_uploader("上传本地样本", type=types, key=m)
if upload is None:
    st.info("可先用自己手头的一个文件试读。数据清单和另一位同学的代码都可以晚些接入。")
    st.stop()


def show(path):
    if is_pic:
        st.image(path.read_bytes(), width=320)
    else:
        st.audio(path.read_bytes(), format="audio/wav")
    st.json(adapter.inspect(path))


with TemporaryDirectory(prefix="lab4_preview_") as folder:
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
        st.info(f"{exc}。请在 {m}/api.py 里完成对应函数。")
    except Exception as exc:
        st.error(f"检查失败 · {type(exc).__name__} · {exc}")
