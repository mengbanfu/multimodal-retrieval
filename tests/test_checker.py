"""只检验验收工具本身。下列替身数据不参与模型训练或正式评估。"""

from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from tools.check_module import check


def _stub(kind):
    image = kind == "image"
    dims = dict(color=48, texture=10, edge=324) if image else dict(time=4, spectrum=6, mfcc=26)
    keys = list(dims) if image else ["waveform", "spectrum", "mfcc", "energy", "zcr"]

    def info(path):
        fields = (dict(width=192, height=128, channels=3, format="PNG") if image else
                  dict(sample_rate=16000, channels=1, duration_s=2.0, format="WAV"))
        return dict(fields, size_bytes=path.stat().st_size)

    def features(path, feature_type="all"):
        path.stat()
        pieces = {k: np.full(n, i, np.float32) for i, (k, n) in enumerate(dims.items())}
        if feature_type == "all":
            return np.concatenate(list(pieces.values()))
        if feature_type not in pieces:
            raise ValueError(feature_type)
        return pieces[feature_type]

    def transform(src, dst, operation, level, *, seed=42):
        if image:
            with Image.open(src) as im:
                if operation == "resize":
                    im = im.resize((96, 64))
                elif operation == "noise":
                    im.putpixel((0, 0), (255, 255, 255))
                im.save(dst)
        else:
            import soundfile as sf

            samples, sr = sf.read(src)
            if operation == "resample":
                samples, sr = samples[::2], level
            else:
                samples[0] = 0.5
            sf.write(dst, samples, sr)

    stub = SimpleNamespace(READY=True)
    setattr(stub, f"inspect_{kind}", info)
    setattr(stub, f"extract_{kind}_features", features)
    setattr(stub, f"visualize_{kind}", lambda path: {k: np.zeros((5, 5, 3), np.uint8) for k in keys})
    setattr(stub, f"transform_{kind}", transform)
    return stub


class CheckerTests(unittest.TestCase):
    def test_complete_interfaces(self):
        for kind in ("image", "audio"):
            with self.subTest(kind=kind):
                check(_stub(kind), kind)

    def test_separate_stage_and_ready(self):
        stub = _stub("audio")
        stub.READY = False
        check(stub, "audio", "info")
        with self.assertRaisesRegex(AssertionError, "READY"):
            check(stub, "audio")

    def test_reject_bad_feature(self):
        stub = _stub("image")
        stub.extract_image_features = lambda *args: np.full(48, np.nan, np.float32)
        with self.assertRaisesRegex(AssertionError, "NaN"):
            check(stub, "image", "features")

    def test_reject_missing_plot(self):
        stub = _stub("audio")
        stub.visualize_audio = lambda path: {}
        with self.assertRaisesRegex(AssertionError, "waveform"):
            check(stub, "audio", "visuals")

    def test_reject_noop_transform(self):
        def copy_only(src, dst, *args, **kwargs):
            dst.write_bytes(src.read_bytes())

        stub = _stub("audio")
        stub.transform_audio = copy_only
        with self.assertRaisesRegex(AssertionError, "采样率"):
            check(stub, "audio", "transforms")
