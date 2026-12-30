"""上层应用按模态加载一个 api.py，不要求另一名同学的实现已安装。"""
from importlib import import_module

import numpy as np

from shared.spec import DIMS


class Adapter:
    def __init__(self, modality):
        if modality not in DIMS:
            raise ValueError(modality)
        self.name = modality
        self.api = import_module(f"{modality}.api")
        self.inspect = getattr(self.api, f"inspect_{modality}")
        self.visualize = getattr(self.api, f"visualize_{modality}")
        self.transform = getattr(self.api, f"transform_{modality}")

    def features(self, path, feature_type="all"):
        size = DIMS[self.name][feature_type]
        func = getattr(self.api, f"extract_{self.name}_features")
        x = func(path, feature_type=feature_type)
        if not isinstance(x, np.ndarray) or x.shape != (size,) or x.dtype != np.float32:
            raise ValueError(f"{path} 的 {feature_type} 应为 float32 ({size},)")
        if not np.isfinite(x).all():
            raise ValueError(f"{path} 特征包含 NaN 或 Inf")
        return x
