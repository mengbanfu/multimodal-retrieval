"""媒体接口版本、标签、特征维数和扰动参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = '1.0'
LABELS = ('cat', 'dog', 'bird', 'car', 'rain')
NAMES = dict(zip(LABELS, ('猫', '狗', '鸟', '汽车', '雨')))
FIELDS = ('sample_id', 'label', 'source_id', 'split', 'path', 'source', 'license')
SEED = 42
MIN_PER_CLASS = 25
DIMS = {
    'image': {'color': 48, 'texture': 10, 'edge': 324, 'all': 382},
    'audio': {'time': 4, 'spectrum': 6, 'mfcc': 26, 'all': 36},
}
LEVELS = {
    'image': {'jpeg': (90, 50, 20), 'resize': (0.75, 0.5, 0.25), 'noise': (5, 15, 30)},
    'audio': {'resample': (8000, 4000), 'noise': (20, 10, 0)},
}
VISUALS = {'image': ('color', 'texture', 'edge'),
           'audio': ('waveform', 'spectrum', 'mfcc', 'energy', 'zcr')}
