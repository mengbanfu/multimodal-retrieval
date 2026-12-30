"""仅用手算的概率验证融合逻辑，不代表图声配对的实际识别质量。"""
import json

import numpy as np
import pytest

from core.fusion import evaluate_pairs, fuse


CAT = {"cat": 0.9, "dog": 0.1}
DOG = {"dog": 0.7, "cat": 0.3}


def test_named_alignment_and_vote():
    result = fuse(CAT, DOG, alpha=0.25)
    assert result["probabilities"] == pytest.approx({"cat": 0.45, "dog": 0.55})
    assert result["label"] == "dog" and result["conflict"]
    assert fuse(CAT, DOG, alpha=1)["label"] == "cat"
    assert fuse(CAT, DOG, alpha=0)["label"] == "dog"
    assert not fuse(DOG, DOG)["conflict"]
    assert fuse({"dog": 1, "cat": 0}, {"cat": 1, "dog": 0})["label"] == "cat"


def test_single_modality_and_numpy_numbers():
    img = fuse(CAT, None, alpha=0)
    assert img["mode"] == "image" and img["alpha"] == 1 and img["audio_label"] is None
    aud = fuse(None, {"dog": np.float32(.7), "cat": np.float32(.3)}, alpha=1)
    assert aud["mode"] == "audio" and aud["alpha"] == 0 and aud["label"] == "dog"
    assert not aud["conflict"] and aud["image_label"] is None
    assert sum(aud["probabilities"].values()) == pytest.approx(1)
    json.dumps(aud, allow_nan=False)


@pytest.mark.parametrize("bad", [None, {}, {"cat": .6}, {"cat": -1, "dog": 2},
                                 {"dog": np.nan}, {"cat": np.inf}, {"dog": "1"},
                                 {"": 1}, {"dog ": 1}, {"cat": True}])
def test_bad_distribution(bad):
    with pytest.raises(ValueError):
        fuse(bad, None)


def test_invalid_weights_and_keys():
    for alpha in (-.01, 1.01, "1", True, np.nan, np.inf):
        with pytest.raises(ValueError, match="alpha"):
            fuse(CAT, DOG, alpha=alpha)
    with pytest.raises(ValueError, match="类别"):
        fuse(CAT, {"cat": .2, "rain": .8})


@pytest.fixture
def pairs():
    return [
        dict(pair_id="p1", image_id="i1", audio_id="a1", true="cat", image=CAT, audio=DOG),
        dict(pair_id="p2", image_id="i2", audio_id="a2", true="dog", image=DOG, audio=DOG),
    ]


def test_metrics_share_pairs(pairs):
    report = evaluate_pairs(pairs)
    assert report["n"] == 2 and report["conflicts"] == 1
    assert all(report[key]["n"] == 2 for key in ("image", "audio", "fusion"))
    assert report["image"]["accuracy"] == report["fusion"]["accuracy"] == 1
    assert report["audio"]["accuracy"] == .5
    assert report["audio"]["macro_f1"] == pytest.approx(1 / 3)
    assert report["predictions"][0]["pair_id"] == "p1"
    json.dumps(report, allow_nan=False)


def test_pair_integrity(pairs):
    with pytest.raises(ValueError):
        evaluate_pairs([])
    for field in ("image_id", "audio_id", "pair_id"):
        with pytest.raises(ValueError, match=field):
            evaluate_pairs([pairs[0], {**pairs[1], field: pairs[0][field]}])
    for update in ({"image": None}, {"audio": None}, {"true": "bird"},
                   {"pair_id": ""}, {"image": {"dog": 1}, "audio": {"dog": 1}}):
        with pytest.raises(ValueError):
            evaluate_pairs([pairs[0], {**pairs[1], **update}])
