"""决策级融合。输入是两个模型按类别给出的概率，不拼接不同维度的特征。"""
import math
from numbers import Real

from core.evaluation import classification_metrics


def _unit(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} 必须是 [0, 1] 内的有限数值")
    return float(value)


def _probabilities(values):
    if values is None:
        return None
    if not isinstance(values, dict) or not values:
        raise ValueError("请按类别名提供非空的概率字典")
    if any(not isinstance(k, str) or not k or k.strip() != k for k in values):
        raise ValueError("类别名必须是非空字符串，首尾不能有空格")
    # 只消除浮点舍入误差，拒绝把 SVM 决策值或检索分数直接当成概率。
    probs = {str(k): _unit(values[k], f"{k} 的概率") for k in sorted(values)}
    total = math.fsum(probs.values())
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError("每个模态的概率之和必须为 1")
    return {k: p / total for k, p in probs.items()}


def fuse(image: dict[str, float] | None, audio: dict[str, float] | None, *, alpha=0.5) -> dict:
    """alpha 表示图像权重。只有一端可用时将全部权重给该端，平票按类别名字典序决定。"""
    alpha = _unit(alpha, "alpha")
    image, audio = _probabilities(image), _probabilities(audio)
    if image is None and audio is None:
        raise ValueError("至少需要图像或音频中的一端")
    image_label = max(image, key=image.get) if image else None
    audio_label = max(audio, key=audio.get) if audio else None
    if audio is None:
        mode, alpha, probabilities = "image", 1.0, image
    elif image is None:
        mode, alpha, probabilities = "audio", 0.0, audio
    else:
        if image.keys() != audio.keys():
            raise ValueError("图像与音频的类别集合必须相同")
        mode = "fusion"
        # 两个模型的 classes_ 顺序可能不同，逐个按名称取值。
        probabilities = {c: alpha * image[c] + (1 - alpha) * audio[c] for c in image}
    return {
        "label": max(probabilities, key=probabilities.get),
        "probabilities": probabilities,
        "image_label": image_label,
        "audio_label": audio_label,
        "conflict": mode == "fusion" and image_label != audio_label,
        "alpha": alpha,
        "mode": mode,
    }


def evaluate_pairs(pairs: list[dict], *, alpha=0.5) -> dict:
    """在同一批显式、一对一配对的样本上评估三种预测。配对依据需由数据提供者核实。"""
    if not pairs:
        raise ValueError("没有可评估的配对样本")
    seen = {field: set() for field in ("pair_id", "image_id", "audio_id")}
    predictions = []
    classes = None
    for number, row in enumerate(pairs, 1):
        if not isinstance(row, dict) or row.get("image") is None or row.get("audio") is None:
            raise ValueError(f"第 {number} 行缺少模态，正式评估需同时提供图像和音频")
        ids = {}
        for field, used in seen.items():
            key = row.get(field)
            if not isinstance(key, str) or not key.strip() or key.strip() != key or key in used:
                raise ValueError(f"第 {number} 行 {field} 缺失、无效或重复")
            used.add(key)
            ids[field] = str(key)
        result = fuse(row["image"], row["audio"], alpha=alpha)
        if classes is None:
            classes = list(result["probabilities"])
        if list(result["probabilities"]) != classes or row.get("true") not in classes:
            raise ValueError(f"第 {number} 行类别集合不一致或真值无效")
        predictions.append({**ids, "true": str(row["true"]), **result})

    truth = [row["true"] for row in predictions]
    report = {"n": len(predictions), "alpha": float(alpha), "predictions": predictions,
              "conflicts": sum(row["conflict"] for row in predictions)}
    for name, field in (("image", "image_label"), ("audio", "audio_label"), ("fusion", "label")):
        report[name] = classification_metrics(truth, [row[field] for row in predictions], classes)
    return report
