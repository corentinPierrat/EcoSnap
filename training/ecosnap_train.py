"""EcoSnap training: MobileNetV2 on TrashNet, exported to a quantized .tflite.

Pure helpers live at module level and never import TensorFlow, so they can be
tested quickly and the file can be embedded as-is in the Colab notebook.
"""

import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CLASSES: tuple[str, ...] = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED_COUNTS = {"cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137}
SEED = 42
IMG_SIZE = 224


def list_images(root: Path) -> dict[str, list[Path]]:
    """Find <class>/*.jpg anywhere under root, skipping __MACOSX and hidden files."""
    found: dict[str, list[Path]] = {cls: [] for cls in CLASSES}
    for path in Path(root).rglob("*.jpg"):
        parts = path.relative_to(root).parts
        if any(part == "__MACOSX" or part.startswith(".") for part in parts):
            continue
        if path.parent.name in found:
            found[path.parent.name].append(path)
    return {cls: sorted(files) for cls, files in found.items()}


def stratified_split(
    files_by_class: dict[str, list[Path]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = SEED,
) -> dict[str, list[tuple[Path, int]]]:
    """Split each class train/val/test with a seeded shuffle; labels are indices in CLASSES."""
    rng = random.Random(seed)
    split: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    for label, cls in enumerate(CLASSES):
        files = list(files_by_class[cls])
        rng.shuffle(files)
        n = len(files)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        split["train"] += [(p, label) for p in files[:n_train]]
        split["val"] += [(p, label) for p in files[n_train : n_train + n_val]]
        split["test"] += [(p, label) for p in files[n_train + n_val :]]
    return split


def class_weights(labels: Sequence[int], n_classes: int = len(CLASSES)) -> dict[int, float]:
    """Balanced weights: n_total / (n_classes * n_c)."""
    counts = Counter(int(y) for y in labels)
    n_total = len(labels)
    return {c: n_total / (n_classes * counts[c]) for c in range(n_classes)}


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = len(CLASSES)) -> list[list[int]]:
    """Rows are the true class, columns the predicted class."""
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[int(t)][int(p)] += 1
    return matrix


def summarize_predictions(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Overall accuracy, per-class accuracy (recall) and confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, len(CLASSES))
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(CLASSES)))
    return {
        "accuracy": correct / total,
        "per_class_accuracy": {cls: matrix[i][i] / sum(matrix[i]) for i, cls in enumerate(CLASSES)},
        "confusion_matrix": matrix,
    }


def make_pattern(name: str, size: int = IMG_SIZE) -> np.ndarray:
    """Synthetic RGB image [y, x, c] in 0..255, shared with the app's self-test (js/patterns.js)."""
    y, x = np.mgrid[0:size, 0:size]
    if name == "gray":
        image = np.full((size, size, 3), 128.0)
    elif name == "gradient":
        # Computed in float64, then rounded once to float32, exactly like the JavaScript version.
        image = np.stack([x * 255 / (size - 1), y * 255 / (size - 1), np.full((size, size), 128.0)], axis=-1)
    elif name == "checker":
        on = (x // 32 + y // 32) % 2 == 0
        image = np.repeat(np.where(on, 255.0, 0.0)[..., None], 3, axis=-1)
    else:
        raise ValueError(f"unknown pattern: {name!r}")
    return image.astype(np.float32)
