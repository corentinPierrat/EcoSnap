"""EcoSnap training: MobileNetV2 on TrashNet and household photos, exported to a quantized .tflite.

Pure helpers live at module level and never import TensorFlow, so they can be
tested quickly and the file can be embedded as-is in the Colab notebook.
"""

import argparse
import hashlib
import http.client
import io
import json
import math
import platform
import random
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CLASSES: tuple[str, ...] = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED_COUNTS = {"cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137}
SEED = 42
IMG_SIZE = 224
SOURCE_SIZE = 256  # training photos are kept at this size, the augmentation cuts its 224 px views out of them
TEXTURE_SIZE = 192

DATA_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"

# Household photos: garbage40, the 40 classes of the Huawei Cloud 2019 sorting challenge, photographed
# in Chinese homes. Only the classes that are one of EcoSnap's materials are used; the list's six
# "other waste" classes (lunch boxes, soiled plastic, cigarette ends, toothpicks, broken crockery,
# chopsticks) are EcoSnap's trash. The archive's own test folder mostly repeats its training folder:
# the script pools the three folders and draws its own split (see fetch_household).
HOUSEHOLD_URL = "https://www.modelscope.cn/api/v1/datasets/jhcoco/garbage4-40/repo?Revision=master&FilePath=garbage40.zip"
HOUSEHOLD_CLASSES = {
    30: "cardboard",
    27: "glass", 32: "glass",
    23: "metal", 33: "metal",
    20: "paper",
    18: "plastic", 26: "plastic", 35: "plastic", 36: "plastic",
    0: "trash", 1: "trash", 2: "trash", 3: "trash", 4: "trash", 5: "trash",
}  # fmt: skip
HOUSEHOLD_PHOTOS = 5529  # in the archive, copies included

# Backgrounds for the pasted TrashNet objects: the Describable Textures Dataset.
TEXTURES_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
# Cuts the object out of a TrashNet photo: U2-Net, small version, as distributed with rembg.
MASK_MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
MASK_MODEL_SHA256 = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"

# Photos from elsewhere, never trained on: they only measure the model.
BOWER_URL = "https://huggingface.co/datasets/BowerApp/bower-waste-annotations/resolve/main/data/train-00000-of-00001.parquet"
BOWER_MATERIALS = {
    "Fiber - Cardboard / Paper Packaging": "cardboard",
    "Glass - Coloured": "glass",
    "Glass - Non-coloured": "glass",
    "Metal": "metal",
    "Fiber - Paper": "paper",
    "Plastic - Hard": "plastic",
    "Plastic - Other": "plastic",
}
REALWASTE_URL = "https://huggingface.co/datasets/shahzaibvohra/realwaste/resolve/main/"
REALWASTE_CLASSES = {"Cardboard": 461, "Glass": 420, "Metal": 790, "Paper": 500, "Plastic": 921, "Miscellaneous Trash": 495}
REALWASTE_PER_CLASS = 130

BATCH_SIZE = 32
HEAD_EPOCHS, HEAD_LR = 3, 1e-3
FINE_TUNE_EPOCHS, FINE_TUNE_LR = 16, 1e-4
FINE_TUNE_FROM = 0  # base layers from this index on are trained in phase 2, BatchNormalization excepted
LABEL_SMOOTHING = 0.1
N_REPRESENTATIVE = 300
UNSURE_BELOW = 0.6  # under this confidence in its first choice, the app of these measures said "Not sure"
SMOKE = {"train": 12, "val": 4, "test": 4, "epochs": 1, "representative": 16, "textures": 8}
PATTERNS = ("gray", "gradient", "checker")

# How a TrashNet photo is shown during training: as it is, its object cut out and pasted on a
# texture, or a four-sided piece of the photo pasted on a texture (photos with no clean cut-out).
P_ORIGINAL, P_OBJECT = 0.5, 0.35
CANVAS = 2 * IMG_SIZE  # pasting happens at twice the final size, then every 2 x 2 block is averaged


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
    """Overall accuracy, per-class accuracy (recall, None for a class with no photo) and confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, len(CLASSES))
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(CLASSES)))
    return {
        "accuracy": correct / total,
        "per_class_accuracy": {
            cls: matrix[i][i] / sum(matrix[i]) if sum(matrix[i]) else None for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix": matrix,
    }


def bin_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Share of photos sent to the right Beijing bin: trash is Other waste, the five materials are Recyclable."""
    trash = CLASSES.index("trash")
    return sum((int(t) == trash) == (int(p) == trash) for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def app_answers(probabilities: np.ndarray, y_true: Sequence[int]) -> dict[str, float]:
    """What the app showed when it named the first choice: the share of photos it was not sure about, and the
    share where it named a wrong class. The app now answers by bin, with one bar per bin (site/js/results.js)."""
    sure = probabilities.max(axis=1) >= UNSURE_BELOW
    wrong = probabilities.argmax(axis=1) != np.asarray(y_true)
    return {"not_sure": float(1 - sure.mean()), "named_wrong": float((sure & wrong).mean())}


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


def list_household(names: Sequence[str]) -> list[tuple[str, int]]:
    """garbage40 archive members (garbage40/<folder>/<class number>/<file>) of EcoSnap's classes: [(member, label)]."""
    photos = []
    for name in sorted(names):
        pieces = name.split("/")
        in_a_class = len(pieces) == 4 and pieces[1] in ("train", "val", "test") and pieces[2].isdigit()
        if in_a_class and name.lower().endswith(".jpg") and int(pieces[2]) in HOUSEHOLD_CLASSES:
            photos.append((name, CLASSES.index(HOUSEHOLD_CLASSES[int(pieces[2])])))
    return photos


def look_alikes(images: np.ndarray, threshold: float = 0.9) -> list[int]:
    """A group number per image. Two images share a group when their 16 x 16 grey thumbnails nearly
    coincide: the same photo compressed again or cropped a little, or a twin from the same catalogue."""
    step = images.shape[1] // 16
    blocks = images[:, : 16 * step, : 16 * step].reshape(len(images), 16, step, 16, step, -1)
    # Whole-number sums, then float64: the same groups on every machine.
    small = blocks.sum((2, 4, 5), dtype=np.int64).reshape(len(images), -1).astype(np.float64)
    small -= small.mean(1, keepdims=True)
    small /= np.linalg.norm(small, axis=1, keepdims=True) + 1e-9
    group = list(range(len(small)))

    def first(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for start in range(0, len(small), 512):  # by blocks of rows: the full table of similarities grows as N squared
        near = small[start : start + 512] @ small.T > threshold
        for i, j in zip(*np.nonzero(near)):
            a, b = first(start + int(i)), first(int(j))
            group[max(a, b)] = min(a, b)
    return [first(i) for i in range(len(small))]


def split_groups(
    groups: Sequence[int],
    labels: Sequence[int],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = SEED,
) -> dict[str, list[int]]:
    """Row numbers for train/val/test, stratified by class like stratified_split, each group on one side only."""
    rng = random.Random(seed)
    members: dict[int, list[int]] = {}
    for row, group in enumerate(groups):
        members.setdefault(group, []).append(row)
    split: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for label in range(len(CLASSES)):
        own = [rows for rows in members.values() if labels[rows[0]] == label]
        rng.shuffle(own)
        total, placed = sum(len(rows) for rows in own), 0
        for rows in own:
            part = "train" if placed < ratios[0] * total else "val" if placed < (ratios[0] + ratios[1]) * total else "test"
            split[part] += rows
            placed += len(rows)
    return {part: sorted(rows) for part, rows in split.items()}


def bower_label(annotations: Sequence[tuple[str | None, str | None]]) -> int | None:
    """One Bower photo's (material, object) annotations -> its class.

    None when the photo shows several materials or one EcoSnap does not sort. A lid or a cap
    rides on its container: it only counts when nothing else is annotated.
    """
    materials = [material for material, kind in annotations if kind != "Lid/Cap"] or [m for m, _ in annotations]
    classes = {BOWER_MATERIALS.get(material) for material in materials}
    if len(classes) != 1 or None in classes:
        return None
    return CLASSES.index(classes.pop())


def held_out_half(key: str) -> str:
    """Splits measurement photos in two by the parity of a hash: "val" picks the model, "test" is only reported."""
    return "val" if int(key[-1], 16) % 2 == 0 else "test"


def realwaste_sample(seed: int = 2026) -> list[tuple[str, int, str]]:
    """A fixed sample of RealWaste: (file name, label, "val" or "test"), alternating inside each class."""
    rng = random.Random(seed)
    sample = []
    for name, count in REALWASTE_CLASSES.items():
        label = CLASSES.index("trash" if name == "Miscellaneous Trash" else name.lower())
        for k, number in enumerate(sorted(rng.sample(range(1, count + 1), REALWASTE_PER_CLASS))):
            sample.append((f"{name}_{number}.jpg", label, "val" if k % 2 == 0 else "test"))
    return sample


def board_like(image: np.ndarray) -> np.ndarray:
    """Pixels that look like TrashNet's white board: light, weakly coloured, smooth."""
    rgb = image.astype(np.float32)
    high, low = rgb.max(-1), rgb.min(-1)
    gy, gx = np.gradient(rgb.mean(-1))
    return (high > 115) & (high - low < 0.25 * high) & (np.hypot(gx, gy) < 6)


def paste_ready(image: np.ndarray, mask: np.ndarray) -> bool:
    """True when the mask cuts out one object lying on the white board.

    False for a photo filled by its material (most cardboard), where the mask keeps a detail or nothing.
    """
    inside = mask > 127
    area = inside.mean()
    if not 0.04 <= area <= 0.85:
        return False
    undecided = ((mask > 51) & (mask < 204)).sum() / inside.sum()
    outside = mask < 51
    return bool(undecided < 0.5 and outside.any() and board_like(image)[outside].mean() >= 0.3)


def mask_box(mask: np.ndarray) -> tuple[float, float, float, bool]:
    """Centre (x, y) and longer side of the object's bounding box, in pixels, and whether the frame cuts it."""
    inside = mask > 127
    if not inside.any():
        height, width = mask.shape
        return (width - 1) / 2, (height - 1) / 2, float(max(width, height)), True
    ys, xs = np.nonzero(inside)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    border = np.concatenate([inside[0], inside[-1], inside[:, 0], inside[:, -1]])
    return (x0 + x1) / 2, (y0 + y1) / 2, float(max(x1 - x0, y1 - y0) + 1), bool(border.mean() > 0.02)


def photo_square(source: Path | bytes, size: int) -> np.ndarray:
    """What the app does to a photo: upright, centred square, smooth resize. uint8 [size, size, 3]."""
    from PIL import Image, ImageOps

    image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side != size:
        image = image.resize((size, size), Image.LANCZOS if side > size else Image.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


def photo_squares(sources: Sequence[Path | bytes], size: int) -> np.ndarray:
    """photo_square for many photos, decoded on every core: uint8 [N, size, size, 3]."""
    with ThreadPoolExecutor() as pool:
        return np.stack(list(pool.map(lambda source: photo_square(source, size), sources)))


def download(url: str, target: Path, sha256: str | None = None, quiet: bool = False) -> Path:
    """Fetch url into target once. A transfer that was cut resumes where it stopped, now or on the next run."""
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if not quiet:
        print(f"Downloading {url}", flush=True)
    stalled = 0
    while True:
        done = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"} | ({"Range": f"bytes={done}-"} if done else {})
        problem: object = "the connection closed early"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                resumed = response.status == 206
                length = response.headers.get("Content-Length")
                expected = None if length is None else int(length) + (done if resumed else 0)
                with partial.open("ab" if resumed else "wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
            if expected is None or partial.stat().st_size == expected:
                break
        except urllib.error.HTTPError as error:
            if error.code == 416 and done:  # nothing after `done`: the file was already complete
                break
            if error.code < 500 and error.code not in (408, 429):
                sys.exit(f"Could not download {url}: {error}.")
            problem = error
        except (OSError, http.client.HTTPException) as error:  # timeouts and cut connections included
            problem = error
        stalled = 0 if partial.exists() and partial.stat().st_size > done else stalled + 1
        if stalled == 6:
            sys.exit(f"Could not download {url}: {problem}. Run again to resume.")
        time.sleep(min(30, 2**stalled))
    if sha256 is not None and hashlib.sha256(partial.read_bytes()).hexdigest() != sha256:
        partial.unlink()
        sys.exit(f"{url}: unexpected content (SHA-256 differs from the one this script was written for).")
    partial.rename(target)
    return target


# --- Datasets ---


def fetch_trashnet(data_dir: Path) -> dict[str, list[Path]]:
    """Download and unzip TrashNet once, then check the class counts."""
    archive = download(DATA_URL, data_dir / "dataset-resized.zip")
    if not (data_dir / "dataset-resized").exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    files = list_images(data_dir / "dataset-resized")
    counts = {cls: len(paths) for cls, paths in files.items()}
    if counts != EXPECTED_COUNTS:
        sys.exit(
            f"TrashNet: expected {EXPECTED_COUNTS}, found {counts} in {data_dir}. "
            f"Delete {data_dir / 'dataset-resized'} (and the zip if it is damaged), then run again."
        )
    return files


def fetch_household(data_dir: Path) -> dict[str, tuple[np.ndarray, list[int]]]:
    """garbage40 photos of EcoSnap's classes, split here: (images, labels), 256 px for "train", 224 px for "val" and "test".

    Nine in ten photos of the archive's test folder are copies of files in its training folder. So the
    three folders are pooled, the copies of a file are dropped, and the photos are split again, 70/15/15
    by class, look-alikes on the same side.
    """
    archive = download(HOUSEHOLD_URL, data_dir / "garbage40.zip")
    photos: dict[str, tuple[bytes, int]] = {}
    with zipfile.ZipFile(archive) as zf:
        members = list_household(zf.namelist())
        if len(members) != HOUSEHOLD_PHOTOS:
            sys.exit(f"garbage40: expected {HOUSEHOLD_PHOTOS} photos of EcoSnap's classes, found {len(members)} in {archive}.")
        for name, label in members:
            content = zf.read(name)
            photos.setdefault(hashlib.md5(content).hexdigest(), (content, label))
    contents = [content for content, _ in photos.values()]
    labels = [label for _, label in photos.values()]
    images = photo_squares(contents, SOURCE_SIZE)
    rows = split_groups(look_alikes(images), labels)
    parts = {"train": (images[rows["train"]], [labels[row] for row in rows["train"]])}
    for part in ("val", "test"):
        parts[part] = (photo_squares([contents[row] for row in rows[part]], IMG_SIZE), [labels[row] for row in rows[part]])
    return parts


def fetch_bower(data_dir: Path) -> dict[str, tuple[np.ndarray, list[int]]]:
    """Bower: phone photos of packaging in Nordic homes. (images, labels) for "val" and "test"."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(download(BOWER_URL, data_dir / "bower-waste.parquet"))
    photos: dict[str, tuple[bytes, list]] = {}  # one row per annotated object: group the rows of each photo
    for batch in table.iter_batches(batch_size=64, columns=["image", "material", "object"]):
        rows = batch.to_pydict()
        for image, material, kind in zip(rows["image"], rows["material"], rows["object"]):
            key = hashlib.md5(image["bytes"]).hexdigest()
            photos.setdefault(key, (image["bytes"], []))[1].append((material, kind))
    halves: dict[str, tuple[list[bytes], list[int]]] = {"val": ([], []), "test": ([], [])}
    for key in sorted(photos):
        content, annotations = photos[key]
        label = bower_label(annotations)
        if label is not None:
            halves[held_out_half(key)][0].append(content)
            halves[held_out_half(key)][1].append(label)
    return {part: (photo_squares(contents, IMG_SIZE), labels) for part, (contents, labels) in halves.items()}


def fetch_realwaste(data_dir: Path) -> dict[str, tuple[np.ndarray, list[int]]]:
    """RealWaste: waste photographed at a landfill, on concrete. A fixed sample, (images, labels) for "val" and "test"."""
    folder = data_dir / "realwaste"
    sample = realwaste_sample()
    if not all((folder / name).exists() for name, _, _ in sample):
        print(f"Downloading {len(sample)} RealWaste photos from {REALWASTE_URL}", flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda item: download(REALWASTE_URL + urllib.parse.quote(item[0]), folder / item[0], quiet=True), sample))
    halves: dict[str, tuple[list[Path], list[int]]] = {"val": ([], []), "test": ([], [])}
    for name, label, part in sample:
        halves[part][0].append(folder / name)
        halves[part][1].append(label)
    return {part: (photo_squares(files, IMG_SIZE), labels) for part, (files, labels) in halves.items()}


def fetch_textures(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Describable Textures Dataset as uint8 squares: (for training, held out for the measurement)."""
    folder = data_dir / "dtd" / "images"
    if not folder.exists():
        archive = download(TEXTURES_URL, data_dir / "dtd-r1.0.1.tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir, filter="data")
    files = sorted(folder.rglob("*.jpg"))
    if len(files) < 1000:
        sys.exit(f"Textures: {len(files)} images in {folder}, far fewer than the 5,640 of the dataset. Delete it and run again.")
    textures = photo_squares(files, TEXTURE_SIZE)
    held_out = np.arange(len(files)) % 8 == 0
    return textures[~held_out], textures[held_out]


def smoke_textures(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Stand-in backgrounds for the smoke run: blurred noise, nothing to download."""
    rng = np.random.default_rng(SEED)
    coarse = rng.integers(0, 256, (2 * n, TEXTURE_SIZE // 16, TEXTURE_SIZE // 16, 3), dtype=np.uint8)
    textures = coarse.repeat(16, axis=1).repeat(16, axis=2)
    return textures[:n], textures[n:]


def object_masks(images: np.ndarray, model_path: Path) -> np.ndarray:
    """U2-Net (small) saliency for each photo: uint8 [N, H, W], 255 on the object."""
    import onnxruntime
    from PIL import Image

    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    masks = np.zeros(images.shape[:3], np.uint8)
    for i, image in enumerate(images):
        x = np.asarray(Image.fromarray(image).resize((320, 320), Image.LANCZOS), np.float32)
        x = (x / max(float(x.max()), 1e-6) - mean) / std
        saliency = session.run(None, {input_name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        saliency = (saliency - saliency.min()) / max(float(saliency.max() - saliency.min()), 1e-6)
        small = Image.fromarray(np.round(saliency * 255).astype(np.uint8))
        masks[i] = np.asarray(small.resize((image.shape[1], image.shape[0]), Image.BILINEAR))
    return masks


def cut_outs(items: Sequence[tuple[Path, int]], data_dir: Path) -> dict[str, np.ndarray]:
    """TrashNet photos ready for pasting: images, masks, object boxes, which masks are clean, labels.

    The masks take a few minutes to compute: they are kept in data_dir for the next run.
    """
    images = photo_squares([path for path, _ in items], SOURCE_SIZE)
    cache = data_dir / "object-masks.npz"
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as stored:
            if stored["masks"].shape[1:] == images.shape[1:3]:  # masks of another SOURCE_SIZE are computed again
                known = dict(zip(stored["names"].tolist(), stored["masks"]))
    missing = [i for i, (path, _) in enumerate(items) if path.name not in known]
    if missing:
        print(f"Cutting out {len(missing)} TrashNet objects", flush=True)
        model = download(MASK_MODEL_URL, data_dir / "u2netp.onnx", MASK_MODEL_SHA256)
        known |= {items[i][0].name: mask for i, mask in zip(missing, object_masks(images[missing], model))}
        np.savez_compressed(cache, names=np.array(list(known)), masks=np.stack(list(known.values())))
    masks = np.stack([known[path.name] for path, _ in items])
    boxes = np.array([mask_box(mask) for mask in masks], np.float32)
    ready = np.array([paste_ready(image, mask) for image, mask in zip(images, masks)])
    return {"images": images, "masks": masks, "boxes": boxes, "ready": ready, "labels": np.array([y for _, y in items])}


# --- TensorFlow pipeline (TensorFlow is imported inside functions only) ---


def tflite_predict(model_path: Path, batch: np.ndarray) -> np.ndarray:
    """Run a .tflite model image by image: [N, 224, 224, 3] pixels 0..255 -> [N, 6] probabilities."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    probs = []
    for image in batch:
        interpreter.set_tensor(input_index, np.asarray(image, dtype=np.float32)[None])
        interpreter.invoke()
        probs.append(interpreter.get_tensor(output_index)[0].copy())
    return np.stack(probs).astype(np.float32)


def load_image(path):
    """Decode, center-crop to a square, resize (bilinear) to 224x224: float32 in 0..255."""
    import tensorflow as tf

    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    height, width = tf.shape(image)[0], tf.shape(image)[1]
    size = tf.minimum(height, width)
    image = tf.image.crop_to_bounding_box(image, (height - size) // 2, (width - size) // 2, size, size)
    return tf.image.resize(image, (IMG_SIZE, IMG_SIZE), method="bilinear")


def load_images(items: Sequence[tuple[Path, int]]) -> np.ndarray:
    return np.stack([load_image(str(path)).numpy() for path, _ in items])


def _uniform(shape, low, high):
    import tensorflow as tf

    return tf.random.uniform(shape, low, high)


def _placements(zoom, angle, to_x, to_y, flip, source: int, target: int, from_x=None, from_y=None):
    """One projective transform per image for _warp: the source point (from_x, from_y), the centre by
    default, lands on the target point (to_x, to_y), turned by `angle` and `zoom` times larger than a
    source that would exactly fill the target."""
    import tensorflow as tf

    scale = (source / target) / zoom
    cos, sin = tf.cos(angle), tf.sin(angle)
    mirror = tf.where(flip, -1.0, 1.0)
    centre = (source - 1) / 2
    from_x = centre if from_x is None else from_x
    from_y = centre if from_y is None else from_y
    a0, a1 = scale * cos * mirror, scale * sin * mirror
    b0, b1 = -scale * sin, scale * cos
    zero = tf.zeros_like(a0)
    return tf.stack([a0, a1, from_x - a0 * to_x - a1 * to_y, b0, b1, from_y - b0 * to_x - b1 * to_y, zero, zero], axis=1)


def _warp(images, placements, size: int, fill_mode: str):
    import tensorflow as tf

    return tf.raw_ops.ImageProjectiveTransformV3(
        images=images,
        transforms=placements,
        output_shape=[size, size],
        interpolation="BILINEAR",
        fill_mode=fill_mode,
        fill_value=0.0,
    )


def colour_jitter(images):
    """Another camera, another lamp: random colour cast, brightness, contrast, saturation and gamma per image."""
    import tensorflow as tf

    n = tf.shape(images)[0]
    x = images * _uniform([n, 1, 1, 3], 0.92, 1.08) * _uniform([n, 1, 1, 1], 0.75, 1.25)
    mean = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    x = (x - mean) * _uniform([n, 1, 1, 1], 0.75, 1.3) + mean
    gray = tf.reduce_sum(x * tf.constant([0.299, 0.587, 0.114]), axis=-1, keepdims=True)
    x = (x - gray) * _uniform([n, 1, 1, 1], 0.7, 1.3) + gray
    x = tf.clip_by_value(x, 0.0, 255.0)
    return 255.0 * tf.pow(x / 255.0, tf.exp(_uniform([n, 1, 1, 1], -0.22, 0.22)))


def _finish(images):
    """Common end of both augmentations: colours, then a slight blur on one image in ten."""
    import tensorflow as tf

    images = colour_jitter(images)
    blurred = _uniform([tf.shape(images)[0], 1, 1, 1], 0, 1) < 0.1
    images = tf.where(blurred, tf.nn.avg_pool2d(images, 3, 1, "SAME"), images)
    return tf.ensure_shape(tf.clip_by_value(images, 0.0, 255.0), [None, IMG_SIZE, IMG_SIZE, 3])


def augment_photos(images):
    """Household photos keep their background: flip, rotation, zoom, shift, colours. uint8 in, float32 0..255 out."""
    import tensorflow as tf

    n = tf.shape(images)[0]
    centre = (IMG_SIZE - 1) / 2
    shift = 0.05 * IMG_SIZE
    placements = _placements(
        _uniform([n], 0.85, 1.2),
        _uniform([n], -0.94, 0.94),
        centre + _uniform([n], -shift, shift),
        centre + _uniform([n], -shift, shift),
        _uniform([n], 0, 1) < 0.5,
        SOURCE_SIZE,
        IMG_SIZE,
    )
    return _finish(_warp(tf.cast(images, tf.float32), placements, IMG_SIZE, "REFLECT"))


def paste_on_textures(images, masks, boxes, ready, textures, p_original: float = P_ORIGINAL, p_object: float = P_OBJECT):
    """TrashNet photos leave their white board. Each one is shown, at random:

    - as it is (p_original);
    - as its object, cut out with its mask, at a random size and angle on a texture (p_object, clean masks only);
    - as a four-sided piece of the photo on a texture (the rest: a photo filled by cardboard has no object to cut).

    images uint8 [n, 256, 256, 3], masks uint8 [n, 256, 256], boxes [n, 4] from mask_box, ready bool [n],
    textures uint8 [n, 192, 192, 3] -> float32 [n, 224, 224, 3] in 0..255.
    """
    import tensorflow as tf

    n = tf.shape(images)[0]
    centre = (CANVAS - 1) / 2
    draw = _uniform([n], 0, 1)
    original = draw < p_original
    alone = ~original & (draw < p_original + p_object) & ready

    # Where the photo goes on the canvas. An object the frame already cuts stays a close-up;
    # a whole one gets a random apparent size and is centred on its own box.
    box_x, box_y, box_side, cut = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3] > 0.5
    whole = alone & ~cut
    apparent = _uniform([n], 0.35, 0.95) / tf.maximum(box_side / SOURCE_SIZE, 0.05)
    zoom_alone = tf.clip_by_value(tf.where(cut, _uniform([n], 0.75, 1.25), apparent), 0.3, 2.5)
    zoom = tf.where(original, _uniform([n], 0.85, 1.2), tf.where(alone, zoom_alone, _uniform([n], 0.8, 1.3)))
    angle = tf.where(original, _uniform([n], -0.94, 0.94), _uniform([n], -math.pi, math.pi))
    shift = tf.where(original, 0.05, tf.where(alone, 0.12, 0.08)) * CANVAS
    middle = (SOURCE_SIZE - 1) / 2
    placements = _placements(
        zoom,
        angle,
        centre + _uniform([n], -1.0, 1.0) * shift,
        centre + _uniform([n], -1.0, 1.0) * shift,
        _uniform([n], 0, 1) < 0.5,
        SOURCE_SIZE,
        CANVAS,
        tf.where(whole, box_x, middle),
        tf.where(whole, box_y, middle),
    )
    photo = _warp(tf.cast(images, tf.float32), placements, CANVAS, "REFLECT")
    object_mask = _warp(tf.cast(masks, tf.float32)[..., None] / 255.0, placements, CANVAS, "CONSTANT")

    # The four-sided piece: a white square seen at an angle. The tilt is the projective part of the
    # transform, written so that the square keeps its size at its own centre.
    window_x = centre + _uniform([n], -0.1, 0.1) * CANVAS
    window_y = centre + _uniform([n], -0.1, 0.1) * CANVAS
    flat = _placements(
        _uniform([n], 0.45, 0.95), _uniform([n], -math.pi, math.pi), window_x, window_y, _uniform([n], 0, 1) < 0.5, 64, CANVAS
    )
    tilt = _uniform([n, 2], -0.35, 0.35) / CANVAS
    at_centre = 1.0 - tilt[:, 0] * window_x - tilt[:, 1] * window_y
    window_at = tf.concat([flat[:, :6], tilt], axis=1) / at_centre[:, None]
    window = _warp(tf.ones([n, 64, 64, 1]), window_at, CANVAS, "CONSTANT")

    as_original, as_object = original[:, None, None, None], alone[:, None, None, None]
    alpha = tf.where(as_original, 1.0, tf.where(as_object, object_mask, window))

    # The texture: its own colours, sometimes one plain colour lit from one side, sometimes out of focus, a random crop.
    background = colour_jitter(tf.cast(textures, tf.float32))
    plain = _uniform([n, 1, 1, 1], 0, 1) < 0.12
    across, down = tf.meshgrid(tf.linspace(-1.0, 1.0, TEXTURE_SIZE), tf.linspace(-1.0, 1.0, TEXTURE_SIZE))
    light = 1.0 + _uniform([n, 1, 1, 1], -0.25, 0.25) * across[None, :, :, None] + _uniform([n, 1, 1, 1], -0.25, 0.25) * down[None, :, :, None]
    background = tf.where(plain, _uniform([n, 1, 1, 3], 20.0, 245.0) * light, background)
    unfocused = _uniform([n, 1, 1, 1], 0, 1) < 0.25
    background = tf.where(unfocused, tf.nn.avg_pool2d(background, 5, 1, "SAME"), background)
    crop = _uniform([n], 1.0, 2.2)
    room = (crop - 1.0) / crop * CANVAS / 2
    background = _warp(
        background,
        _placements(
            crop,
            tf.floor(_uniform([n], 0, 4)) * (math.pi / 2) + _uniform([n], -0.3, 0.3),
            centre + _uniform([n], -1.0, 1.0) * room,
            centre + _uniform([n], -1.0, 1.0) * room,
            _uniform([n], 0, 1) < 0.5,
            TEXTURE_SIZE,
            CANVAS,
        ),
        CANVAS,
        "REFLECT",
    )

    # A soft shadow under what is pasted: the mask, blurred at low resolution and slightly shifted.
    shadow = tf.nn.avg_pool2d(alpha, 8, 8, "SAME")
    shadow = tf.roll(shadow, tf.cast(tf.round(_uniform([2], -0.04, 0.04) * CANVAS / 8), tf.int32), axis=[1, 2])
    shadow = tf.nn.avg_pool2d(tf.nn.avg_pool2d(shadow, 3, 1, "SAME"), 3, 1, "SAME")
    shadow = tf.image.resize(shadow, [CANVAS, CANVAS], method="bilinear")
    background = background * (1.0 - _uniform([n, 1, 1, 1], 0.0, 0.55) * shadow)

    pasted = alpha * photo + (1.0 - alpha) * background
    return _finish(tf.nn.avg_pool2d(pasted, 2, 2, "VALID"))


def textured_copies(cut: dict[str, np.ndarray], textures: np.ndarray, seed: int) -> tuple[np.ndarray, list[int]]:
    """Measurement set: every photo with a clean mask, its object pasted once on a held-out texture."""
    import tensorflow as tf

    chosen = np.flatnonzero(cut["ready"])
    tf.random.set_seed(seed)
    order = np.random.default_rng(seed).permutation(len(textures))
    copies = []
    for start in range(0, len(chosen), BATCH_SIZE):
        rows = chosen[start : start + BATCH_SIZE]
        backgrounds = textures[order[(start + np.arange(len(rows))) % len(textures)]]
        pasted = paste_on_textures(cut["images"][rows], cut["masks"][rows], cut["boxes"][rows], cut["ready"][rows], backgrounds, 0.0, 1.0)
        copies.append(np.round(pasted.numpy()).astype(np.uint8))
    return np.concatenate(copies), [int(y) for y in cut["labels"][chosen]]


def make_training_dataset(cut: dict[str, np.ndarray], household: tuple[np.ndarray, list[int]] | None, textures: np.ndarray):
    """Batches of augmented photos with one-hot labels, and the labels of one epoch (for the class weights).

    Each batch is half TrashNet photos (pasted on textures), half household photos (their own background).
    An epoch is one pass over the household photos: TrashNet, the smaller set, comes round about twice.
    Without household photos, an epoch is one pass over TrashNet.
    """
    import tensorflow as tf

    n_trashnet = len(cut["labels"])
    n_household = 0 if household is None else len(household[1])
    share = BATCH_SIZE if household is None else BATCH_SIZE // 2
    labels = list(cut["labels"])
    if household is not None:
        steps = math.ceil(n_household / (BATCH_SIZE - share))
        labels = list(np.resize(cut["labels"], steps * share)) + list(household[1])

    def one_hot(images, y):
        return images, tf.one_hot(y, len(CLASSES))

    trashnet = tf.data.Dataset.from_tensor_slices((cut["images"], cut["masks"], cut["boxes"], cut["ready"], cut["labels"]))
    trashnet = trashnet.shuffle(n_trashnet, seed=SEED)
    backgrounds = tf.data.Dataset.from_tensor_slices(textures).shuffle(len(textures), seed=SEED + 1).repeat()
    if household is not None:
        trashnet = trashnet.repeat()
    pasted = tf.data.Dataset.zip((trashnet.batch(share), backgrounds.batch(share))).map(
        lambda photo, texture: (paste_on_textures(photo[0], photo[1], photo[2], photo[3], texture[: tf.shape(photo[0])[0]]), photo[4]),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if household is None:
        return pasted.map(one_hot).prefetch(tf.data.AUTOTUNE), labels
    photos = tf.data.Dataset.from_tensor_slices((household[0], np.array(household[1])))
    photos = photos.shuffle(n_household, seed=SEED + 2).batch(BATCH_SIZE - share)
    photos = photos.map(lambda images, y: (augment_photos(images), y), num_parallel_calls=tf.data.AUTOTUNE)
    mixed = tf.data.Dataset.zip((photos, pasted)).map(
        lambda a, b: (tf.concat([a[0], b[0]], axis=0), tf.concat([a[1], tf.cast(b[1], a[1].dtype)], axis=0))
    )
    return mixed.map(one_hot).prefetch(tf.data.AUTOTUNE), labels


def build_model():
    """Raw pixels 0..255 in, softmax over CLASSES out; MobileNetV2 normalization is part of the model."""
    import keras

    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet", pooling="avg"
    )
    base.trainable = False
    x = base(x, training=False)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inputs, outputs, name="ecosnap"), base


def unfreeze_top(base, from_index: int) -> None:
    """Phase 2: the base's layers from `from_index` on become trainable, BatchNormalization excepted.

    A frozen BatchNormalization layer keeps its ImageNet statistics whatever the training flag.
    Keras 3.15 hands fit's training=True to the base despite base(x, training=False), and a
    trainable one then normalizes with the statistics of each batch of 32 photos.
    """
    import keras

    base.trainable = True
    for index, layer in enumerate(base.layers):
        layer.trainable = index >= from_index and not isinstance(layer, keras.layers.BatchNormalization)


def train(model, base, train_ds, validation, weights: dict[int, float], epochs: tuple[int, int]) -> list[dict]:
    """Phase 1: head only. Phase 2: the whole network, with a learning rate that decays to almost nothing."""
    import keras

    steps = int(train_ds.cardinality())

    def fit(learning_rate, n_epochs):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
            metrics=["accuracy"],
        )
        history = model.fit(train_ds, validation_data=validation, epochs=n_epochs, class_weight=weights, verbose=2)
        return history.history

    print("Phase 1: training the head, base frozen", flush=True)
    head = fit(HEAD_LR, epochs[0])
    unfreeze_top(base, FINE_TUNE_FROM)
    print(f"Phase 2: fine-tuning base layers from index {FINE_TUNE_FROM}", flush=True)
    fine = fit(keras.optimizers.schedules.CosineDecay(FINE_TUNE_LR, decay_steps=steps * epochs[1], alpha=0.02), epochs[1])
    return [head, fine]


def export_tflite(model, out_dir: Path, representative: np.ndarray) -> int:
    """Write ecosnap.tflite (int8) and ecosnap_dynamic.tflite; return the float .tflite size in bytes."""
    import tensorflow as tf

    with tempfile.TemporaryDirectory() as tmp:
        saved = str(Path(tmp) / "saved_model")
        model.export(saved, input_signature=[tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 3], tf.float32)], verbose=False)

        def convert(**options) -> bytes:
            converter = tf.lite.TFLiteConverter.from_saved_model(saved)
            for name, value in options.items():
                setattr(converter, name, value)
            return converter.convert()

        def representative_dataset():
            for image in representative:
                yield [image[None]]

        float_model = convert()
        dynamic_model = convert(optimizations=[tf.lite.Optimize.DEFAULT])
        int8_model = convert(optimizations=[tf.lite.Optimize.DEFAULT], representative_dataset=representative_dataset)
    (out_dir / "ecosnap.tflite").write_bytes(int8_model)
    (out_dir / "ecosnap_dynamic.tflite").write_bytes(dynamic_model)
    return len(float_model)


def measure(predict, halves: dict[str, tuple[np.ndarray, list[int]]]) -> dict:
    """Validation accuracy (it decides) and the full report on the test half (only reported)."""
    val_images, y_val = halves["val"]
    test_images, y_test = halves["test"]
    probabilities = predict(test_images)
    predicted = probabilities.argmax(axis=1)
    return {
        "val_accuracy": summarize_predictions(y_val, predict(val_images).argmax(axis=1))["accuracy"],
        "n": len(y_test),
        "bin_accuracy": bin_accuracy(y_test, predicted),
        **app_answers(probabilities, y_test),
        **summarize_predictions(y_test, predicted),
    }


def _draw_matrix(ax, matrix: np.ndarray, title: str) -> None:
    ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)


def save_figures(out_dir: Path, histories: list[dict], int8_summary: dict, household: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merged = {key: histories[0][key] + histories[1][key] for key in ("accuracy", "val_accuracy", "loss", "val_loss")}
    epochs = range(1, len(merged["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(epochs, merged[key], label="train (augmented)")
        ax.plot(epochs, merged[f"val_{key}"], label="validation")
        ax.axvline(len(histories[0]["accuracy"]) + 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle("EcoSnap: MobileNetV2 on TrashNet and household photos")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _draw_matrix(ax, np.array(int8_summary["confusion_matrix"]), f"Quantized model (int8) on the test set: {int8_summary['accuracy']:.1%}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if household is not None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        _draw_matrix(ax, np.array(household["confusion_matrix"]), f"Quantized model (int8) on household photos: {household['accuracy']:.1%}")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix_household.png", dpi=150)
        plt.close(fig)


def _summary_line(name: str, result: dict) -> str:
    return (
        f"{name}: validation {result['val_accuracy']:.1%}, test {result['accuracy']:.1%}, "
        f"right bin {result['bin_accuracy']:.1%} ({result['n']} test photos)"
    )


def first_per_class(items: Sequence[tuple[Path, int]], per_class: int) -> list[tuple[Path, int]]:
    seen: Counter = Counter()
    kept = []
    for path, label in items:
        if seen[label] < per_class:
            kept.append((path, label))
            seen[label] += 1
    return kept


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train, export and evaluate the EcoSnap model.")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data", help="datasets folder")
    parser.add_argument("--smoke", action="store_true", help="tiny run that only checks the code end to end")
    parser.add_argument("--evaluate", type=Path, help="measure this .tflite file on every test set instead of training")
    args = parser.parse_args(argv)

    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    args.data.mkdir(parents=True, exist_ok=True)
    split = stratified_split(fetch_trashnet(args.data))
    if args.smoke:
        split = {part: first_per_class(items, SMOKE[part]) for part, items in split.items()}
        epochs, n_representative = (SMOKE["epochs"], SMOKE["epochs"]), SMOKE["representative"]
        textures, held_out_textures = smoke_textures(SMOKE["textures"])
        household = None
    else:
        epochs, n_representative = (HEAD_EPOCHS, FINE_TUNE_EPOCHS), N_REPRESENTATIVE
        textures, held_out_textures = fetch_textures(args.data)
        household = fetch_household(args.data)
    print({part: len(items) for part, items in split.items()}, flush=True)

    # Validation decides whether to train again and which run to keep; test is only reported.
    trashnet = {part: (load_images(split[part]), [label for _, label in split[part]]) for part in ("val", "test")}
    # Everything but the plain TrashNet photos: {name: {"val": (images, labels), "test": (images, labels)}}.
    field = {
        "textured": {
            part: textured_copies(cut_outs(split[part], args.data), held_out_textures, SEED + index)
            for index, part in enumerate(("val", "test"))
        }
    }
    if household is not None:
        field["household"] = {part: household[part] for part in ("val", "test")}
        field["bower"] = fetch_bower(args.data)
        field["realwaste"] = fetch_realwaste(args.data)

    def measure_tflite(path: Path) -> dict:
        return {
            "size_bytes": path.stat().st_size,
            "trashnet": measure(lambda images: tflite_predict(path, images), trashnet),
            "field": {name: measure(lambda images: tflite_predict(path, images), halves) for name, halves in field.items()},
        }

    if args.evaluate is not None:
        report = {"model": args.evaluate.name, "smoke": args.smoke, **measure_tflite(args.evaluate)}
        (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        for name, result in {"trashnet": report["trashnet"], **report["field"]}.items():
            print(_summary_line(name, result))
        return

    cut = cut_outs(split["train"], args.data)
    train_ds, train_labels = make_training_dataset(cut, None if household is None else household["train"], textures)
    validation_images = trashnet["val"][0] if household is None else np.concatenate([trashnet["val"][0], field["household"]["val"][0]])
    validation_labels = trashnet["val"][1] + ([] if household is None else field["household"]["val"][1])
    validation = (validation_images, np.eye(len(CLASSES), dtype=np.float32)[validation_labels])

    model, base = build_model()
    histories = train(model, base, train_ds, validation, class_weights(train_labels), epochs)

    # What the quantizer sees: training photos of both kinds, without augmentation.
    rng = random.Random(SEED)
    representative = load_images(rng.sample(split["train"], min(n_representative // 2, len(split["train"]))))
    if household is not None:
        from PIL import Image

        rows = rng.sample(range(len(household["train"][1])), n_representative // 2)
        shrunk = [Image.fromarray(household["train"][0][row]).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS) for row in rows]
        representative = np.concatenate([representative, np.stack(shrunk).astype(np.float32)])
    float_size = export_tflite(model, args.out, representative)

    def keras_accuracy(images, y):
        return summarize_predictions(y, model.predict(images, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1))["accuracy"]

    results = {kind: measure_tflite(args.out / name) for kind, name in (("int8", "ecosnap.tflite"), ("dynamic", "ecosnap_dynamic.tflite"))}

    vectors = {"patterns": list(PATTERNS)}
    for kind, name in (("int8", "ecosnap.tflite"), ("dynamic", "ecosnap_dynamic.tflite")):
        vectors[kind] = {
            p: [round(float(v), 6) for v in tflite_predict(args.out / name, make_pattern(p)[None])[0]] for p in PATTERNS
        }

    metrics = {
        "smoke": args.smoke,
        "classes": list(CLASSES),
        "split": {**{part: len(items) for part, items in split.items()}, "seed": SEED},
        "household_split": None if household is None else {part: len(labels) for part, (_, labels) in household.items()},
        "pasted": {
            "textures": len(textures),
            "clean_masks": {cls: int(cut["ready"][cut["labels"] == i].sum()) for i, cls in enumerate(CLASSES)},
        },
        "params": model.count_params(),
        "float_tflite_size_bytes": float_size,
        "keras_float": {"val_accuracy": keras_accuracy(*trashnet["val"]), "accuracy": keras_accuracy(*trashnet["test"])},
        "tflite_int8": {"size_bytes": results["int8"]["size_bytes"], **results["int8"]["trashnet"]},
        "tflite_dynamic": {"size_bytes": results["dynamic"]["size_bytes"], **results["dynamic"]["trashnet"]},
        "field_int8": results["int8"]["field"],
        "field_dynamic": results["dynamic"]["field"],
        "versions": {"tensorflow": tf.__version__, "keras": keras.__version__, "python": platform.python_version()},
    }
    (args.out / "labels.json").write_text(json.dumps(list(CLASSES)) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "selftest_vectors.json").write_text(json.dumps(vectors, indent=2) + "\n")
    save_figures(args.out, histories, metrics["tflite_int8"], metrics["field_int8"].get("household"))

    int8, dynamic = metrics["tflite_int8"], metrics["tflite_dynamic"]
    print(
        f"Validation accuracy: Keras {metrics['keras_float']['val_accuracy']:.1%}, "
        f"int8 {int8['val_accuracy']:.1%}, dynamic {dynamic['val_accuracy']:.1%}"
    )
    print(
        f"Test accuracy: Keras {metrics['keras_float']['accuracy']:.1%}, "
        f"int8 {int8['accuracy']:.1%} ({int8['size_bytes'] / 1e6:.2f} MB), "
        f"dynamic {dynamic['accuracy']:.1%} ({dynamic['size_bytes'] / 1e6:.2f} MB), "
        f"float {float_size / 1e6:.2f} MB"
    )
    for name, result in metrics["field_int8"].items():
        print("int8 on " + _summary_line(name, result))
    print(f"EcoSnap: done, outputs in {args.out}")


if __name__ == "__main__":
    main()
