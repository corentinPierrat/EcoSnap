"""EcoSnap training: MobileNetV2 on TrashNet, exported to a quantized .tflite.

Pure helpers live at module level and never import TensorFlow, so they can be
tested quickly and the file can be embedded as-is in the Colab notebook.
"""

import argparse
import json
import platform
import random
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CLASSES: tuple[str, ...] = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED_COUNTS = {"cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137}
SEED = 42
IMG_SIZE = 224

DATA_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
BATCH_SIZE = 32
HEAD_EPOCHS, HEAD_LR = 15, 1e-3
FINE_TUNE_EPOCHS, FINE_TUNE_LR = 25, 1e-5
FINE_TUNE_FROM = 60  # base layers from this index on are trained in phase 2, BatchNormalization excepted
PATIENCE = 4
N_REPRESENTATIVE = 200
SMOKE = {"train": 12, "val": 4, "test": 4, "epochs": 1, "representative": 16}
PATTERNS = ("gray", "gradient", "checker")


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


# --- TensorFlow pipeline (TensorFlow is imported inside functions only) ---


def tflite_predict(model_path: Path, batch: np.ndarray) -> np.ndarray:
    """Run a .tflite model image by image: [N, 224, 224, 3] float32 -> [N, 6] probabilities."""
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
    for image in np.asarray(batch, dtype=np.float32):
        interpreter.set_tensor(input_index, image[None])
        interpreter.invoke()
        probs.append(interpreter.get_tensor(output_index)[0].copy())
    return np.stack(probs).astype(np.float32)


def fetch_trashnet(data_dir: Path) -> dict[str, list[Path]]:
    """Download and unzip TrashNet once, then check the class counts."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "dataset-resized.zip"
    if not archive.exists():
        print(f"Downloading TrashNet from {DATA_URL}", flush=True)
        partial = data_dir / "dataset-resized.zip.part"
        urllib.request.urlretrieve(DATA_URL, partial)
        partial.rename(archive)
    if not (data_dir / "dataset-resized").exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    files = list_images(data_dir)
    counts = {cls: len(paths) for cls, paths in files.items()}
    if counts != EXPECTED_COUNTS:
        sys.exit(
            f"TrashNet: expected {EXPECTED_COUNTS}, found {counts} in {data_dir}. "
            f"Delete {data_dir / 'dataset-resized'} (and the zip if it is damaged), then run again."
        )
    return files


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


def make_augmentation():
    import keras

    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.15),
            keras.layers.RandomZoom(0.15),
            keras.layers.RandomContrast(0.2),
            keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
        ],
        name="augmentation",
    )


def make_dataset(items: Sequence[tuple[Path, int]], training: bool):
    """Batched tf.data pipeline; augmentation only for training, never inside the model."""
    import tensorflow as tf

    paths = [str(path) for path, _ in items]
    labels = [label for _, label in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(items), seed=SEED)
    ds = ds.batch(BATCH_SIZE)
    if training:
        augment = make_augmentation()
        ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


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


def train(model, base, train_ds, val_ds, weights: dict[int, float], epochs: tuple[int, int]) -> list[dict]:
    """Phase 1: head only. Phase 2: fine-tune the top of the base with a small learning rate."""
    import keras

    def fit(learning_rate, n_epochs):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE, restore_best_weights=True)
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=n_epochs, class_weight=weights, callbacks=[stop], verbose=2
        )
        return history.history

    print("Phase 1: training the head, base frozen", flush=True)
    head = fit(HEAD_LR, epochs[0])
    unfreeze_top(base, FINE_TUNE_FROM)
    print(f"Phase 2: fine-tuning base layers from index {FINE_TUNE_FROM}", flush=True)
    fine = fit(FINE_TUNE_LR, epochs[1])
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


def save_figures(out_dir: Path, histories: list[dict], int8_summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merged = {key: histories[0][key] + histories[1][key] for key in ("accuracy", "val_accuracy", "loss", "val_loss")}
    epochs = range(1, len(merged["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(epochs, merged[key], label="train")
        ax.plot(epochs, merged[f"val_{key}"], label="validation")
        ax.axvline(len(histories[0]["accuracy"]) + 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle("EcoSnap: MobileNetV2 on TrashNet")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    matrix = np.array(int8_summary["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Quantized model (int8) on the test set: {int8_summary['accuracy']:.1%}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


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
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data", help="TrashNet folder")
    parser.add_argument("--smoke", action="store_true", help="tiny run that only checks the code end to end")
    args = parser.parse_args(argv)

    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    split = stratified_split(fetch_trashnet(args.data))
    if args.smoke:
        split = {part: first_per_class(items, SMOKE[part]) for part, items in split.items()}
        epochs, n_representative = (SMOKE["epochs"], SMOKE["epochs"]), SMOKE["representative"]
    else:
        epochs, n_representative = (HEAD_EPOCHS, FINE_TUNE_EPOCHS), N_REPRESENTATIVE
    print({part: len(items) for part, items in split.items()}, flush=True)

    model, base = build_model()
    weights = class_weights([label for _, label in split["train"]])
    histories = train(
        model, base, make_dataset(split["train"], True), make_dataset(split["val"], False), weights, epochs
    )

    representative_items = random.Random(SEED).sample(split["train"], min(n_representative, len(split["train"])))
    float_size = export_tflite(model, args.out, load_images(representative_items))

    # Validation decides whether to train again and which run to keep; test is only reported.
    val_images = load_images(split["val"])
    y_val = [label for _, label in split["val"]]
    test_images = load_images(split["test"])
    y_test = [label for _, label in split["test"]]

    def keras_accuracy(images, y):
        return summarize_predictions(y, model.predict(images, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1))["accuracy"]

    results = {}
    for kind, name in (("int8", "ecosnap.tflite"), ("dynamic", "ecosnap_dynamic.tflite")):
        path = args.out / name
        results[kind] = {
            "size_bytes": path.stat().st_size,
            "val_accuracy": summarize_predictions(y_val, tflite_predict(path, val_images).argmax(axis=1))["accuracy"],
            **summarize_predictions(y_test, tflite_predict(path, test_images).argmax(axis=1)),
        }

    vectors = {"patterns": list(PATTERNS)}
    for kind, name in (("int8", "ecosnap.tflite"), ("dynamic", "ecosnap_dynamic.tflite")):
        vectors[kind] = {
            p: [round(float(v), 6) for v in tflite_predict(args.out / name, make_pattern(p)[None])[0]] for p in PATTERNS
        }

    metrics = {
        "smoke": args.smoke,
        "classes": list(CLASSES),
        "split": {**{part: len(items) for part, items in split.items()}, "seed": SEED},
        "params": model.count_params(),
        "float_tflite_size_bytes": float_size,
        "keras_float": {"val_accuracy": keras_accuracy(val_images, y_val), "accuracy": keras_accuracy(test_images, y_test)},
        "tflite_int8": results["int8"],
        "tflite_dynamic": results["dynamic"],
        "versions": {"tensorflow": tf.__version__, "keras": keras.__version__, "python": platform.python_version()},
    }
    (args.out / "labels.json").write_text(json.dumps(list(CLASSES)) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "selftest_vectors.json").write_text(json.dumps(vectors, indent=2) + "\n")
    save_figures(args.out, histories, results["int8"])

    print(
        f"Validation accuracy: Keras {metrics['keras_float']['val_accuracy']:.1%}, "
        f"int8 {results['int8']['val_accuracy']:.1%}, dynamic {results['dynamic']['val_accuracy']:.1%}"
    )
    print(
        f"Test accuracy: Keras {metrics['keras_float']['accuracy']:.1%}, "
        f"int8 {results['int8']['accuracy']:.1%} ({results['int8']['size_bytes'] / 1e6:.2f} MB), "
        f"dynamic {results['dynamic']['accuracy']:.1%} ({results['dynamic']['size_bytes'] / 1e6:.2f} MB), "
        f"float {float_size / 1e6:.2f} MB"
    )
    print(f"EcoSnap: done, outputs in {args.out}")


if __name__ == "__main__":
    main()
