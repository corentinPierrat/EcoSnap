from pathlib import Path

import numpy as np
import pytest

from ecosnap_train import (
    CLASSES,
    EXPECTED_COUNTS,
    class_weights,
    confusion_matrix,
    list_images,
    make_pattern,
    stratified_split,
    summarize_predictions,
    unfreeze_top,
)


def make_fake_tree(tmp_path: Path, counts: dict[str, int]) -> None:
    """Empty files laid out like the TrashNet zip, with the junk it ships."""
    for cls, n in counts.items():
        d = tmp_path / "dataset-resized" / cls
        d.mkdir(parents=True)
        for i in range(1, n + 1):
            (d / f"{cls}{i}.jpg").touch()
    junk = tmp_path / "__MACOSX" / "dataset-resized" / "glass"
    junk.mkdir(parents=True)
    (junk / "._glass1.jpg").touch()
    (tmp_path / "dataset-resized" / ".DS_Store").touch()
    (tmp_path / "dataset-resized" / "glass" / "._glass1.jpg").touch()


def test_list_images_finds_classes_in_order_and_ignores_junk(tmp_path):
    make_fake_tree(tmp_path, {c: 3 for c in CLASSES})
    found = list_images(tmp_path)
    assert list(found) == list(CLASSES)
    assert all(len(v) == 3 for v in found.values())
    assert not any("__MACOSX" in str(p) or p.name.startswith(".") for v in found.values() for p in v)
    assert all(v == sorted(v) for v in found.values())


def test_split_is_disjoint_complete_and_stratified(tmp_path):
    make_fake_tree(tmp_path, EXPECTED_COUNTS)
    split = stratified_split(list_images(tmp_path))
    paths = [p for part in split.values() for p, _ in part]
    assert len(paths) == len(set(paths)) == 2527
    for cls, n in EXPECTED_COUNTS.items():
        i = CLASSES.index(cls)
        sizes = {k: sum(1 for _, y in v if y == i) for k, v in split.items()}
        assert abs(sizes["train"] - 0.70 * n) <= 1
        assert abs(sizes["val"] - 0.15 * n) <= 1
        assert abs(sizes["test"] - 0.15 * n) <= 1


def test_split_is_deterministic_for_a_seed(tmp_path):
    make_fake_tree(tmp_path, EXPECTED_COUNTS)
    found = list_images(tmp_path)
    assert stratified_split(found) == stratified_split(found)
    assert stratified_split(found, seed=1)["test"] != stratified_split(found)["test"]


def test_class_weights_are_balanced():
    assert class_weights([0, 1, 2, 2], n_classes=3) == pytest.approx({0: 4 / 3, 1: 4 / 3, 2: 2 / 3})


def test_confusion_matrix_rows_are_true_labels():
    assert confusion_matrix([0, 0, 1, 2], [0, 1, 1, 1], n_classes=3) == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0], n_classes=3)


def test_summarize_predictions():
    s = summarize_predictions([0, 0, 1, 2, 3, 4, 5, 5], [0, 1, 1, 2, 3, 4, 5, 0])
    assert s["accuracy"] == pytest.approx(6 / 8)
    assert s["per_class_accuracy"]["cardboard"] == pytest.approx(0.5)
    assert s["per_class_accuracy"]["trash"] == pytest.approx(0.5)
    assert s["confusion_matrix"][5][0] == 1


def test_patterns_follow_the_shared_definition():
    g = make_pattern("gradient")
    assert g.shape == (224, 224, 3) and g.dtype == np.float32
    assert g[0, 223, 0] == pytest.approx(255) and g[223, 0, 1] == pytest.approx(255) and g[5, 7, 2] == 128
    c = make_pattern("checker")
    assert c[0, 0, 0] == 255 and c[0, 32, 0] == 0 and c[32, 32, 1] == 255
    assert (make_pattern("gray") == 128).all()
    with pytest.raises(ValueError):
        make_pattern("noise")


def test_phase_two_keeps_batch_norm_on_imagenet_statistics():
    # Keras 3.15 (Colab) hands fit's training=True to the base despite base(x, training=False):
    # a trainable BatchNormalization layer would then normalize with the statistics of each batch.
    keras = pytest.importorskip("keras")
    base = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights=None, pooling="avg")
    unfreeze_top(base, 60)
    x = np.random.default_rng(0).uniform(-1, 1, (4, 96, 96, 3)).astype("float32")
    statistics = [keras.ops.convert_to_numpy(v).copy() for v in base.non_trainable_variables]

    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(base(x, training=True)), keras.ops.convert_to_numpy(base(x, training=False))
    )
    for variable, before in zip(base.non_trainable_variables, statistics):
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(variable), before)
    trained = [index for index, layer in enumerate(base.layers) if layer.trainable_weights]
    assert trained and min(trained) >= 60
