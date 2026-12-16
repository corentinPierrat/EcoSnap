import http.server
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from ecosnap_train import (
    CLASSES,
    EXPECTED_COUNTS,
    UNSURE_BELOW,
    app_answers,
    augment_photos,
    bin_accuracy,
    bower_label,
    class_weights,
    confusion_matrix,
    download,
    held_out_half,
    list_household,
    list_images,
    look_alikes,
    make_pattern,
    make_training_dataset,
    mask_box,
    paste_on_textures,
    paste_ready,
    photo_square,
    realwaste_sample,
    split_groups,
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
    # A measurement set may have no photo of a class (Bower has no trash): no accuracy to report for it.
    assert summarize_predictions([0, 1], [0, 2])["per_class_accuracy"]["trash"] is None


def test_bin_accuracy_only_separates_trash_from_recyclables():
    # Cardboard taken for paper still goes to the Recyclable bin; trash taken for paper, or glass for trash, does not.
    assert bin_accuracy([0, 5, 5, 1], [3, 3, 5, 5]) == pytest.approx(0.5)


def test_app_answers_follow_the_threshold_of_the_app():
    # 0.9 for the right class: named right. 0.55: "Not sure". 0.8 for a wrong class: named wrong.
    probabilities = np.array([[0.9, 0.1, 0, 0, 0, 0], [0.55, 0.45, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0]])
    assert app_answers(probabilities, [0, 0, 0]) == pytest.approx({"not_sure": 1 / 3, "named_wrong": 1 / 3})
    app_threshold = re.search(r"UNSURE_THRESHOLD = ([0-9.]+);", (Path(__file__).parents[1] / "site/js/results.js").read_text())
    assert float(app_threshold.group(1)) == UNSURE_BELOW


def test_household_photos_get_their_class_from_the_folder_number():
    names = [
        "garbage40/garbage_dict.json",
        "garbage40/train/30/",
        "garbage40/train/30/img_1.jpg",
        "garbage40/train/7/img_2.jpg",  # a class that is none of EcoSnap's materials
        "garbage40/val/0/img_3.jpg",
        "garbage40/test/36/img_4.jpg",
        "__MACOSX/garbage40/train/30/._img_1.jpg",
    ]
    assert list_household(names) == [
        ("garbage40/test/36/img_4.jpg", CLASSES.index("plastic")),
        ("garbage40/train/30/img_1.jpg", CLASSES.index("cardboard")),
        ("garbage40/val/0/img_3.jpg", CLASSES.index("trash")),
    ]


def test_look_alikes_group_copies_of_a_photo_and_nothing_else():
    rng = np.random.default_rng(0)
    photos = rng.integers(0, 256, (4, 8, 8, 3), dtype=np.uint8).repeat(32, axis=1).repeat(32, axis=2)  # 256 px, large patches
    compressed_again = np.clip(photos[1].astype(int) + rng.integers(-6, 7, photos[1].shape), 0, 255).astype(np.uint8)
    cropped_a_little = np.roll(photos[2], 2, axis=1)
    groups = look_alikes(np.concatenate([photos, compressed_again[None], cropped_a_little[None]]))
    assert groups == [0, 1, 2, 3, 1, 2]


def test_split_groups_is_stratified_and_never_separates_a_group():
    labels = [row % 6 for row in range(600)]
    groups = list(range(600))
    for first in range(0, 180, 18):  # ten groups of three look-alikes, all in class 0
        groups[first + 6] = groups[first + 12] = first
    split = split_groups(groups, labels)
    rows = [row for part in split.values() for row in part]
    assert sorted(rows) == list(range(600))
    side = {row: part for part, part_rows in split.items() for row in part_rows}
    assert all(side[row] == side[groups[row]] for row in range(600))
    for label in range(6):
        sizes = {part: sum(labels[row] == label for row in part_rows) for part, part_rows in split.items()}
        assert abs(sizes["train"] - 70) <= 3 and abs(sizes["val"] - 15) <= 3 and abs(sizes["test"] - 15) <= 3, sizes
    assert split == split_groups(groups, labels) and split != split_groups(groups, labels, seed=1)


def test_bower_photo_gets_one_material_or_is_dropped():
    assert bower_label([("Metal", "Can")]) == CLASSES.index("metal")
    assert bower_label([("Plastic - Hard", "Bottle"), ("Plastic - Other", "Bottle")]) == CLASSES.index("plastic")
    assert bower_label([("Glass - Coloured", "Bottle"), ("Metal", "Lid/Cap")]) == CLASSES.index("glass")
    assert bower_label([("Metal", "Lid/Cap")]) == CLASSES.index("metal")  # alone, the cap is the object
    assert bower_label([("Metal", "Can"), ("Fiber - Paper", "Other")]) is None
    assert bower_label([("Plastic - Soft", "Bag")]) is None


def test_measurement_photos_are_split_in_two_by_their_hash():
    assert held_out_half("9e3c") == "val" and held_out_half("9e3d") == "test"


def test_realwaste_sample_is_fixed_and_balanced():
    sample = realwaste_sample()
    assert sample == realwaste_sample() and len({name for name, _, _ in sample}) == 780
    for label in range(len(CLASSES)):
        halves = [half for _, y, half in sample if y == label]
        assert halves.count("val") == halves.count("test") == 65
    assert sample[0][0].startswith("Cardboard_") and sample[-1][0].startswith("Miscellaneous Trash_")


def board_photo(size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """A light, smooth board with a coloured square in the middle, and the mask of the square."""
    image = np.full((size, size, 3), 200, np.uint8)
    image[20:44, 20:44] = (40, 90, 160)
    mask = np.zeros((size, size), np.uint8)
    mask[20:44, 20:44] = 255
    return image, mask


def test_paste_ready_wants_one_object_on_the_white_board():
    image, mask = board_photo()
    assert paste_ready(image, mask)
    assert not paste_ready(image, np.zeros_like(mask))  # nothing found
    assert not paste_ready(image, np.full_like(mask, 255))  # the photo is filled by its material
    noise = np.random.default_rng(0).integers(0, 256, image.shape, dtype=np.uint8)
    assert not paste_ready(noise, mask)  # what the mask leaves out is not the board


def test_mask_box_measures_the_object_and_sees_when_the_frame_cuts_it():
    _, mask = board_photo()
    assert mask_box(mask) == (31.5, 31.5, 24.0, False)
    mask[:, :30] = 255
    assert mask_box(mask)[3] is True


def test_photo_square_crops_the_centre_and_follows_the_exif_orientation(tmp_path):
    from PIL import Image

    wide = np.zeros((40, 80, 3), np.uint8)
    wide[:, 20:60] = 255  # the centred square is white, the sides are black
    Image.fromarray(wide).save(tmp_path / "wide.png")
    square = photo_square(tmp_path / "wide.png", 20)
    assert square.shape == (20, 20, 3) and square.dtype == np.uint8 and square.min() == 255
    assert np.array_equal(photo_square((tmp_path / "wide.png").read_bytes(), 20), square)

    # A phone held upright stores a landscape image and the rotation to apply (orientation 6: a quarter turn clockwise).
    stored = np.zeros((20, 40, 3), np.uint8)
    stored[:, 20:30] = 255
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(stored).save(tmp_path / "upright.jpg", exif=exif, quality=95)
    upright = photo_square(tmp_path / "upright.jpg", 20)
    assert upright[:8].mean() < 40 and upright[12:].mean() > 215  # white band at the bottom, not on the right


class Files(http.server.BaseHTTPRequestHandler):
    """Serves one file and honours Range requests, like the servers the datasets come from."""

    content = bytes(range(256)) * 40
    ranges: list[str | None] = []

    def do_GET(self):
        asked = self.headers.get("Range")
        self.ranges.append(asked)
        body = self.content[int(asked.removeprefix("bytes=").rstrip("-")) :] if asked else self.content
        self.send_response(206 if asked else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def file_url(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")  # the test server is local: never through a proxy
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/file.bin"
    server.shutdown()
    server.server_close()


def test_download_resumes_a_transfer_that_was_cut(tmp_path, file_url):
    (tmp_path / "file.bin.part").write_bytes(Files.content[:1000])
    assert download(file_url, tmp_path / "file.bin").read_bytes() == Files.content
    assert Files.ranges[-1] == "bytes=1000-"
    assert not (tmp_path / "file.bin.part").exists()
    requests = len(Files.ranges)
    download(file_url, tmp_path / "file.bin")
    assert len(Files.ranges) == requests  # already there: nothing is asked again


def test_download_refuses_unexpected_content(tmp_path, file_url):
    with pytest.raises(SystemExit):
        download(file_url, tmp_path / "file.bin", sha256="0" * 64)
    assert not (tmp_path / "file.bin").exists()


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


def board_photos(n: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TrashNet-like photos at the training size: a red square on a white board, its mask and its box."""
    photos = np.full((n, 256, 256, 3), 235, np.uint8)
    photos[:, 96:160, 96:160] = (200, 30, 30)
    masks = np.zeros((n, 256, 256), np.uint8)
    masks[:, 96:160, 96:160] = 255
    return photos, masks, np.array([mask_box(mask) for mask in masks], np.float32)


def test_pasting_replaces_the_board_and_keeps_the_object():
    tf = pytest.importorskip("tensorflow")
    tf.random.set_seed(0)
    photos, masks, boxes = board_photos()
    blue = np.zeros((8, 192, 192, 3), np.uint8)
    blue[..., 2] = 200

    def share(images, of) -> float:
        images = images.numpy()
        assert images.shape == (8, 224, 224, 3) and images.dtype == np.float32
        assert 0 <= images.min() and images.max() <= 255
        return float(of(images).mean())

    def board(x):
        return x.min(-1) > 120

    def red(x):
        return (x[..., 0] > 60) & (x[..., 0] > 2 * x[..., 2])

    clean, unclean = np.ones(8, bool), np.zeros(8, bool)
    kept = paste_on_textures(photos, masks, boxes, clean, blue, p_original=1.0)
    alone = paste_on_textures(photos, masks, boxes, clean, blue, p_original=0.0, p_object=1.0)
    piece = paste_on_textures(photos, masks, boxes, unclean, blue, p_original=0.0, p_object=1.0)
    assert share(kept, board) > 0.5
    assert share(alone, board) < 0.2 and share(alone, red) > 0.03
    assert 0.05 < share(piece, board) < 0.9  # without a clean mask, a piece of the photo comes with its board


def test_training_batches_mix_trashnet_and_household_photos():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(0)
    photos, masks, boxes = board_photos(40)
    cut = {"images": photos, "masks": masks, "boxes": boxes, "ready": np.ones(40, bool), "labels": np.arange(40) % 5}
    household = (rng.integers(0, 256, (120, 256, 256, 3), dtype=np.uint8), [CLASSES.index("trash")] * 120)
    textures = rng.integers(0, 256, (4, 192, 192, 3), dtype=np.uint8)

    assert augment_photos(household[0][:3]).shape == (3, 224, 224, 3)
    dataset, labels = make_training_dataset(cut, household, textures)
    assert int(dataset.cardinality()) == 8  # an epoch is one pass over the 120 household photos, 16 per batch
    assert len(labels) == 8 * 16 + 120  # what an epoch shows: TrashNet comes round three times
    images, one_hot = next(iter(dataset))
    assert images.shape == (32, 224, 224, 3) and one_hot.shape == (32, 6)
    assert one_hot.numpy()[:, CLASSES.index("trash")].sum() == 16  # half of each batch is household photos

    alone, labels = make_training_dataset(cut, None, textures)
    assert len(labels) == 40 and [len(y) for _, y in alone] == [32, 8]
