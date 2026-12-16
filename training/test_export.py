"""Checks the files written by ecosnap_train.py (smoke run by default, Colab run via ECOSNAP_OUT)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ecosnap_train import CLASSES, make_pattern, tflite_predict

# tf.lite.Interpreter is the plan's fallback when ai_edge_litert is not installed.
pytestmark = pytest.mark.filterwarnings("ignore:.*tf.lite.Interpreter is deprecated:UserWarning")

# The int8 model quantizes its softmax output in steps of 1/256, so its 6 outputs
# can miss a sum of 1 by about 6 * 1/512; the dynamic model keeps float activations.
SUM_TOLERANCE = {"ecosnap.tflite": 0.02, "ecosnap_dynamic.tflite": 1e-3}


@pytest.fixture(scope="module")
def out_dir() -> Path:
    return Path(os.environ.get("ECOSNAP_OUT", Path(__file__).parent / "outputs-smoke"))


@pytest.mark.parametrize("name", ["ecosnap.tflite", "ecosnap_dynamic.tflite"])
def test_model_io_contract(out_dir, name):
    probs = tflite_predict(out_dir / name, make_pattern("gray")[None])
    assert probs.shape == (1, 6) and probs.dtype == np.float32
    assert probs.sum() == pytest.approx(1.0, abs=SUM_TOLERANCE[name])


def test_int8_model_is_under_4_mb(out_dir):
    assert (out_dir / "ecosnap.tflite").stat().st_size < 4_000_000


def test_labels_and_metrics(out_dir):
    assert json.loads((out_dir / "labels.json").read_text()) == list(CLASSES)
    m = json.loads((out_dir / "metrics.json").read_text())
    assert {"smoke", "split", "params", "keras_float", "tflite_int8", "tflite_dynamic", "versions"} <= m.keys()
    assert len(m["tflite_int8"]["confusion_matrix"]) == 6
    # Whether to train again, and which run to keep, is decided on validation figures, never on test ones.
    for kind in ("keras_float", "tflite_int8", "tflite_dynamic"):
        assert 0 <= m[kind]["val_accuracy"] <= 1, kind


def test_selftest_vectors_match_the_interpreter(out_dir):
    v = json.loads((out_dir / "selftest_vectors.json").read_text())
    for kind, file in [("int8", "ecosnap.tflite"), ("dynamic", "ecosnap_dynamic.tflite")]:
        for p in v["patterns"]:
            got = tflite_predict(out_dir / file, make_pattern(p)[None])[0]
            assert got == pytest.approx(v[kind][p], abs=0.01)


def test_metrics_also_measure_photos_off_the_white_board(out_dir):
    m = json.loads((out_dir / "metrics.json").read_text())
    for kind in ("field_int8", "field_dynamic"):
        textured = m[kind]["textured"]
        assert textured["n"] > 0 and len(textured["confusion_matrix"]) == 6
        assert 0 <= textured["val_accuracy"] <= 1 and 0 <= textured["bin_accuracy"] <= 1
        assert 0 <= textured["not_sure"] <= 1 and 0 <= textured["named_wrong"] <= 1
