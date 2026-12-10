"""Generate ecosnap_training.ipynb, the Colab notebook that embeds ecosnap_train.py.

Run it again after any change to ecosnap_train.py: test_notebook.py fails while the
notebook is out of date.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

INTRO = """\
# EcoSnap: training the waste classifier

This notebook retrains MobileNetV2 on TrashNet (6 classes: cardboard, glass, metal, paper, plastic, trash), \
exports a quantized TensorFlow Lite model and measures it on the held-out test set. It runs end to end without any input.

1. **Runtime > Change runtime type > T4 GPU** (the notebook asks for one: check that it is selected).
2. **Runtime > Run all**.
3. The results zip (`ecosnap_outputs.zip`) downloads at the end. If the browser blocks it, open the Files panel \
(folder icon on the left) and download it from there.

The third cell writes the training script to disk: it is the same file as `training/ecosnap_train.py` in the repository.
"""

CHECK_GPU = """\
!nvidia-smi -L || echo "No GPU: Runtime > Change runtime type > T4 GPU"
import tensorflow as tf
print("TensorFlow", tf.__version__)
"""

TRAIN = "!python ecosnap_train.py --out outputs\n"

RESULTS = """\
import json
from IPython.display import Image, display

display(Image("outputs/training_curves.png"))
display(Image("outputs/confusion_matrix.png"))
m = json.load(open("outputs/metrics.json"))
print(f"Validation set: {m['split']['val']} images, decides whether to train again and which run to keep.")
print(f"Test set: {m['split']['test']} images, only reported.")
for title, key in (("Keras, float         ", "keras_float"), ("TFLite int8 (the app)", "tflite_int8"), ("TFLite dynamic range ", "tflite_dynamic")):
    r = m[key]
    size = m["float_tflite_size_bytes"] if key == "keras_float" else r["size_bytes"]
    print(f"{title}  validation {r['val_accuracy']:.1%}  test {r['accuracy']:.1%}  .tflite {size / 1e6:.2f} MB")
print("Per class on the test set (int8):")
for cls, accuracy in m["tflite_int8"]["per_class_accuracy"].items():
    print(f"  {cls:<10} {accuracy:.1%}")
"""

DOWNLOAD = """\
!zip -r ecosnap_outputs.zip outputs
from google.colab import files
files.download("ecosnap_outputs.zip")
"""


def _cell(cell_type: str, source: str) -> dict:
    cell = {"cell_type": cell_type, "metadata": {}, "source": source.splitlines(keepends=True)}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(module_path: Path) -> dict:
    module = Path(module_path).read_text(encoding="utf-8")
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            _cell("markdown", INTRO),
            _cell("code", CHECK_GPU),
            _cell("code", "%%writefile ecosnap_train.py\n" + module),
            _cell("code", TRAIN),
            _cell("code", RESULTS),
            _cell("code", DOWNLOAD),
        ],
    }


if __name__ == "__main__":
    notebook = build_notebook(HERE / "ecosnap_train.py")
    target = HERE / "ecosnap_training.ipynb"
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {target}")
