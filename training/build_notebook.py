"""Generate ecosnap_training.ipynb, the Colab notebook that embeds ecosnap_train.py.

Run it again after any change to ecosnap_train.py: test_notebook.py fails while the
notebook is out of date.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

INTRO = """\
# EcoSnap: training the waste classifier

This notebook retrains MobileNetV2 on 6 classes (cardboard, glass, metal, paper, plastic, trash), exports a quantized \
TensorFlow Lite model and measures it. It runs end to end without any input.

It trains on two kinds of photos: TrashNet, whose objects are cut out of their white board and pasted on textures, \
and photos taken in homes (garbage40). It measures the model on the TrashNet test set, as before, and on photos \
that are not on a white board, some of them from sources the training never saw.

1. **Runtime > Change runtime type > T4 GPU** (the notebook asks for one: check that it is selected).
2. **Runtime > Run all**. The training cell starts by downloading about 1.6 GB of photos.
3. The results zip (`ecosnap_outputs.zip`) downloads at the end. If the browser blocks it, open the Files panel \
(folder icon on the left) and download it from there.

The third cell writes the training script to disk: it is the same file as `training/ecosnap_train.py` in the repository. \
That script trained the repository's model on a Mac, in 21 minutes on its CPU once the photos were downloaded. \
This version of the notebook has not been run on Colab yet, so its duration there is not known.
"""

SETUP = """\
!nvidia-smi -L || echo "No GPU: Runtime > Change runtime type > T4 GPU"
!pip install --quiet onnxruntime
import tensorflow as tf
print("TensorFlow", tf.__version__)
"""

TRAIN = "!python ecosnap_train.py --out outputs\n"

RESULTS = """\
import json
import os
from IPython.display import Image, display

for figure in ("training_curves.png", "confusion_matrix.png", "confusion_matrix_household.png"):
    if os.path.exists(f"outputs/{figure}"):
        display(Image(f"outputs/{figure}"))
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
print("Off the white board (int8): right class, and right bin (trash against recyclable):")
for name, r in m["field_int8"].items():
    print(f"  {name:<10} validation {r['val_accuracy']:.1%}  test {r['accuracy']:.1%}  right bin {r['bin_accuracy']:.1%}  ({r['n']} test photos)")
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
            _cell("code", SETUP),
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
