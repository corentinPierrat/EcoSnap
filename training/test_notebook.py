import json
import shutil
import sys
import types
from pathlib import Path

from build_notebook import RESULTS, build_notebook

HERE = Path(__file__).parent


def test_notebook_embeds_the_current_module():
    nb = json.loads((HERE / "ecosnap_training.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    src = "".join(nb["cells"][2]["source"])
    assert src == "%%writefile ecosnap_train.py\n" + (HERE / "ecosnap_train.py").read_text(encoding="utf-8")


def test_notebook_file_is_up_to_date():
    assert build_notebook(HERE / "ecosnap_train.py") == json.loads(
        (HERE / "ecosnap_training.ipynb").read_text(encoding="utf-8")
    )


def test_results_cell_runs_on_real_metrics(tmp_path, monkeypatch, capsys):
    # The summary cell runs on Colab after the training: if it failed, "Run all" would stop
    # before the cell that downloads the zip. Run it on the smoke run's outputs.
    smoke = HERE / "outputs-smoke"
    (tmp_path / "outputs").mkdir()
    for name in ("metrics.json", "training_curves.png", "confusion_matrix.png"):
        shutil.copy(smoke / name, tmp_path / "outputs" / name)
    display = types.ModuleType("IPython.display")

    def image(path):
        assert Path(path).is_file(), path
        return path

    display.Image = image
    display.display = lambda _: None
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    monkeypatch.chdir(tmp_path)
    exec(RESULTS, {})
    printed = capsys.readouterr().out
    assert "validation" in printed and "test" in printed
