import json
from pathlib import Path

from build_notebook import build_notebook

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
