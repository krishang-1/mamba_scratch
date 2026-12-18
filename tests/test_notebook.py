"""notebooks/demo.ipynb still runs against the current code, and its checks still hold."""
import contextlib
import io
import json
import pathlib

NB = pathlib.Path(__file__).resolve().parent.parent / "notebooks" / "demo.ipynb"


def test_demo_notebook_runs_and_its_checks_hold():
    cells = [c for c in json.loads(NB.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    g, buf = {}, io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            exec("".join(c["source"]), g)
    assert (g["full"] - g["stepped"]).abs().max().item() < 1e-5          # forward pass and step() agree
    assert "forward pass predicts the same tokens: True" in buf.getvalue()
    assert "fast: max |logits - ref|" in buf.getvalue()
