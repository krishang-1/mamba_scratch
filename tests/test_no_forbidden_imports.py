"""Hard constraint 1 (CLAUDE.md): model code never imports mamba_ssm, causal-conv1d or Hugging Face model classes. HF `tokenizers` and `datasets` are allowed (data only)."""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN = ("mamba_ssm", "causal_conv1d", "transformers")      # transformers = HF model classes; tokenizers and datasets are allowed (data only)


def forbidden_in(source: str) -> list[str]:
    """Names of forbidden top-level packages that `source` imports, statically (import, from-import) or by a string given to __import__ / importlib.import_module."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            f = node.func
            if (isinstance(f, ast.Name) and f.id == "__import__") or (isinstance(f, ast.Attribute) and f.attr == "import_module"):
                names = [node.args[0].value]
        hits += [n.split(".")[0] for n in names if n.split(".")[0].replace("-", "_") in FORBIDDEN]
    return hits


def test_nothing_under_mamba_imports_forbidden_packages():
    files = sorted((ROOT / "mamba").rglob("*.py"))
    assert len(files) >= 10                                                    # the scan is not silently empty
    bad = {str(p.relative_to(ROOT)): forbidden_in(p.read_text(encoding="utf-8")) for p in files}
    assert {k: v for k, v in bad.items() if v} == {}


def test_huggingface_hub_is_only_the_upload_helper_in_train_py():
    """`huggingface_hub` is not a model-class library: mamba/train.py uses it lazily to upload a checkpoint (HfApi.upload_file). Pinned so that any other use is noticed and looked at."""
    users = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "mamba").rglob("*.py") if "huggingface_hub" in p.read_text(encoding="utf-8"))
    assert users == ["mamba/train.py"]


def test_the_scanner_catches_each_way_of_importing():
    for src in ("import mamba_ssm", "import mamba_ssm.ops.selective_scan_interface as s", "from mamba_ssm import Mamba", "from causal_conv1d import causal_conv1d_fn",
                "import causal_conv1d", "from transformers import MambaModel", "import transformers.models.mamba", "x = __import__('mamba_ssm')",
                "import importlib\nm = importlib.import_module('transformers.models.mamba')", "from transformers.models.mamba.modeling_mamba import MambaMixer",
                "def f():\n    import mamba_ssm"):
        assert forbidden_in(src), src


def test_the_scanner_allows_data_libraries_and_relative_imports():
    for src in ("from tokenizers import Tokenizer", "import datasets", "import torch\nfrom .ssm import SelectiveSSM", "from . import mamba_ssm_like", "import mamba.ssm_ref"):
        assert forbidden_in(src) == [], src
