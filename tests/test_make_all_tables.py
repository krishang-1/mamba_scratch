import json
import pathlib
import shutil
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import make_all_tables as mt


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    out = tmp_path_factory.mktemp("regen")
    mt.regenerate(out)
    return out


def test_committed_tables_match_regeneration_from_the_raw_runs(regenerated):
    assert mt.mismatches(regenerated) == []


def copy_committed(tmp_path):
    for n in mt.NAMES:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(mt.RESULTS / n, tmp_path / n)
    return tmp_path


def test_every_committed_table_is_actually_compared(regenerated, tmp_path):
    """Edit one number in each committed file in turn; the check must name exactly that file."""
    c = copy_committed(tmp_path)
    for n in mt.NAMES:
        p = c / n
        text = p.read_bytes().decode()
        digit = next(i for i, ch in enumerate(text) if ch in "123456789" and i > len(text) // 2)
        p.write_bytes((text[:digit] + ("2" if text[digit] != "2" else "3") + text[digit + 1:]).encode())
        assert mt.mismatches(regenerated, c) == [n], n
        p.write_bytes(text.encode())
    assert mt.mismatches(regenerated, c) == []


def test_line_endings_are_ignored_but_other_json_keys_are_not(regenerated, tmp_path):
    c = copy_committed(tmp_path)
    md = c / "e1_e2a_tables.md"
    md.write_bytes(md.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert mt.mismatches(regenerated, c) == []
    j = c / "e1_e2a_rerun_analysis.json"
    d = json.loads(j.read_text())
    walk = [d]
    changed = 0
    while walk:                                                  # params_all_finite (needs checkpoints that are not committed) may differ; nothing else may
        x = walk.pop()
        for k, v in (x.items() if isinstance(x, dict) else enumerate(x)):
            if k == "params_all_finite":
                x[k] = not v if isinstance(v, bool) else True
                changed += 1
            elif isinstance(v, (dict, list)):
                walk.append(v)
    assert changed > 0
    j.write_text(json.dumps(d, indent=1))
    assert mt.mismatches(regenerated, c) == []
    d["runs_found"] = "tampered"
    j.write_text(json.dumps(d, indent=1))
    assert mt.mismatches(regenerated, c) == ["e1_e2a_rerun_analysis.json"]


def test_every_committed_analysis_or_tables_file_is_covered():
    committed = {p.name for p in mt.RESULTS.iterdir() if p.is_file() and (p.name.endswith("_analysis.json") or p.name.endswith("_tables.md") or p.name.endswith("_pick.json"))}
    committed |= {f"ssd_kernel_t4/{p.name}" for p in (mt.RESULTS / "ssd_kernel_t4").iterdir() if p.is_file()}   # its raw job files are in run*/ folders
    assert committed == set(mt.NAMES)                        # a new committed table without a generator in make_all_tables.py fails here


def test_every_number_in_the_readme_is_in_a_regenerated_table(regenerated):
    import check_readme_numbers as cr
    readme = (mt.ROOT / "README.md").read_text(encoding="utf-8")
    assert cr.missing(readme, cr.table_values(regenerated, mt.NAMES)) == []
    # the check itself: a number and a percentage that are in no table are reported, a listed non-result is not
    assert [s for _, s, _ in cr.missing("value 0.12345 and 87.6% and 95%", cr.table_values(regenerated, mt.NAMES))] == ["0.12345", "87.6%"]
    # a percentage stored as a fraction (C1's 0.473) is found, at the README's precision only
    assert cr.missing("47.3% and 0.47", cr.table_values(regenerated, mt.NAMES)) == []
    assert [s for _, s, _ in cr.missing("0.4731", cr.table_values(regenerated, mt.NAMES))] == ["0.4731"]
