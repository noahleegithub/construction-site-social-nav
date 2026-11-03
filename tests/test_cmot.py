"""CMOT demo helpers: MOT parsing, sequence metadata, and class mapping."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _demo():
    path = ROOT / "scripts" / "cmot_demo.py"
    spec = importlib.util.spec_from_file_location("cmot_demo", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_read_seqinfo(tmp_path):
    ini = tmp_path / "seqinfo.ini"
    ini.write_text(
        "[Sequence]\n"
        "name=0022\n"
        "imDir=img1\n"
        "frameRate=25\n"
        "seqLength=750\n"
        "imWidth=1720\n"
        "imHeight=780\n"
        "imExt=.jpg\n",
        encoding="utf-8",
    )
    seq = _demo().read_seqinfo(ini)
    assert seq == {
        "name": "0022",
        "fps": 25.0,
        "frames": 750,
        "width": 1720,
        "height": 780,
    }


def test_read_gt_groups_rows_by_frame(tmp_path):
    gt = tmp_path / "gt.txt"
    gt.write_text(
        "1, 1, 101, 89, 319, 203, 1, 4, 1\n"
        "1, 2, 10, 20, 30, 40, 1, 7, 0.5\n"
        "2, 1, 100, 89, 319, 203, 1, 4, 1\n",
        encoding="utf-8",
    )
    rows = _demo().read_gt(gt)
    assert sorted(rows) == [1, 2]
    assert [row["id"] for row in rows[1]] == [1, 2]
    assert rows[1][0]["box"] == (101.0, 89.0, 319.0, 203.0)
    assert rows[1][0]["class"] == 4
    assert rows[1][1]["class"] == 7
    assert rows[2][0]["id"] == 1


def test_class_names_cover_the_cmot_taxonomy():
    demo = _demo()
    assert demo.CLASS_NAMES[1] == "people-helmet"
    assert demo.CLASS_NAMES[2] == "people-no-helmet"
    assert demo.CLASS_NAMES[3] == "PC"
    assert demo.CLASS_NAMES[10] == "roller"
    assert len(demo.CLASS_NAMES) == 10
    assert set(demo.CLASS_NAMES) == set(demo.CLASS_COLORS)
