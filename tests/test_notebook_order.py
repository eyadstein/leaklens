"""Notebook execution-order detection."""

import json

import pytest

from leaklens.scanner import scan_file


def _notebook(cells):
    return {"cells": cells}


def _code(source, count=None):
    return {
        "cell_type": "code",
        "execution_count": count,
        "source": source,
    }


def test_out_of_order_execution_is_reported(tmp_path):
    nb = _notebook(
        [
            _code(["x = load()\n"], 3),
            _code(["y = transform(x)\n"], 1),
            _code(["train_test_split(x, y, random_state=0)\n"], 2),
        ]
    )
    path = tmp_path / "ordered.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    findings = scan_file(path)
    order = [f for f in findings if f.kind == "notebook_out_of_order_execution"]
    assert order and order[0].severity == "low"
    assert "3, 1, 2" in order[0].detail


def test_in_order_execution_is_clean(tmp_path):
    nb = _notebook(
        [
            _code(["x = load()\n"], 1),
            _code(["y = transform(x)\n"], 2),
            _code(["train_test_split(x, y, random_state=0)\n"], 3),
        ]
    )
    path = tmp_path / "clean.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    assert not [
        f for f in scan_file(path) if f.kind == "notebook_out_of_order_execution"
    ]


def test_missing_execution_counts_are_not_guessed(tmp_path):
    nb = _notebook(
        [
            _code(["x = load()\n"], None),
            _code(["y = transform(x)\n"], None),
        ]
    )
    path = tmp_path / "nulls.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    assert not [
        f for f in scan_file(path) if f.kind == "notebook_out_of_order_execution"
    ]


def test_out_of_order_still_reports_other_leaks(tmp_path):
    nb = _notebook(
        [
            _code(
                [
                    "from sklearn.preprocessing import StandardScaler\n",
                    "sc = StandardScaler()\n",
                    "X = sc.fit_transform(X)\n",
                ],
                2,
            ),
            _code(
                [
                    "from sklearn.model_selection import train_test_split\n",
                    "train_test_split(X, y, random_state=0)\n",
                ],
                1,
            ),
        ]
    )
    path = tmp_path / "leak.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    kinds = {f.kind for f in scan_file(path)}
    assert "notebook_out_of_order_execution" in kinds
    assert "preprocess_before_split" in kinds


def test_nbformat_3_notebook_is_scanned_not_reported_clean(tmp_path):
    code = (
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        "scaler = StandardScaler().fit(X)\n"
    )
    v4 = {"cells": [{"cell_type": "code", "source": code}]}
    v3 = {
        "nbformat": 3,
        "worksheets": [{"cells": [{"cell_type": "code", "input": code}]}],
    }
    paths = {}
    for name, document in (("v4", v4), ("v3", v3)):
        path = tmp_path / f"{name}.ipynb"
        path.write_text(json.dumps(document), encoding="utf-8")
        paths[name] = path

    modern = {f.kind for f in scan_file(paths["v4"])}
    legacy = {f.kind for f in scan_file(paths["v3"])}

    assert modern, "the fixture must produce a finding in nbformat 4"
    assert legacy == modern


def test_nbformat_3_prompt_number_detects_out_of_order_execution(tmp_path):
    v3 = {
        "nbformat": 3,
        "worksheets": [
            {
                "cells": [
                    {"cell_type": "code", "prompt_number": 2, "input": "x = 1\n"},
                    {"cell_type": "code", "prompt_number": 1, "input": "y = 2\n"},
                ]
            }
        ],
    }
    path = tmp_path / "v3.ipynb"
    path.write_text(json.dumps(v3), encoding="utf-8")

    kinds = {f.kind for f in scan_file(path)}
    assert "notebook_out_of_order_execution" in kinds


@pytest.mark.parametrize("document", [{"cells": "nope"}, {"worksheets": {"a": 1}}])
def test_an_unreadable_notebook_shape_is_a_parse_error_not_a_crash(tmp_path, document):
    path = tmp_path / "odd.ipynb"
    path.write_text(json.dumps(document), encoding="utf-8")

    kinds = {f.kind for f in scan_file(path)}
    assert kinds == {"parse_error"}
