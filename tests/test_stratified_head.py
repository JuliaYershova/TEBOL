"""The stability scripts must sample both classes of a pair, not the first one."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "stoch", ROOT / "scripts" / "11_stochasticity.py")
_stoch = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(ROOT / "src"))
_spec.loader.exec_module(_stoch)
stratified_head = _stoch.stratified_head


def test_takes_both_classes_in_sorted_order():
    items = list(range(10))
    classes = ["a"] * 6 + ["b"] * 4          # ids sort one class first
    got = stratified_head(items, classes, 6)
    assert got == [0, 1, 2, 6, 7, 8]          # 3 + 3, original order kept


def test_short_class_leaves_the_rest_to_the_other():
    got = stratified_head(list(range(7)), ["a"] * 6 + ["b"], 5)
    assert got == [0, 1, 2, 3, 6]


def test_limit_above_length_returns_everything():
    assert stratified_head([1, 2, 3], ["a", "a", "b"], 10) == [1, 2, 3]


@pytest.mark.parametrize("pair", _stoch.PAIRS)
def test_stored_sample_is_balanced(pair):
    words = (ROOT / "artifacts" / "explanations" / "local__qwen3-embedding__4b"
             / pair / "caption" / "w05" / "smer_words.parquet")
    if not words.exists():
        pytest.skip("explanations are not in the repository")
    df = pd.read_parquet(words)
    stems = [g for _, g in df.groupby("stem", sort=True)]
    sel = stratified_head(stems, [g["cls"].iloc[0] for g in stems], 400)
    n = pd.Series([g["cls"].iloc[0] for g in sel]).value_counts()
    assert len(n) == 2 and n.max() - n.min() <= 1
