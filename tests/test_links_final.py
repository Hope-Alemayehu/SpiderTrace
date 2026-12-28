"""The decision logic of analysis/p9_links_final.py (LF1), without torch or data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import p9_links_final as lf  # noqa: E402


def test_permutation_p_is_exact():
    lo, hi = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
    assert lf.perm_p(lo, hi) == pytest.approx(1 / 252)      # complete separation
    assert lf.perm_p(hi, lo) == 1.0                          # the wrong direction
    assert lf.perm_p([5] * 5, [5] * 5) == 1.0                # all equal: no evidence


def test_ci_sign_and_width():
    diff, a, b = lf.welch_ci([90, 92, 94, 91, 93], [100, 102, 104, 101, 103])
    assert diff == pytest.approx(10) and a < 10 < b and a > 0


@pytest.mark.parametrize("n_pass, arms", [
    (0, {"nolinks": 100, "shuffled": 150, "nolinks_long": 150}),
    (1, {"nolinks": 150, "shuffled": 100, "nolinks_long": 150}),
    (2, {"nolinks": 150, "shuffled": 150, "nolinks_long": 100}),
    (3, {"nolinks": 150, "shuffled": 150, "nolinks_long": 150}),
])
def test_later_tests_cannot_pass_after_a_failure(n_pass, arms):
    spread = np.arange(5)
    counts = {"links": 100 + spread, **{k: v + spread for k, v in arms.items()}}
    tests, passed = lf.fixed_sequence(counts)
    assert passed == n_pass
    assert [t["passed"] for t in tests] == [i < n_pass for i in range(3)]
    assert passed in lf.CLAIMS


def _runs(seeds, failed=()):
    return {a: {s: {"failed": a == "nolinks" and s in failed} for s in seeds} for a in lf.ARMS}


def test_every_planned_run_is_required():
    assert lf.choose(_runs(range(5)))[1] == []
    missing = lf.choose(_runs(range(4)))[1]
    assert len(missing) == 4 and all("seed(s) 4" in m for m in missing)


def test_failed_run_needs_the_next_seed():
    assert any("nolinks: seed(s) 5" in m for m in lf.choose(_runs(range(5), failed=[2]))[1])
    chosen, missing = lf.choose(_runs(range(6), failed=[2]))
    assert missing == [] and chosen["nolinks"] == [0, 1, 3, 4, 5]
    assert chosen["links"] == [0, 1, 2, 3, 4]        # an unneeded extra run is not used
