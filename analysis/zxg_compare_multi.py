"""S14 decision rule: like paper_draft/zxg_handoff/zxg_compare.py, but one config
may span several JSONs (joined with '+'), and configs may have different seeds.

    .venv/Scripts/python analysis/zxg_compare_multi.py \
        C4=c4_s012.json+c4_s345.json  ZXG=zxg_s012.json+zxg_s345.json

Rule (pre-registered in results/LOG.md, Phase 3, S14):
  primary   X beats Y when every trained run of X has fewer big-test errors than
            every trained run of Y AND the mean gap exceeds both ranges.
  failed    a run with more than 10x MWPM's errors is reported, not ranked.
  secondary one-sided exact Mann-Whitney on the run counts; same-seed McNemar
            on the seeds both configs have. Reported, not decisive.
Reuses load() from zxg_compare.py; nothing in the repo is changed.
"""
import sys
from itertools import combinations
from pathlib import Path

from scipy.stats import binomtest, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_draft" / "zxg_handoff"))
from zxg_compare import load  # noqa: E402

FAIL_X_MWPM = 10


def merge(paths):
    out = None
    for p in paths:
        r = load(p)
        if out is None:
            out = {k: dict(v) if isinstance(v, dict) else v for k, v in r.items()}
            continue
        assert r["mwpm"] == out["mwpm"], f"{p}: different eval set"
        assert r["params"] == out["params"], f"{p}: different model size"
        for k in ("errors", "wrong", "gates", "best_epoch"):
            clash = set(r[k]) & set(out[k])
            assert not clash, f"{p}: seed(s) {sorted(clash)} already loaded"
            out[k].update(r[k])
    return out


def main():
    runs = {}
    for arg in sys.argv[1:]:
        name, files = arg.split("=", 1)
        runs[name] = merge(files.split("+"))
    ref = next(iter(runs.values()))
    for name, r in runs.items():
        assert r["mwpm"] == ref["mwpm"], f"{name}: different eval set"
    n_mwpm = len(ref["mwpm"])
    print(f"MWPM {n_mwpm} errors on the big test; failed = more than {FAIL_X_MWPM * n_mwpm:,} errors")
    print(f"{'config':8} {'params':>7}  {'seeds':14} per seed errors                          mean   range  failed")
    trained = {}
    for name, r in runs.items():
        seeds = sorted(r["errors"], key=int)
        e = [r["errors"][s] for s in seeds]
        ok = [x for x in e if x <= FAIL_X_MWPM * n_mwpm]
        trained[name] = ok
        print(f"{name:8} {r['params']:7,}  {','.join(seeds):14} {' / '.join(f'{x:,}' for x in e):38} "
              f"{sum(ok) / len(ok):7.1f} {max(ok) - min(ok):6}  {len(e) - len(ok)}")
    print()
    for a, b in combinations(runs, 2):
        ea, eb = trained[a], trained[b]
        lo, hi = (a, b) if sum(ea) / len(ea) < sum(eb) / len(eb) else (b, a)
        el, eh = trained[lo], trained[hi]
        gap = sum(eh) / len(eh) - sum(el) / len(el)
        sep = max(el) < min(eh)
        wide = gap > max(max(el) - min(el), max(eh) - min(eh))
        verdict = "PASSES" if sep and wide else "no decision"
        mw = mannwhitneyu(el, eh, alternative="less", method="exact").pvalue
        print(f"{lo} vs {hi}: mean gap {gap:.1f}; every {lo} run below every {hi} run: {sep}; "
              f"gap > both ranges: {wide} -> primary: {verdict}")
        print(f"   secondary, Mann-Whitney one-sided ({len(el)} vs {len(eh)} runs): p = {mw:.3g}")
        common = sorted(set(runs[a]["wrong"]) & set(runs[b]["wrong"]), key=int)
        mc = []
        for s in common:
            wa, wb = runs[a]["wrong"][s], runs[b]["wrong"][s]
            fixed, broke = len(wa - wb), len(wb - wa)
            p = binomtest(min(fixed, broke), fixed + broke, 0.5).pvalue if fixed + broke else 1.0
            mc.append(f"seed {s}: {fixed} / {broke}, p = {p:.2g}")
        if mc:
            print(f"   secondary, McNemar {b} vs {a} (fixed / newly wrong): " + "; ".join(mc))


if __name__ == "__main__":
    main()
