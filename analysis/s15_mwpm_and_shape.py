"""S15 rules 2 and 3: does a config pass MWPM, and how do errors change with training length.

    .venv/Scripts/python analysis/s15_mwpm_and_shape.py \
        E20=e20.json  E60=s13_zxg.json+s14_zxg.json  E180=s0.json+s1.json+s2.json

Each argument is NAME=file[+file...]; all runs of one config must have run the same
number of epochs. Rule 1 (longer vs shorter) is analysis/zxg_compare_multi.py.

Rules (pre-registered in results/LOG.md, Phase 3, S15):
  failed  a run with more than 10x MWPM's big-test errors is reported, not used.
  rule 2  a config PASSES MWPM when every trained run has fewer big-test errors
          than MWPM, the gap (MWPM - mean) exceeds the config's range, and in every
          run the stored exact McNemar test against MWPM favours the GNN
          (GNN-right/MWPM-wrong > GNN-wrong/MWPM-right) with two-sided p < 0.05.
          MWPM is AHEAD when every run has more errors than MWPM and the gap
          (mean - MWPM) exceeds the range. Anything else: LEVEL (not decided).
  rule 3  descriptive. Slope between consecutive lengths, in errors per e-fold of
          epochs: (mean_b - mean_a) / ln(E_b / E_a). FLATTENING when the last
          slope is less than half the size of the one before. If the last slope
          is negative and the longest config is still above MWPM, the projected
          length to reach MWPM is E_last * exp((mean_last - MWPM) / |slope_last|),
          a projection, not a result.
Reads the run JSONs directly; changes nothing.
"""
import json
import math
import sys

FAIL_X_MWPM = 10
ALPHA = 0.05


def load_config(files):
    runs, mwpm, epochs, s_per_epoch = {}, None, set(), []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        bt = d["big_test"]
        m = len(bt["mwpm"]["test_wrong_idx"])
        assert mwpm in (None, m), f"{f}: different eval set"
        mwpm = m
        for g in d["arms"]["A"]["lambda_grid"]:
            s = str(g["seed"])
            assert s not in runs, f"{f}: seed {s} appears twice"
            tr = g["train"]
            epochs.add(tr["epochs_run"])
            s_per_epoch.append(tr["wall_time_s"] / tr["epochs_run"])
            mc = bt["mcnemar_a_vs_mwpm"][s]
            runs[s] = {
                "errors": len(bt["arms"]["A"][s]["test_wrong_idx"]),
                "gnn_fixes": mc["discordant_a_right_b_wrong"],
                "gnn_breaks": mc["discordant_a_wrong_b_right"],
                "p": mc["p_value"],
                "best_epoch": tr["best_epoch"],
                "train_loss": tr["train_loss"][-1],
                "val_loss": tr["val_loss"][-1],
                "commit": d["provenance"]["git_commit"][:7],
                "dirty": d["provenance"]["git_dirty"],
            }
    assert len(epochs) == 1, f"runs with different epoch counts: {sorted(epochs)}"
    return runs, mwpm, epochs.pop(), sum(s_per_epoch) / len(s_per_epoch)


def main():
    configs = []
    for arg in sys.argv[1:]:
        name, files = arg.split("=", 1)
        configs.append((name, *load_config(files.split("+"))))
    mwpms = {c[2] for c in configs}
    assert len(mwpms) == 1, "configs use different eval sets"
    n_mwpm = mwpms.pop()
    print(f"MWPM {n_mwpm} errors on the big test; failed = more than {FAIL_X_MWPM * n_mwpm:,}\n")

    means = []
    for name, runs, _, ep, spe in configs:
        seeds = sorted(runs, key=int)
        ok = {s: runs[s] for s in seeds if runs[s]["errors"] <= FAIL_X_MWPM * n_mwpm}
        e = [r["errors"] for r in ok.values()]
        mean, rng = sum(e) / len(e), max(e) - min(e)
        means.append((name, ep, mean, spe))
        print(f"{name}: {ep} epochs, {len(seeds)} runs ({len(seeds) - len(ok)} failed), "
              f"{spe:.1f} s/epoch, commits {sorted({r['commit'] + ('+dirty' if r['dirty'] else '') for r in runs.values()})}")
        for s in seeds:
            r = runs[s]
            print(f"   seed {s}: {r['errors']:,} errors; vs MWPM fixes {r['gnn_fixes']} / breaks "
                  f"{r['gnn_breaks']}, p = {r['p']:.2g}; best epoch {r['best_epoch']}; "
                  f"last train / val loss {r['train_loss']:.5f} / {r['val_loss']:.5f}")
        all_below = all(x < n_mwpm for x in e)
        all_sig = all(r["gnn_fixes"] > r["gnn_breaks"] and r["p"] < ALPHA for r in ok.values())
        if all_below and n_mwpm - mean > rng and all_sig:
            verdict = "PASSES MWPM"
        elif all(x > n_mwpm for x in e) and mean - n_mwpm > rng:
            verdict = "MWPM AHEAD"
        else:
            verdict = "LEVEL (not decided)"
        print(f"   mean {mean:.1f}, range {rng}; every run below MWPM: {all_below}; "
              f"gap to MWPM {n_mwpm - mean:+.1f}; McNemar favours the GNN in every run: {all_sig}"
              f" -> rule 2: {verdict}\n")

    means.sort(key=lambda m: m[1])
    if len({m[1] for m in means}) < 2:
        print("rule 3: needs at least two training lengths")
        return
    slopes = []
    for (na, ea, ma, _), (nb, eb, mb, _) in zip(means, means[1:]):
        k = (mb - ma) / math.log(eb / ea)
        slopes.append(k)
        print(f"rule 3: {na} -> {nb} ({ea} -> {eb} epochs): {mb - ma:+.1f} errors, "
              f"{k:+.1f} per e-fold of epochs")
    if len(slopes) >= 2:
        flat = abs(slopes[-1]) < 0.5 * abs(slopes[-2])
        print(f"rule 3: last slope {slopes[-1]:+.1f} vs previous {slopes[-2]:+.1f} -> "
              f"{'FLATTENING' if flat else 'not flattening'}")
    name, e_last, m_last, spe = means[-1]
    if slopes[-1] < 0 and m_last > n_mwpm:
        e_star = e_last * math.exp((m_last - n_mwpm) / abs(slopes[-1]))
        print(f"rule 3 projection (not a result): MWPM's {n_mwpm} reached at about {e_star:,.0f} "
              f"epochs, about {e_star * spe / 3600:,.0f} GPU hours per run at {spe:.0f} s/epoch")


if __name__ == "__main__":
    main()
