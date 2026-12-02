"""Time plain MWPM and correlated matching the same way on the stored d=5 test set.

    python analysis/retime_matching_d5.py

Writes results/timing_<UTC stamp>_d5_matching.json.

Why: in the Kaggle runs the two matchers were timed differently. qec_run.main timed plain MWPM
around the whole mwpm_on_test call: building the matching, pulling each shot's syndrome out of
200,000 PyG graphs in a Python loop, then decode_batch. Correlated matching was timed around
decode_batch only. Here both are timed as decode_batch only, on one machine, on the same
200,000 stored shots, with the matching built beforehand (not timed). The run also reproduces
the old MWPM timer and times the syndrome extraction on its own, to show where the old figure
went.

Checks: plain MWPM must reproduce the stored set's MWPM error count (664), and correlated
matching its known count (475), before any timing is recorded.
"""
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import stim  # noqa: E402

import qec_run  # noqa: E402
from qec_zx_dataset import build_circuit  # noqa: E402

D, P = 5, 0.003
EVAL_SET = "data/eval_d5_p0.003_seed12347_200k.npz"
REPEATS = 5
EXPECTED = {"mwpm": 664, "corr": 475}


def cpu_name():
    if platform.system() == "Windows":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=30)
            if out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor()


def timed(f, repeats):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return ts


def main():
    z = np.load(ROOT / EVAL_SET)
    circ = build_circuit(D, P)
    nd = circ.num_detectors
    dets = np.unpackbits(z["detectors"], axis=1, bitorder="little")[:, :nd]
    obs = z["observables"][:, 0].astype(int)
    n = len(dets)
    dem = circ.detector_error_model(decompose_errors=True)
    m_plain = pymatching.Matching.from_detector_error_model(dem)
    m_corr = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)

    errors = {
        "mwpm": int((m_plain.decode_batch(dets)[:, 0].astype(int) != obs).sum()),
        "corr": int((m_corr.decode_batch(dets, enable_correlations=True)[:, 0].astype(int)
                     != obs).sum()),
    }
    if errors != EXPECTED:
        raise SystemExit(f"error counts {errors} differ from {EXPECTED}; not timing")

    mwpm_s = timed(lambda: m_plain.decode_batch(dets), REPEATS)
    corr_s = timed(lambda: m_corr.decode_batch(dets, enable_correlations=True), REPEATS)

    # The old MWPM timer (qec_run.main around mwpm_on_test), and its syndrome extraction alone.
    big_ds, *_ = qec_run.read_eval_set(str(ROOT / EVAL_SET), D, P)
    t0 = time.perf_counter()
    qec_run.mwpm_on_test(D, P, big_ds)
    old_timer_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    np.stack([g.x[g.x[:, 4] == 0, 0].numpy() for g in big_ds])
    np.array([int(g.y.item()) for g in big_ds])
    extract_s = time.perf_counter() - t0

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {
        "what": "plain MWPM and correlated matching, decode_batch only, on the stored d=5 "
                "test set; matchings built beforehand and not timed",
        "eval_set": EVAL_SET, "d": D, "p": P, "rounds": D, "n_shots": n,
        "errors": errors,
        "repeats": REPEATS,
        "mwpm_decode_batch_s": mwpm_s,
        "corr_decode_batch_s": corr_s,
        "old_mwpm_timer_reproduced_s": old_timer_s,
        "syndrome_extraction_from_graphs_s": extract_s,
        "machine": {"cpu": cpu_name(), "platform": platform.platform(),
                    "python": platform.python_version()},
        "library_versions": {"pymatching": pymatching.__version__, "stim": stim.__version__,
                             "numpy": np.__version__},
        "git_commit": commit,
        "utc": stamp,
    }
    path = ROOT / "results" / f"timing_{stamp}_d5_matching.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
