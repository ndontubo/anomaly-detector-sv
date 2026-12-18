"""Step 4 smoke run: put the NeuroMem model through the real step 3 vectors once.

This is a speed and sanity check, not the Phase 5 calibration: MaxIF is a guess here.

Run (from the repo root):
    python model/step4_smoke.py --in data/step3_out --out data/step4_out --maxif 3000

What it does:
    1. Checks on the first --check training windows that train(skip_repeats=True) leaves
       exactly the same neurons as learning every window (it should, with one category).
    2. Trains on all training windows (category 1 = background) in the step 3 order.
    3. Recognizes every test window; anomaly = no neuron fired.
    4. Prints neurons committed, timing, and the true/false positive rates for this MaxIF.

Outputs (in --out):
    knowledge_maxif<M>.npz    committed neurons (NeuroMem.save)
    step4_summary.json        every number printed here
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuromem import MINIF_DEFAULT, NeuroMem  # noqa: E402

PAPER = {"neurons": 239, "tpr": 99.80, "fpr": 0.08}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="data/step3_out")
    ap.add_argument("--out", default="data/step4_out")
    ap.add_argument("--maxif", type=int, default=3000, help="guess for the smoke run; Phase 5 tunes it")
    ap.add_argument("--minif", type=int, default=MINIF_DEFAULT)
    ap.add_argument("--neurons", type=int, default=1024, help="chain length (CM1K has 1024)")
    ap.add_argument("--check", type=int, default=5000, help="training windows used for the skip_repeats check")
    args = ap.parse_args()

    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr = np.load(inp / "train_vectors.npy")
    Xte = np.load(inp / "test_vectors.npy")
    lab = np.load(inp / "test_labels.npy")
    print(f"train {Xtr.shape}  test {Xte.shape}  MaxIF {args.maxif}  MinIF {args.minif}  chain {args.neurons}")

    # 1. the fast path must match the plain path
    k = min(args.check, len(Xtr))
    a = NeuroMem(args.neurons, max_if=args.maxif, min_if=args.minif)
    b = NeuroMem(args.neurons, max_if=args.maxif, min_if=args.minif)
    t = time.perf_counter()
    a.train(Xtr[:k])
    t_plain = time.perf_counter() - t
    b.train(Xtr[:k], skip_repeats=True)
    same = a.n == b.n and all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("protos", "cat", "aif", "deg"))
    print(f"check on {k:,} windows: plain {a.n} neurons in {t_plain:.1f} s, skip_repeats {b.n} neurons -> "
          f"{'identical' if same else 'DIFFERENT'}")
    if not same:
        sys.exit("skip_repeats does not match the plain path; stop and investigate")

    # 2. train on everything
    nm = NeuroMem(args.neurons, max_if=args.maxif, min_if=args.minif)
    t = time.perf_counter()
    st = nm.train(Xtr, cat=1, skip_repeats=True, progress_every=10000)
    t_train = time.perf_counter() - t
    print(f"trained: {st['learned']:,} distinct of {st['presented']:,} windows -> {nm.n} neurons "
          f"in {t_train:.1f} s (paper: {PAPER['neurons']})" + ("  CHAIN FULL" if st["full"] else ""))

    # 3. recognize the test set
    t = time.perf_counter()
    res = nm.recognize_batch(Xte)
    t_rec = time.perf_counter() - t
    anomaly = ~res["fired"]
    pos, neg = lab == 1, lab == 0
    tpr = 100 * anomaly[pos].mean()
    fpr = 100 * anomaly[neg].mean()
    print(f"recognized {len(Xte):,} windows in {t_rec:.1f} s")
    print(f"TPR {tpr:.2f}% ({anomaly[pos].sum()}/{pos.sum()})  paper {PAPER['tpr']}%")
    print(f"FPR {fpr:.2f}% ({anomaly[neg].sum()}/{neg.sum()})  paper {PAPER['fpr']}%")
    print(f"not scored (label -1): {(lab == -1).sum()}  flagged {anomaly[lab == -1].sum()}")

    nm.save(out / f"knowledge_maxif{args.maxif}.npz")
    summary = {
        "maxif": args.maxif, "minif": args.minif, "chain": args.neurons,
        "train": st, "neurons": nm.n, "chain_full": bool(st["full"]),
        "skip_repeats_check": {"windows": k, "identical": bool(same), "neurons": a.n},
        "tpr_pct": round(float(tpr), 3), "fpr_pct": round(float(fpr), 3),
        "tp": int(anomaly[pos].sum()), "n_pos": int(pos.sum()),
        "fp": int(anomaly[neg].sum()), "n_neg": int(neg.sum()),
        "seconds": {"check_plain": round(t_plain, 2), "train": round(t_train, 2), "recognize": round(t_rec, 2)},
        "paper": PAPER,
        "note": "smoke run with a guessed MaxIF; Phase 5 calibrates it",
    }
    (out / "step4_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {out}/step4_summary.json")


if __name__ == "__main__":
    main()
