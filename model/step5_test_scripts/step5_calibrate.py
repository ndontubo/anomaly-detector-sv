"""Step 5 (Phase 5 checks copy): calibrate MaxIF on any pipeline variant.

Copy of model/step5_calibrate.py for the variants that build_variant.py makes. Changes:
  - reads the 8-bit gain from the variant's own step2/step2_params.json (found from --in);
    a conversion that is not a fixed gain (im2uint8, mat2gray) has gain null: maxif_counts
    is then left blank and MaxIF is used as it is, in steps of 1 (no multiple-of-16 rounding)
  - takes the vector length from the data, so other window sizes work (8x8 -> 64 bytes);
    windows past 16x16 are refused, since their distances overflow the 16-bit register
  - says so plainly when a --test-only variant (no training windows) is given
  - imports the NeuroMem model from model/neuromem.py, the same golden reference
With a variant built with default settings it gives exactly the results of model/step5_calibrate.py.

Examples for the checks (from the repo root):
    python model/step5_test_scripts/step5_calibrate.py --in data/variants/pooled_file --maxif 1200:1872:16
    python model/step5_test_scripts/step5_calibrate.py --in data/variants/im2uint8 --maxif 16384   # CM1K default
    python model/step5_test_scripts/step5_calibrate.py --in data/variants/im2uint8 --maxif 2000:4000:1
Results go to <in>/step5 unless --out is given.

Original description:
Step 5: calibrate MaxIF against the paper (239 neurons, TPR 99.80%, FPR 0.08%).

Replication of Zhou & Abbaszadeh (NSS/MIC 2020). This script is the Phase 5 harness:
for each MaxIF it trains the NeuroMem reference model on the step 3 training windows,
recognizes the test windows, and appends one row per run to sweep.csv. Run it many
times (coarse sweep, bisection, order checks); rows accumulate and a rerun of the same
(MaxIF, order, seed) replaces its old row.

Run as the examples above, with any of:
    --maxif 1000:1400:16            start:stop:step, stop included
    --maxif 1232 --order shuffle --seed 1 2 3 4 5
    --maxif 1232 --order reverse

Why MaxIF is the only knob (checklist Phase 4, rule 9): training holds one category
(background = 1), so no AIF ever shrinks and every neuron gets AIF = MaxIF. MinIF is
never reached. A training window commits a neuron exactly when its L1 distance to every
committed neuron is >= MaxIF. The 8-bit gain is linear and nothing clips, so every
distance is gain x (distance in counts): only MaxIF / gain matters, and MaxIF values
that round up to the same multiple of the gain give identical runs. The csv records
that threshold in counts (maxif_counts) and the effective MaxIF (maxif_eff). For a
conversion that is not a fixed gain, maxif_counts is blank and maxif_eff = maxif.

Scoring (labels from step 3): 1 = anomaly, 0 = background, -1 = not scored.
Anomaly decision = no neuron fired. Background windows that hold injected source counts
(test_source_counts > 0, next to channel 100 during the source time) are counted apart
as fp_src, and fpr_guard is the FPR with those windows left out. Plan step 5 uses both.

Outputs (in --out, default <in>/step5):
    sweep.csv                          one row per (maxif, order, seed), sorted
    step5_summary.json                 all rows, the run closest to 239 neurons, checks
    runs/maxif<M>_<order>[_s<seed>].npz  committed neurons (NeuroMem.save format) plus the
                                       per-test-window results: fired, nid, dist
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # model/, for neuromem.py
from neuromem import DIST_NONE, MINIF_DEFAULT, REG_MAX, NeuroMem  # noqa: E402

PAPER = {"neurons": 239, "tpr": 99.80, "fpr": 0.08}
FIELDS = ["maxif", "maxif_eff", "maxif_counts", "order", "seed", "neurons", "chain_full", "full_refusals",
          "tp", "fn", "tpr_pct", "fp", "n_neg", "fpr_pct", "fp_src", "n_neg_src", "fpr_guard_pct",
          "excluded_flagged", "train_s", "test_s"]


def parse_maxif(specs):
    """'400,800' and '1000:1400:16' (stop included) -> sorted unique ints."""
    vals = set()
    for spec in specs:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                bits = [int(b) for b in part.split(":")]
                if len(bits) != 3 or bits[2] <= 0:
                    raise SystemExit(f"bad range {part!r}: use start:stop:step")
                vals.update(range(bits[0], bits[1] + 1, bits[2]))
            else:
                vals.add(int(part))
    bad = [v for v in vals if not MINIF_DEFAULT <= v <= REG_MAX]
    if bad:
        raise SystemExit(f"MaxIF must be in {MINIF_DEFAULT}..{REG_MAX} (16-bit AIF register): {sorted(bad)}")
    return sorted(vals)


def read_gain(step2_dir):
    """(gain, note): the fixed integer gain of the 8-bit conversion, or None with the reason."""
    p = Path(step2_dir) / "step2_params.json"
    try:
        sc = json.loads(p.read_text())["scaling"]
    except OSError:
        return None, f"no {p}: maxif_counts left blank"
    except (KeyError, ValueError):
        return None, f"{p} has no scaling.gain: maxif_counts left blank"
    g = sc.get("gain")
    if isinstance(g, (int, float)) and float(g).is_integer() and g > 0:
        return int(g), f"fixed gain {int(g)} ({sc.get('rule')})"
    return None, f"conversion {sc.get('rule')!r} is not a fixed gain: MaxIF used as is, maxif_counts blank"


def training_order(X, order, seed):
    """Training windows in the order they are presented to the chain."""
    if order == "saved":
        return X
    if order == "reverse":
        return X[::-1]
    return X[np.random.default_rng(seed).permutation(len(X))]


def run_tag(maxif, order, seed):
    return f"maxif{maxif}_{order}" + (f"_s{seed}" if order == "shuffle" else "")


def one_run(Xtr, Xte, lab, src, maxif, minif, chain, order, seed, gain, runs_dir):
    nm = NeuroMem(chain, vec_len=Xtr.shape[1], max_if=maxif, min_if=minif)
    t = time.perf_counter()
    st = nm.train(training_order(Xtr, order, seed), cat=1, skip_repeats=True)
    t_train = time.perf_counter() - t

    t = time.perf_counter()
    res = nm.recognize_batch(Xte)
    t_test = time.perf_counter() - t

    anomaly = ~res["fired"]
    pos, neg, exc = lab == 1, lab == 0, lab == -1
    neg_src = neg & (src > 0)
    neg_pure = neg & ~neg_src
    tp, fp, fp_src = int(anomaly[pos].sum()), int(anomaly[neg].sum()), int(anomaly[neg_src].sum())

    if gain:
        eff = -(-maxif // gain) * gain          # round up to a multiple of the gain
        counts = round(eff / gain, 3)
    else:
        eff, counts = maxif, ""                 # not a fixed gain: no count threshold to report
    row = {
        "maxif": maxif, "maxif_eff": eff, "maxif_counts": counts,
        "order": order, "seed": seed if order == "shuffle" else "",
        "neurons": nm.n, "chain_full": int(st["full"] > 0), "full_refusals": st["full"],
        "tp": tp, "fn": int(pos.sum()) - tp, "tpr_pct": round(100 * tp / pos.sum(), 3),
        "fp": fp, "n_neg": int(neg.sum()), "fpr_pct": round(100 * fp / neg.sum(), 4),
        "fp_src": fp_src, "n_neg_src": int(neg_src.sum()),
        "fpr_guard_pct": round(100 * (fp - fp_src) / neg_pure.sum(), 4),
        "excluded_flagged": int(anomaly[exc].sum()),
        "train_s": round(t_train, 2), "test_s": round(t_test, 2),
    }
    np.savez_compressed(
        runs_dir / f"{run_tag(maxif, order, seed)}.npz",
        protos=nm.protos[:nm.n], cat=nm.cat[:nm.n], aif=nm.aif[:nm.n], deg=nm.deg[:nm.n],
        params=np.array([nm.n_neurons, nm.vec_len, nm.max_if, nm.min_if]),
        fired=res["fired"], nid=res["nid"].astype(np.uint16),
        dist=np.minimum(res["dist"], DIST_NONE).astype(np.uint16),
    )
    return row


def key(r):
    return (int(r["maxif"]), r["order"], str(r["seed"]))


def load_rows(path):
    if not path.exists():
        return {}
    with path.open() as f:
        return {key(r): r for r in csv.DictReader(f)}


def save_rows(path, rows):
    order_rank = {"saved": 0, "reverse": 1, "shuffle": 2}
    ordered = sorted(rows.values(), key=lambda r: (order_rank.get(r["order"], 9), str(r["seed"]), int(r["maxif"])))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(ordered)
    return ordered


def checks(ordered):
    """Non-monotone neuron counts (per order/seed) and the run closest to 239 neurons."""
    warnings, groups = [], {}
    for r in ordered:
        groups.setdefault((r["order"], str(r["seed"])), []).append(r)
    for (order, seed), rs in groups.items():
        rs = sorted(rs, key=lambda r: int(r["maxif"]))
        for a, b in zip(rs, rs[1:]):
            if int(b["neurons"]) > int(a["neurons"]):
                warnings.append(f"{order}{' seed ' + seed if seed else ''}: neurons rise from {a['neurons']} "
                                f"(MaxIF {a['maxif']}) to {b['neurons']} (MaxIF {b['maxif']})")
    valid = [r for r in ordered if r["order"] == "saved" and not int(r["chain_full"])]
    closest = None
    if valid:
        best = min(abs(int(r["neurons"]) - PAPER["neurons"]) for r in valid)
        closest = [r for r in valid if abs(int(r["neurons"]) - PAPER["neurons"]) == best]
    return warnings, closest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="data/step3_out")
    ap.add_argument("--step2", default=None, help="folder with step2_params.json (default: <in>/step2)")
    ap.add_argument("--out", default=None, help="default: <in>/step5")
    ap.add_argument("--maxif", nargs="+", required=True,
                    help="values and/or start:stop:step ranges, stop included; 16384 = CM1K default; "
                         "use step 1 for conversions that are not a fixed gain")
    ap.add_argument("--order", choices=["saved", "reverse", "shuffle"], default="saved")
    ap.add_argument("--seed", type=int, nargs="+", default=[0], help="shuffle seeds (ignored otherwise)")
    ap.add_argument("--minif", type=int, default=MINIF_DEFAULT, help="never reached with one category")
    ap.add_argument("--neurons", type=int, default=1024, help="chain length; 1024 so 239 never fills it")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out) if args.out else inp / "step5"
    step2 = Path(args.step2) if args.step2 else inp / "step2"
    if not (inp / "train_vectors.npy").exists():
        vp = inp / "variant_params.json"
        hint = (" This is a --test-only variant: it shares its training windows and is scored with "
                "neurons already trained, not retrained here.") if vp.exists() and \
            json.loads(vp.read_text()).get("request", {}).get("test_only") else ""
        raise SystemExit(f"{inp}/train_vectors.npy not found.{hint}")
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    Xtr = np.load(inp / "train_vectors.npy")
    Xte = np.load(inp / "test_vectors.npy")
    lab = np.load(inp / "test_labels.npy")
    src = np.load(inp / "test_source_counts.npy")
    vec_len = Xtr.shape[1]
    if vec_len * 255 >= DIST_NONE:
        raise SystemExit(f"vectors of {vec_len} bytes (windows past 16x16) can reach distances above the "
                         f"16-bit distance register (max {vec_len * 255:,}); the CM1K model cannot hold them")
    gain, gain_note = read_gain(step2)
    maxifs = parse_maxif(args.maxif)
    seeds = args.seed if args.order == "shuffle" else [""]

    print(f"input {inp}  train {Xtr.shape}  test {Xte.shape}  chain {args.neurons}  MinIF {args.minif}  "
          f"order {args.order}  runs {len(maxifs) * len(seeds)}")
    print(f"8-bit: {gain_note}")
    if gain:
        eff = {}
        for m in maxifs:
            eff.setdefault(-(-m // gain) * gain, []).append(m)
        dup = {e: ms for e, ms in eff.items() if len(ms) > 1}
        if dup:
            print(f"note: these MaxIF values behave identically (same multiple of {gain}): "
                  + "; ".join("/".join(map(str, ms)) for ms in dup.values()))

    csv_path = out / "sweep.csv"
    rows = load_rows(csv_path)
    hdr = f"{'MaxIF':>6} {'counts':>7} {'order':>8} {'seed':>4} {'neurons':>7} {'TPR%':>7} {'FPR%':>7} " \
          f"{'FP':>5} {'FPsrc':>5} {'FPRgrd%':>8} {'train s':>7}"
    print(hdr)
    for seed in seeds:
        for m in maxifs:
            r = one_run(Xtr, Xte, lab, src, m, args.minif, args.neurons, args.order,
                        seed if args.order == "shuffle" else None, gain, runs_dir)
            rows[key(r)] = {k: str(v) for k, v in r.items()}
            save_rows(csv_path, rows)                 # write after every run so nothing is lost
            print(f"{m:>6} {str(r['maxif_counts']):>7} {r['order']:>8} {str(r['seed']):>4} {r['neurons']:>7} "
                  f"{r['tpr_pct']:>7.2f} {r['fpr_pct']:>7.3f} {r['fp']:>5} {r['fp_src']:>5} "
                  f"{r['fpr_guard_pct']:>8.3f} {r['train_s']:>7.1f}"
                  + ("  CHAIN FULL: rates not meaningful" if r["chain_full"] else ""), flush=True)

    ordered = save_rows(csv_path, rows)
    warnings, closest = checks(ordered)
    for w in warnings:
        print("WARN non-monotone:", w)
    if closest:
        print("closest to 239 (saved order): " + ", ".join(
            f"MaxIF {r['maxif']} -> {r['neurons']} neurons, TPR {r['tpr_pct']}%, FPR {r['fpr_pct']}%" for r in closest))

    summary = {
        "paper": PAPER, "input": str(inp), "step2": str(step2), "gain": gain, "gain_note": gain_note,
        "vec_len": int(vec_len), "minif": args.minif, "chain": args.neurons,
        "n_test": {"anomaly": int((lab == 1).sum()), "background": int((lab == 0).sum()),
                   "background_with_source": int(((lab == 0) & (src > 0)).sum()),
                   "not_scored": int((lab == -1).sum())},
        "closest_to_239_saved_order": closest, "non_monotone": warnings, "runs": ordered,
    }
    (out / "step5_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {csv_path} and {out}/step5_summary.json ({len(ordered)} runs total)")


if __name__ == "__main__":
    main()
