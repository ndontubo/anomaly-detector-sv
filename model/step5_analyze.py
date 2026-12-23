"""Step 5 analysis: plots of the MaxIF sweep and a breakdown of the false positives.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020). Reads only what step5_calibrate.py
and step3_windows.py already saved; nothing is retrained.

Run (from the repo root):
    python model/step5_analyze.py                    # MaxIF 1536, saved order
    python model/step5_analyze.py --maxif 1520

Inputs:
    data/step5_out/sweep.csv                    neurons, TPR, FPR per MaxIF (step5_calibrate.py)
    data/step5_out/runs/maxif<M>_saved.npz      per-test-window results of one run
    data/step3_out/test_*.npy                   window positions, labels, source counts, vectors

Outputs (in --out, default data/step5_out):
    step5_calibration.png          a: neurons vs MaxIF; b: false positive rate vs neurons
    step5_fp_maxif<M>.png          a: where the false positives sit; b: counts per window
    fp_windows_maxif<M>.csv        every false positive window: kind, channels, seconds, counts
    fp_by_channel_maxif<M>.csv     false positives per 32-channel band of the window start
    fp_summary_maxif<M>.json       the numbers printed here

False positive kinds:
    source_spillover   labelled background but holds injected source counts (next to channel 100)
    pure_background    labelled background, no source counts at all
Channels are 1-based (s1..s1024) as in the README; seconds count from the start of the test image.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step5_calibrate import PAPER, read_gain, run_tag  # noqa: E402

WIN = 16
SRC_SECONDS = (512, 1023)
SRC_CHANNEL = 100
BAND = 32

FOCAL = "tab:blue"      # saved training order
OTHER = "tab:purple"      # shuffled orders, unflagged windows
ALARM = "tab:orange"      # pure-background false positives (reserved for these)
SPILL = "tab:red"      # source-spillover false positives
SOURCE_SPAN = "tab:grey"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def panel_letter(ax, letter):
    ax.text(-0.16, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def read_sweep(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("maxif", "neurons", "chain_full"):
            r[k] = int(r[k])
        for k in ("tpr_pct", "fpr_pct", "fpr_guard_pct"):
            r[k] = float(r[k])
    return rows


#figure 1: the sweep
def plot_calibration(rows, chosen):
    saved = sorted([r for r in rows if r["order"] == "saved"], key=lambda r: r["maxif"])
    shuf = [r for r in rows if r["order"] == "shuffle"]
    valid = [r for r in saved if not r["chain_full"]]
    target = PAPER["neurons"]
    above = [r for r in valid if r["neurons"] >= target]
    below = [r for r in valid if r["neurons"] < target]
    bracket = (above[-1], below[0]) if above and below else None

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.38})

    # a: neurons committed vs MaxIF
    x = np.array([r["maxif"] for r in saved])
    y = np.array([r["neurons"] for r in saved])
    full = np.array([bool(r["chain_full"]) for r in saved])
    a.plot(x, y, color=FOCAL, lw=1.4, zorder=2)
    a.plot(x[~full], y[~full], "o", ms=3.5, color=FOCAL, zorder=3, label="saved order")
    a.plot(x[full], y[full], "o", ms=3.5, mfc="white", mec=FOCAL, zorder=3, label="chain full (1,024)")
    sx = [r["maxif"] for r in shuf]
    sy = [r["neurons"] for r in shuf]
    a.plot(sx, sy, "x", ms=4, color=OTHER, mew=1, zorder=4, label="shuffled orders")
    a.axhline(target, color="black", lw=0.8, ls="--", zorder=1)
    a.text(x.max(), target, f"paper: {target}", ha="right", va="bottom", fontsize=8)
    if chosen is not None:
        a.annotate(f"MaxIF {chosen['maxif']}: {chosen['neurons']} neurons",
                   xy=(chosen["maxif"], chosen["neurons"]), xytext=(chosen["maxif"] + 40, 430),
                   fontsize=8, arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "black"})
    a.set_xlabel("MaxIF (threshold = MaxIF/16 counts)")
    a.set_ylabel("Neurons committed")
    a.set_ylim(0, 1100)
    a.margins(x=0.03)
    a.legend(loc="center right", bbox_to_anchor=(1.0, 0.72), handletextpad=0.3, borderaxespad=0.2)
    if bracket:
        a.set_title(f"239 falls between MaxIF {bracket[0]['maxif']} and {bracket[1]['maxif']}")
    panel_letter(a, "a")

    # b: false positive rate vs neurons, all background labels and the guard band
    n = np.array([r["neurons"] for r in valid])
    f_all = np.array([r["fpr_pct"] for r in valid])
    f_grd = np.array([r["fpr_guard_pct"] for r in valid])
    b.plot(n, f_all, "-o", ms=3, lw=1.2, color=FOCAL, label="all background windows")
    b.plot(n, f_grd, "--s", ms=3, lw=1.2, color=OTHER, label="source-free windows only")
    b.plot([target], [PAPER["fpr"]], "*", ms=10, color="black", zorder=5, label="paper")
    if chosen is not None:
        for v in (chosen["fpr_pct"], chosen["fpr_guard_pct"]):
            b.plot([chosen["neurons"]], [v], "o", ms=8, mfc="none", mec="black", mew=0.8, zorder=6)
        b.annotate(f"MaxIF {chosen['maxif']}", xy=(chosen["neurons"], chosen["fpr_pct"]),
                   xytext=(max(chosen["neurons"] - 200, 0), chosen["fpr_pct"] + 0.14), fontsize=8,
                   arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "black"})
    b.set_xlabel("Neurons committed")
    b.set_ylabel("False positive rate (%)")
    b.set_ylim(0, max(f_all.max(), 0.1) * 1.08)
    b.margins(x=0.03)
    b.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    tprs = {r["tpr_pct"] for r in valid}
    tpr_txt = f"TPR {tprs.pop():.1f}% in every run" if len(tprs) == 1 else \
        f"TPR {min(r['tpr_pct'] for r in valid):.1f}–{max(r['tpr_pct'] for r in valid):.1f}%"
    b.text(0.98, 0.04, f"{tpr_txt}\n(paper {PAPER['tpr']}%)", transform=b.transAxes,
           ha="right", va="bottom", fontsize=8, color="#6B6B6B")
    b.set_title("False positives rise with neuron count")
    panel_letter(b, "b")
    return fig


#figure 2: the false positives
def breakdown(step3, run_npz, gain):
    pos = np.load(step3 / "test_positions.npy")          # (row0, sec0), 0-based
    lab = np.load(step3 / "test_labels.npy")
    src = np.load(step3 / "test_source_counts.npy")
    X = np.load(step3 / "test_vectors.npy")
    counts = X.sum(axis=1, dtype=np.int64) // gain        # counts per window (gain is linear, no clipping)
    flagged = ~np.load(run_npz)["fired"]

    neg = lab == 0
    kind = np.full(len(lab), "", dtype=object)
    kind[neg & flagged & (src > 0)] = "source_spillover"
    kind[neg & flagged & (src == 0)] = "pure_background"
    kind[(lab == 1) & flagged] = "true_positive"
    return pos, lab, src, counts, flagged, kind


def plot_fp(pos, lab, src, counts, flagged, kind, threshold, maxif):
    ch_mid = pos[:, 0] + 1 + (WIN - 1) / 2                # window centre, 1-based channel
    sec_mid = pos[:, 1] + (WIN - 1) / 2
    pure = kind == "pure_background"
    spill = kind == "source_spillover"
    tp = kind == "true_positive"

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.38})

    # a: where the flagged windows sit
    a.axvspan(*SRC_SECONDS, color=SOURCE_SPAN, lw=0, zorder=0)
    a.text(SRC_SECONDS[0] + 8, 0.02, "source on", transform=a.get_xaxis_transform(),
           va="bottom", fontsize=8, color="#3d5f8f")
    a.plot(sec_mid[tp], ch_mid[tp], ".", ms=2, color=OTHER, zorder=2, label=f"true positive ({tp.sum()})")
    a.plot(sec_mid[spill], ch_mid[spill], "s", ms=3, mfc="none", mec=SPILL, mew=0.7, zorder=3,
           label=f"FP, source spillover ({spill.sum()})")
    a.plot(sec_mid[pure], ch_mid[pure], "o", ms=3.5, color=ALARM, zorder=4,
           label=f"FP, pure background ({pure.sum()})")
    top = ch_mid[pure | spill | tp].max() if (pure | spill | tp).any() else 200
    a.set_ylim(0, top * 1.4 + 10)
    a.set_xlim(0, 1024)
    a.text(SRC_SECONDS[0] + 8, top + 8, f"{tp.sum()} true positives (dots)\n"
           f"{spill.sum()} spillover FPs (squares)", va="bottom", fontsize=8, color=SPILL)
    if pure.any():
        a.text(15, ch_mid[pure].max() + 8, f"{pure.sum()} pure-background FPs", va="bottom",
               fontsize=8, color=ALARM)
    a.set_xlabel("Test time (s, window centre)")
    a.set_ylabel("Channel (window centre)")
    a.set_title(f"Flagged windows at MaxIF {maxif}")
    panel_letter(a, "a")

    # b: counts per source-free background window, flagged or not
    free = (lab == 0) & (src == 0)
    for sel, style_kw, name in (
        (free & ~flagged, {"marker": "o", "ms": 3, "mfc": "none", "mec": OTHER, "ls": "none"}, "not flagged"),
        (free & flagged, {"marker": "o", "ms": 3.5, "color": ALARM, "ls": "none"}, "flagged (FP)"),
    ):
        vals, num = np.unique(counts[sel], return_counts=True)
        keep = vals > 0                                    # log axis cannot show 0 counts
        b.plot(vals[keep], num[keep], label=name, **style_kw)
    b.axvline(threshold, color="black", lw=0.8, ls="--")
    b.text(threshold + 2, 0.97, f"{threshold} counts\n= MaxIF/16", transform=b.get_xaxis_transform(),
           va="top", fontsize=8)
    b.set_yscale("log")
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{int(v):,}" if v >= 1 else ""))
    b.set_xlabel("Counts in window (source-free background)")
    b.set_ylabel("Windows")
    b.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1, 0.78))
    b.set_title("Pure-background FPs all sit above the threshold")
    panel_letter(b, "b")
    return fig


def tables(out, maxif, pos, lab, src, counts, flagged, kind, threshold):
    fp = (lab == 0) & flagged
    with open(out / f"fp_windows_maxif{maxif}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "channel_lo", "channel_hi", "sec_lo", "sec_hi", "counts", "source_counts"])
        for i in np.flatnonzero(fp):
            r0, s0 = int(pos[i, 0]), int(pos[i, 1])
            w.writerow([kind[i], r0 + 1, r0 + WIN, s0, s0 + WIN - 1, int(counts[i]), int(src[i])])

    lo = (pos[:, 0] // BAND) * BAND
    bands = []
    for b0 in np.unique(lo[fp]):
        m = fp & (lo == b0)
        bands.append({"window_start_channels": f"{b0 + 1}-{b0 + BAND}",
                      "pure_background": int((m & (kind == "pure_background")).sum()),
                      "source_spillover": int((m & (kind == "source_spillover")).sum())})
    with open(out / f"fp_by_channel_maxif{maxif}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bands[0]) if bands else ["window_start_channels"])
        w.writeheader()
        w.writerows(bands)

    pure = kind == "pure_background"
    free = (lab == 0) & (src == 0)
    before = pos[:, 1] + WIN - 1 < SRC_SECONDS[0]
    summary = {
        "maxif": maxif, "threshold_counts": threshold,
        "false_positives": int(fp.sum()),
        "source_spillover": int((kind == "source_spillover").sum()),
        "pure_background": int(pure.sum()),
        "pure_background_before_source_time": int((pure & before).sum()),
        "pure_background_during_or_after": int((pure & ~before).sum()),
        "pure_background_counts_min_max": [int(counts[pure].min()), int(counts[pure].max())] if pure.any() else None,
        "source_free_windows": int(free.sum()),
        "source_free_at_or_above_threshold": int((free & (counts >= threshold)).sum()),
        "source_free_at_or_above_threshold_not_flagged": int((free & (counts >= threshold) & ~flagged).sum()),
        "pure_background_channel_range_1based": [int(pos[pure, 0].min()) + 1, int(pos[pure, 0].max()) + WIN]
        if pure.any() else None,
        "by_channel_band": bands,
    }
    (out / f"fp_summary_maxif{maxif}.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step3", default="data/step3_out")
    ap.add_argument("--step2", default="data/step2_out", help="read the 8-bit gain from step2_params.json")
    ap.add_argument("--step5", default="data/step5_out", help="sweep.csv and runs/ from step5_calibrate.py")
    ap.add_argument("--out", default="data/step5_out")
    ap.add_argument("--maxif", type=int, default=1536, help="the run to break down (saved order)")
    args = ap.parse_args()

    step3, step5, out = Path(args.step3), Path(args.step5), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gain = read_gain(args.step2) or 16
    threshold = -(-args.maxif // gain)                      # a window fires the empty neuron below this
    style()

    rows = read_sweep(step5 / "sweep.csv")
    chosen = next((r for r in rows if r["order"] == "saved" and r["maxif"] == args.maxif), None)
    fig = plot_calibration(rows, chosen)
    fig.savefig(out / "step5_calibration.png")
    plt.close(fig)

    run_npz = step5 / "runs" / f"{run_tag(args.maxif, 'saved', None)}.npz"
    pos, lab, src, counts, flagged, kind = breakdown(step3, run_npz, gain)
    fig = plot_fp(pos, lab, src, counts, flagged, kind, threshold, args.maxif)
    fig.savefig(out / f"step5_fp_maxif{args.maxif}.png")
    plt.close(fig)
    s = tables(out, args.maxif, pos, lab, src, counts, flagged, kind, threshold)

    print(f"MaxIF {args.maxif} (threshold {threshold} counts): {s['false_positives']} false positives = "
          f"{s['source_spillover']} source spillover + {s['pure_background']} pure background")
    print(f"pure background: {s['pure_background_before_source_time']} before the source time, "
          f"{s['pure_background_during_or_after']} during it; counts {s['pure_background_counts_min_max']}; "
          f"window channels {s['pure_background_channel_range_1based']}")
    print(f"source-free windows with >= {threshold} counts: {s['source_free_at_or_above_threshold']}, "
          f"of which {s['source_free_at_or_above_threshold_not_flagged']} matched a stored neuron")
    print("by 32-channel band of the window start (pure / spillover):")
    for bnd in s["by_channel_band"]:
        print(f"  ch {bnd['window_start_channels']:>9}: {bnd['pure_background']:>4} / {bnd['source_spillover']:>4}")
    print(f"saved figures and tables to {out}/")


if __name__ == "__main__":
    main()
