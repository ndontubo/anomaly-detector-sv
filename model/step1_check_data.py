#!/usr/bin/env python3
"""
Step 1 of the Zhou & Abbaszadeh (NSS/MIC 2020) replication:
load the Kromek D3S background dataset (PLoS ONE e0228048, S1 Table),
check it against what the papers say, and look at what the counts
actually look like before any image construction or 8-bit scaling.

Usage:
    python3 step1_check_data.py path/to/S1_Table.csv [--out step1_out]

Outputs (in --out):
    background_counts.npy   uint16 array, shape (seconds, channels)
    epoch_times.npy         float64 array, shape (seconds,)
    summary.txt             the check results printed below
    *.png                   four plots
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPECTED_ROWS = 14077          # both papers
EXPECTED_CHANNELS = 1024       # NSS/MIC paper
EXPECTED_RATE = (40.0, 16.0)   # counts/s, mean ± std
SOURCE_CHANNEL = 100           # where the simulated source peak goes


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, status, msg):
        line = f"[{status:4}] {msg}"
        print(line)
        self.lines.append(line)

    def info(self, msg):
        self("INFO", msg)

    def check(self, ok, msg):
        self("PASS" if ok else "WARN", msg)


def find_columns(df):
    chan_cols = [c for c in df.columns if re.fullmatch(r"\s*s\d+\s*", str(c))]
    if not chan_cols:
        sys.exit("No 's#' channel columns found. Print df.columns and adjust find_columns().")
    chan_cols.sort(key=lambda c: int(re.sub(r"\D", "", str(c))))
    rest = [c for c in df.columns if c not in chan_cols]
    time_col = next((c for c in rest if "time" in str(c).lower()), rest[0] if rest else None)
    return time_col, chan_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="step1_out")
    ap.add_argument("--instrument", default=None,
                    help="keep only rows from this detector, e.g. 'D3S SGM105211'")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r = Report()

    df = pd.read_csv(args.csv)
    if "instrument" in df.columns:
        per = df["instrument"].value_counts().to_dict()
        r.info(f"Detectors in file: {per}")
        if len(per) > 1 and args.instrument is None:
            r("WARN", "More than one detector is interleaved in this file. Rows alternate "
                      "between them, so consecutive rows are NOT consecutive seconds of one "
                      "detector. Rerun with --instrument to check one detector at a time.")
        if args.instrument is not None:
            df = df[df["instrument"] == args.instrument].reset_index(drop=True)
            r.info(f"Kept {len(df)} rows from {args.instrument!r}")
            if df.empty:
                sys.exit("No rows for that instrument name.")
    time_col, chan_cols = find_columns(df)
    r.info(f"Columns: time column = {time_col!r}, {len(chan_cols)} channel columns, "
           f"{len(df.columns) - len(chan_cols) - 1} other columns")

    #shape
    r.check(len(df) == EXPECTED_ROWS or args.instrument is not None,
            f"Rows: {len(df)} (expected {EXPECTED_ROWS} for the whole file)")
    r.check(len(chan_cols) == EXPECTED_CHANNELS,
            f"Channels: {len(chan_cols)} (expected {EXPECTED_CHANNELS})")
    first_idx = int(re.sub(r"\D", "", str(chan_cols[0])))
    last_idx = int(re.sub(r"\D", "", str(chan_cols[-1])))
    r.info(f"Channel names run s{first_idx} .. s{last_idx} "
           f"({'0-based' if first_idx == 0 else '1-based'}). "
           f"Decide what 'channel 100' means and use it everywhere.")
    idx = [int(re.sub(r"\D", "", str(c))) for c in chan_cols]
    r.check(idx == list(range(first_idx, first_idx + len(idx))), "Channel numbers are contiguous")

    #counts
    counts_df = df[chan_cols]
    n_nan = int(counts_df.isna().sum().sum())
    r.check(n_nan == 0, f"Missing values in counts: {n_nan}")
    counts = counts_df.fillna(0).to_numpy(dtype=np.float64)
    r.check(bool(np.all(counts >= 0)), "All counts non-negative")
    r.check(bool(np.all(counts == np.round(counts))), "All counts are integers")
    counts = counts.astype(np.int64)
    col_sums = counts.sum(axis=0)
    last_share = col_sums[-1] / max(1, col_sums.sum())
    r.check(col_sums[-1] < 5 * np.median(col_sums[col_sums > 0]),
            f"Last channel holds {100 * last_share:.2f}% of all counts"
            + (" — far above its neighbours, so it is almost certainly an overflow bin. "
               "Zero it (or drop it) before building images." if col_sums[-1] >= 5 * np.median(col_sums[col_sums > 0]) else ""))
    dead = np.where(col_sums == 0)[0]
    if len(dead):
        lead = int(np.argmax(col_sums > 0))
        r.info(f"{len(dead)} channels never record a count; {lead} of them are the lowest channels "
               f"({chan_cols[0]}..{chan_cols[lead - 1] if lead else chan_cols[0]}), "
               f"which sit below the detector's threshold.")

    # time
    if time_col is not None:
        t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        dt = np.diff(t)
        r.check(bool(np.all(dt > 0)), "Timestamps strictly increasing")
        r.info(f"Time step: median {np.median(dt):.3f} s, min {dt.min():.3f} s, max {dt.max():.3f} s")
        r.info(f"Average spacing between spectra: {(t[-1] - t[0]) / max(1, len(t) - 1):.3f} s")
        n_two = int(np.sum((dt > 1.5) & (dt <= 2.5)))
        if n_two:
            r.info(f"{n_two} steps of exactly 2 s. With whole-second timestamps and spectra "
                   f"slightly more than 1 s apart, these are rounding, not lost data.")
        gaps = np.where(dt > 2.5)[0]
        r.check(len(gaps) == 0,
                f"Real gaps (3 s or longer): {len(gaps)}"
                + (f" (first at row {gaps[0]}, {dt[gaps[0]]:.1f} s). Your image treats "
                   "columns as consecutive seconds, so pick training/test spans with no gaps."
                   if len(gaps) else ""))
        r.info(f"Total span: {(t[-1] - t[0]) / 3600:.2f} h; "
               f"start {pd.to_datetime(t[0], unit='s')} UTC")
    else:
        t = np.arange(len(df), dtype=np.float64)
        r("WARN", "No time column found; using row index as seconds")

    #statistics that drive the 8-bit scaling decision
    totals = counts.sum(axis=1)
    r.check(abs(totals.mean() - EXPECTED_RATE[0]) < 5,
            f"Counts per spectrum: {totals.mean():.1f} ± {totals.std():.1f} "
            f"(papers: {EXPECTED_RATE[0]:.0f} ± {EXPECTED_RATE[1]:.0f})")
    flat = counts.ravel()
    r.info(f"Per-cell counts: {100 * np.mean(flat == 0):.2f}% zero, "
           f"{100 * np.mean(flat == 1):.2f}% one, {100 * np.mean(flat == 2):.3f}% two, "
           f"{100 * np.mean(flat >= 3):.4f}% three or more; max {flat.max()}")
    lo = max(0, SOURCE_CHANNEL - first_idx - 8)
    hi = SOURCE_CHANNEL - first_idx + 8
    win = counts[:, lo:hi]
    r.info(f"Background in channels {SOURCE_CHANNEL - 8}..{SOURCE_CHANNEL + 7} "
           f"(one 16-channel window around the source): {win.sum(axis=1).mean():.2f} counts/s. "
           f"Compare with the ~20 counts/s the source will add.")
    r.info(f"A 16x16 window of background holds ~{16 * win.sum(axis=1).mean():.1f} counts "
           f"spread over 256 cells, so most 8-bit vector components will be 0.")

    #save arrays
    if counts.max() > np.iinfo(np.uint16).max:
        sys.exit("Counts exceed uint16; change the dtype below.")
    np.save(out / "background_counts.npy", counts.astype(np.uint16))
    np.save(out / "epoch_times.npy", t)
    (out / "summary.txt").write_text("\n".join(r.lines) + "\n")

    #plots
    ch = np.arange(first_idx, first_idx + counts.shape[1])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(ch, counts.sum(axis=0) + 1, lw=0.8)
    ax.axvline(SOURCE_CHANNEL, color="r", ls="--", lw=0.8, label=f"source channel {SOURCE_CHANNEL}")
    ax.set(xlabel="channel", ylabel="total counts + 1 (all seconds)",
           title="Summed background spectrum")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "1_summed_spectrum.png", dpi=150)

    fig, ax = plt.subplots(figsize=(10, 4))
    secs = t - t[0]
    ax.plot(secs, totals, lw=0.3, alpha=0.5, label="per second")
    ax.plot(secs, pd.Series(totals).rolling(60, center=True).mean(), lw=1.2, label="60 s mean")
    ax.set(xlabel="seconds since start", ylabel="counts/s", title="Total count rate over time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "2_count_rate.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    vals, freq = np.unique(flat, return_counts=True)
    ax.bar(vals, freq)
    ax.set(yscale="log", xlabel="counts in one channel in one second", ylabel="cells",
           title="How sparse is a single pixel?")
    fig.tight_layout()
    fig.savefig(out / "3_cell_histogram.png", dpi=150)

    n = min(1024, counts.shape[0])
    img = counts[:n].T  # channels x time, like the paper's Fig. 3
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img, origin="lower", aspect="auto", cmap="gray", vmin=0, vmax=max(1, img.max()))
    axes[0].set(xlabel="time (s)", ylabel="channel", title=f"First {n} s, all channels (raw counts)")
    z0, z1 = max(0, 20 - first_idx), 140 - first_idx
    axes[1].imshow(img[z0:z1], origin="lower", aspect="auto", cmap="gray",
                   vmin=0, vmax=max(1, img[z0:z1].max()),
                   extent=[0, n, ch[z0], ch[min(z1, len(ch)) - 1]])
    axes[1].set(xlabel="time (s)", ylabel="channel", title="Channels 20-140 (compare paper Fig. 3)")
    fig.tight_layout()
    fig.savefig(out / "4_raw_image.png", dpi=150)

    print(f"\nWrote arrays, summary and plots to {out.resolve()}")


if __name__ == "__main__":
    main()
