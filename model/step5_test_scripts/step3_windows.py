"""Step 3 (Phase 5 checks copy): cut the step 2 images into windows and label them.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020), neuromorphic gamma-ray anomaly detection.
Copy of model/step3_windows.py with the fixed choices turned into settings, for the Phase 5
checks (checklist checks 2, 5, 7, 11). Every default equals the value the main pipeline uses,
so with no options this script writes the same arrays as model/step3_windows.py.

Run (from the repo root):
    python model/step5_test_scripts/step3_windows.py --in data/variants/baseline/step2 --out data/variants/baseline
    python model/step5_test_scripts/step3_windows.py --in ... --out ... --train-stride 1
    python model/step5_test_scripts/step3_windows.py --in ... --out ... --time-rule partial
    python model/step5_test_scripts/step3_windows.py --in ... --out ... --window 8 --stride 2

Settings (default = main pipeline):
    --no-train           do not save the training vectors (used by build_variant.py --test-only)
    --window 16          window size (channels and seconds); vector length = window^2
    --stride 4           test stride along channel and time
    --train-stride       training stride along channel and time (default: same as --stride)
    --time-rule full     full: anomaly = covers the source channel and lies fully inside the
                               source seconds; windows that only partly overlap them are not scored
                         partial: any overlap with the source seconds counts as anomaly
    The source channel and source seconds are read from step2_params.json (--center,
    --src-start, --src-stop of the step 2 copy).

Outputs (in --out): as model/step3_windows.py. step3_params.json also holds "settings".
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

WIN, STRIDE = 16, 4
SRC_ROW = 99                      # channel 100 (column s100), 0-based row
SRC_START, SRC_STOP = 512, 1024   # test seconds with the source (stop exclusive)
LABEL_NAMES = {1: "anomaly", 0: "background", -1: "excluded"}


#windows
def extract(img, w=WIN, s=STRIDE):
    """All w x w windows at stride s. Returns (vectors n x w*w, positions n x 2 as (row0, sec0)).
    Order: time position outer, channel position inner. Inside a window: one second at a time."""
    v = sliding_window_view(img, (w, w))[::s, ::s]        # (n_rows, n_secs, w_ch, w_t)
    n_r, n_t = v.shape[:2]
    vec = np.ascontiguousarray(v.transpose(1, 0, 3, 2)).reshape(n_t * n_r, w * w)
    rr, tt = np.meshgrid(np.arange(n_r) * s, np.arange(n_t) * s)   # both (n_t, n_r)
    pos = np.column_stack([rr.ravel(), tt.ravel()]).astype(np.int16)
    return vec, pos


def window_sums(img, pos, w=WIN):
    """Sum of img inside each window (used for the injected source counts)."""
    cs = np.pad(img.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    r, t = pos[:, 0].astype(int), pos[:, 1].astype(int)
    return (cs[r + w, t + w] - cs[r, t + w] - cs[r + w, t] + cs[r, t]).astype(np.int32)


#labels
def label(pos, w=WIN, row=SRC_ROW, start=SRC_START, stop=SRC_STOP, time_rule="full"):
    """1 anomaly, 0 background, -1 not scored.
    time_rule full:    anomaly = covers `row` and lies fully inside [start, stop); windows over
                       `row` that only partly overlap the source seconds are -1 (main pipeline)
    time_rule partial: anomaly = covers `row` and overlaps [start, stop) at all; none are -1"""
    r0, t0 = pos[:, 0].astype(int), pos[:, 1].astype(int)
    covers = (r0 <= row) & (row < r0 + w)
    full = (t0 >= start) & (t0 + w <= stop)
    overlap = (t0 < stop) & (t0 + w > start)
    lab = np.zeros(len(pos), np.int8)
    if time_rule == "full":
        lab[covers & full] = 1
        lab[covers & overlap & ~full] = -1
    elif time_rule == "partial":
        lab[covers & overlap] = 1
    else:
        raise ValueError("time_rule must be 'full' or 'partial'")
    return lab


#checks
def flatten_check(img, vec, pos, n=2000, seed=0, w=WIN):
    """Rebuild random windows from their vectors and compare with the image slice."""
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(vec), min(n, len(vec)), replace=False):
        r, t = int(pos[i, 0]), int(pos[i, 1])
        k = np.arange(w * w)
        if not np.array_equal(vec[i], img[r + k % w, t + k // w]):
            return False
    return True


def n_unique(vec):
    return int(len(np.unique(np.ascontiguousarray(vec).view(np.dtype((np.void, vec.shape[1]))))))


#figure
COLORS = {0: "#E6E6E6", 1: "#007B43", -1: "#1A1A1A"}


def plot_windows(lab, pos, src_by_row, path, n_secs, w=WIN, s=STRIDE, row=SRC_ROW, start=SRC_START,
                 ch_lo=61, ch_hi=141):
    """(a) label of every test window, channels ch_lo..ch_hi; (b) mean injected counts per
    window, by window channel start, for windows fully inside the source seconds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    rc = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
          "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"}
    with plt.rc_context(rc):
        n_r = int(pos[:, 0].max()) // s + 1
        n_t = int(pos[:, 1].max()) // s + 1
        grid = np.empty((n_r, n_t), np.int8)
        grid[pos[:, 0] // s, pos[:, 1] // s] = lab
        code = np.select([grid == 0, grid == 1, grid == -1], [0, 1, 2])
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                                   gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.32))
        a.imshow(code, origin="lower", aspect="auto", interpolation="nearest",
                 cmap=ListedColormap([COLORS[0], COLORS[1], COLORS[-1]]), vmin=0, vmax=2,
                 extent=[0, n_t * s, 1, n_r * s + 1])
        a.set_ylim(ch_lo, ch_hi)
        a.set_xlim(0, n_secs)
        a.set_xlabel("Window start (test second)")
        a.set_ylabel("Window start (channel)")
        a.set_title(f"{int((lab == 1).sum())} windows over channel {row + 1} count as anomalies")
        a.legend(handles=[Patch(fc=COLORS[1], label=f"Anomaly ({int((lab == 1).sum())})"),
                          Patch(fc=COLORS[-1], label=f"Not scored ({int((lab == -1).sum())})"),
                          Patch(fc=COLORS[0], ec="#8C8C8C", lw=0.5,
                                label=f"Background ({int((lab == 0).sum()):,})".replace(",", " "))],
                 loc="upper left", handlelength=1.0)
        a.axvline(start, color="#6B6B6B", lw=0.6, ls=":")
        a.text(start + 8, ch_lo + 3, "source on", color="#6B6B6B", fontsize=8)

        ch = src_by_row[:, 0] + 1                     # 1-based start channel
        m = src_by_row[:, 1]
        is_anom = (src_by_row[:, 0] <= row) & (row < src_by_row[:, 0] + w)
        keep = (ch >= ch_lo) & (ch <= ch_hi)
        b.plot(ch[keep & ~is_anom], m[keep & ~is_anom], "o", ms=4, mfc="white", mec="#595959",
               mew=0.8, label="Background")
        b.plot(ch[keep & is_anom], m[keep & is_anom], "o", ms=4.5, color=COLORS[1],
               label="Anomaly")
        b.set_xlim(ch_lo - 2, ch_hi + 2)
        b.set_ylim(-10, max(float(np.nanmax(m)), 1.0) * 1.35)
        b.set_xlabel("Window start (channel)")
        b.set_ylabel("Injected counts per window")
        b.set_title("Source counts spill into neighbouring windows")
        b.legend(loc="upper right", handlelength=1.0)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


#main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="data/variants/baseline/step2")
    ap.add_argument("--out", default="data/variants/baseline")
    ap.add_argument("--window", type=int, default=WIN)
    ap.add_argument("--stride", type=int, default=STRIDE, help="test stride (channel and time)")
    ap.add_argument("--train-stride", type=int, default=None, help="training stride (default: --stride)")
    ap.add_argument("--time-rule", choices=["full", "partial"], default="full")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-train", action="store_true",
                    help="do not save train_vectors.npy / train_positions.npy (test-only variants)")
    a = ap.parse_args(argv)
    inp, out = Path(a.inp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w, s = a.window, a.stride
    s_train = a.train_stride or s

    train8 = np.load(inp / "train_8bit.npy")
    test8 = np.load(inp / "test_8bit.npy")
    src = np.load(inp / "test_source_only.npy")
    p2 = json.loads((inp / "step2_params.json").read_text())
    row = p2["source"]["center_ch_1based"] - 1
    start, stop = p2["source"]["test_seconds"][0], p2["source"]["test_seconds"][1] + 1

    train_vec, train_pos = extract(train8, w, s_train)
    test_vec, test_pos = extract(test8, w, s)
    lab = label(test_pos, w, row, start, stop, a.time_rule)
    src_n = window_sums(src, test_pos, w)

    # mean injected counts per window, by channel start, windows fully inside the source seconds
    full = (test_pos[:, 1] >= start) & (test_pos[:, 1] + w <= stop)
    rows = np.unique(test_pos[:, 0])
    src_by_row = np.array([[r, src_n[full & (test_pos[:, 0] == r)].mean() if (full & (test_pos[:, 0] == r)).any()
                            else np.nan] for r in rows])

    saved = [("test_vectors", test_vec), ("test_labels", lab), ("test_source_counts", src_n),
             ("test_positions", test_pos)]
    if not a.no_train:
        saved += [("train_vectors", train_vec), ("train_positions", train_pos)]
    for name, arr in saved:
        np.save(out / f"{name}.npy", arr)
    if not a.no_plot:
        fig = plot_windows(lab, test_pos, src_by_row, out / "test_windows.png", test8.shape[1],
                           w=w, s=s, row=row, start=start)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def mean_src(mask):
        return float(src_n[mask].mean()) if mask.any() else None

    anom_rows = sorted({int(r) for r in test_pos[lab == 1, 0]})
    rule_full = a.time_rule == "full"
    params = dict(
        window=w, stride_channel=s, stride_time=s, train_stride=s_train, vector_bytes=w * w,
        window_order="time position outer, channel position inner",
        flatten_order=f"one second at a time: byte k = pixel (row0 + k % {w}, sec0 + k // {w})",
        label_rule=dict(
            anomaly=f"covers channel {row + 1} (row {row}) and "
                    + (f"fully inside test seconds {start}-{stop - 1}" if rule_full
                       else f"overlaps test seconds {start}-{stop - 1}"),
            excluded=(f"covers channel {row + 1}, only partly inside the source seconds; not scored"
                      if rule_full else "none"),
            background="everything else; all training windows"),
        train=dict(image=list(train8.shape), positions=[len(np.unique(train_pos[:, 0])),
                   len(np.unique(train_pos[:, 1]))], n_vectors=int(len(train_vec)),
                   all_zero=int((train_vec.max(1) == 0).sum()), unique=n_unique(train_vec)),
        test=dict(image=list(test8.shape), positions=[len(np.unique(test_pos[:, 0])),
                  len(np.unique(test_pos[:, 1]))], n_vectors=int(len(test_vec)),
                  all_zero=int((test_vec.max(1) == 0).sum()), unique=n_unique(test_vec)),
        labels={LABEL_NAMES[k]: int((lab == k).sum()) for k in (1, -1, 0)},
        anomaly_row0=anom_rows, anomaly_channels_1based=[[r + 1, r + w] for r in anom_rows],
        excluded_sec0=sorted({int(t) for t in test_pos[lab == -1, 1]}),
        source_counts_per_window=dict(
            anomaly_mean=mean_src(lab == 1), excluded_mean=mean_src(lab == -1),
            background_mean=mean_src(lab == 0),
            background_with_any=int(((lab == 0) & (src_n > 0)).sum()),
            by_channel_start_full_source={f"{int(r) + 1}-{int(r) + w}": round(float(m), 1)
                                          for r, m in src_by_row
                                          if row - 27 <= r <= row + 13 and not np.isnan(m)},
            injected_total=int(src.sum())),
        flatten_check=dict(train=flatten_check(train8, train_vec, train_pos, w=w),
                           test=flatten_check(test8, test_vec, test_pos, w=w)),
        settings=dict(window=w, stride=s, train_stride=s_train, time_rule=a.time_rule,
                      source_row=row, source_seconds=[start, stop - 1], step2=str(inp),
                      train_saved=not a.no_train),
    )
    (out / "step3_params.json").write_text(json.dumps(params, indent=2))
    print(json.dumps(params, indent=2))
    return params


if __name__ == "__main__":
    main()
