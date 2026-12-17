"""Step 3: cut the step 2 images into 16x16 windows (stride 4) and label them.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020), neuromorphic gamma-ray anomaly detection.
Each 16x16 window flattens to one 256-byte vector, the size of one CM1K neuron's memory.

Run (from the repo root):
    python model/step3_windows.py --in data/step2_out --out data/step3_out

Inputs (from step 2, in --in):
    train_8bit.npy, test_8bit.npy, test_source_only.npy, step2_params.json

Outputs (in --out):
    train_vectors.npy       uint8, 128777 x 256   one row per training window
    test_vectors.npy        uint8,  64009 x 256   one row per test window
    test_labels.npy         int8,   64009         1 anomaly, 0 background, -1 left out of scoring
    test_source_counts.npy  int32,  64009         injected source counts inside each test window
    train_positions.npy     int16,  128777 x 2    (row0, sec0) of each window, 0-based
    test_positions.npy      int16,  64009 x 2
    test_windows.png        label map + source counts per window
    step3_params.json       every number/choice made here, for the record

Choices (checklist, Phase 3):
    window 16 x 16, stride 4 along channel AND time (paper Sec. IV; Fig. 3 arrows)
    window order:  time position outer, channel position inner (every channel position
                   of second 0, then of second 4, ...), the order windows arrive in real time
    flatten order: one second at a time -> byte k = pixel (row0 + k % 16, sec0 + k // 16),
                   i.e. MATLAB's window(:) on a channels x seconds window
    labels: 1  covers channel 100 (row 99) and lies fully inside the source seconds
            -1 covers channel 100 and only partly overlaps the source seconds (not scored)
            0  everything else. Training windows are all background.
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
def label(pos, w=WIN, row=SRC_ROW, start=SRC_START, stop=SRC_STOP):
    r0, t0 = pos[:, 0].astype(int), pos[:, 1].astype(int)
    covers = (r0 <= row) & (row < r0 + w)
    full = (t0 >= start) & (t0 + w <= stop)
    partial = (t0 < stop) & (t0 + w > start) & ~full
    lab = np.zeros(len(pos), np.int8)
    lab[covers & full] = 1
    lab[covers & partial] = -1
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


def plot_windows(lab, pos, src_by_row, path, n_secs, ch_lo=61, ch_hi=141):
    """(a) label of every test window, channels ch_lo..ch_hi; (b) mean injected counts per
    window, by window channel start, for windows fully inside the source seconds."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    rc = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
          "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"}
    with plt.rc_context(rc):
        n_r = int(pos[:, 0].max()) // STRIDE + 1
        n_t = int(pos[:, 1].max()) // STRIDE + 1
        grid = np.empty((n_r, n_t), np.int8)
        grid[pos[:, 0] // STRIDE, pos[:, 1] // STRIDE] = lab
        code = np.select([grid == 0, grid == 1, grid == -1], [0, 1, 2])
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                                   gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.32))
        a.imshow(code, origin="lower", aspect="auto", interpolation="nearest",
                 cmap=ListedColormap([COLORS[0], COLORS[1], COLORS[-1]]), vmin=0, vmax=2,
                 extent=[0, n_t * STRIDE, 1, n_r * STRIDE + 1])
        a.set_ylim(ch_lo, ch_hi)
        a.set_xlim(0, n_secs)
        a.set_xlabel("Window start (test second)")
        a.set_ylabel("Window start (channel)")
        a.set_title(f"{int((lab == 1).sum())} windows over channel 100 count as anomalies")
        a.legend(handles=[Patch(fc=COLORS[1], label=f"Anomaly ({int((lab == 1).sum())})"),
                          Patch(fc=COLORS[-1], label=f"Not scored ({int((lab == -1).sum())})"),
                          Patch(fc=COLORS[0], ec="#8C8C8C", lw=0.5,
                                label=f"Background ({int((lab == 0).sum()):,})".replace(",", " "))],
                 loc="upper left", handlelength=1.0)
        a.axvline(SRC_START, color="#6B6B6B", lw=0.6, ls=":")
        a.text(SRC_START + 8, ch_lo + 3, "source on", color="#6B6B6B", fontsize=8)

        ch = src_by_row[:, 0] + 1                     # 1-based start channel
        m = src_by_row[:, 1]
        is_anom = (src_by_row[:, 0] <= SRC_ROW) & (SRC_ROW < src_by_row[:, 0] + WIN)
        keep = (ch >= ch_lo) & (ch <= ch_hi)
        b.plot(ch[keep & ~is_anom], m[keep & ~is_anom], "o", ms=4, mfc="white", mec="#595959",
               mew=0.8, label="Background")
        b.plot(ch[keep & is_anom], m[keep & is_anom], "o", ms=4.5, color=COLORS[1],
               label="Anomaly")
        b.set_xlim(ch_lo - 2, ch_hi + 2)
        b.set_ylim(-10, m.max() * 1.35)
        b.set_xlabel("Window start (channel)")
        b.set_ylabel("Injected counts per window")
        b.set_title("Source counts spill into neighbouring windows")
        b.legend(loc="upper right", handlelength=1.0)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


#main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/step2_out")
    ap.add_argument("--out", default="data/step3_out")
    a = ap.parse_args(argv)
    inp, out = Path(a.inp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train8 = np.load(inp / "train_8bit.npy")
    test8 = np.load(inp / "test_8bit.npy")
    src = np.load(inp / "test_source_only.npy")
    p2 = json.loads((inp / "step2_params.json").read_text())
    assert p2["source"]["test_seconds"] == [SRC_START, SRC_STOP - 1]
    assert p2["source"]["center_ch_1based"] - 1 == SRC_ROW

    train_vec, train_pos = extract(train8)
    test_vec, test_pos = extract(test8)
    lab = label(test_pos)
    src_n = window_sums(src, test_pos)

    # mean injected counts per window, by channel start, windows fully inside the source seconds
    full = (test_pos[:, 1] >= SRC_START) & (test_pos[:, 1] + WIN <= SRC_STOP)
    rows = np.unique(test_pos[:, 0])
    src_by_row = np.array([[r, src_n[full & (test_pos[:, 0] == r)].mean()] for r in rows])

    for name, arr in [("train_vectors", train_vec), ("test_vectors", test_vec),
                      ("test_labels", lab), ("test_source_counts", src_n),
                      ("train_positions", train_pos), ("test_positions", test_pos)]:
        np.save(out / f"{name}.npy", arr)
    fig = plot_windows(lab, test_pos, src_by_row, out / "test_windows.png", test8.shape[1])
    import matplotlib.pyplot as plt
    plt.close(fig)

    def mean_src(mask):
        return float(src_n[mask].mean()) if mask.any() else None

    anom_rows = sorted({int(r) for r in test_pos[lab == 1, 0]})
    params = dict(
        window=WIN, stride_channel=STRIDE, stride_time=STRIDE, vector_bytes=WIN * WIN,
        window_order="time position outer, channel position inner",
        flatten_order="one second at a time: byte k = pixel (row0 + k % 16, sec0 + k // 16)",
        label_rule=dict(anomaly="covers channel 100 (row 99) and fully inside test seconds 512-1023",
                        excluded="covers channel 100, only partly inside the source seconds; not scored",
                        background="everything else; all training windows"),
        train=dict(image=list(train8.shape), positions=[len(np.unique(train_pos[:, 0])),
                   len(np.unique(train_pos[:, 1]))], n_vectors=int(len(train_vec)),
                   all_zero=int((train_vec.max(1) == 0).sum()), unique=n_unique(train_vec)),
        test=dict(image=list(test8.shape), positions=[len(np.unique(test_pos[:, 0])),
                  len(np.unique(test_pos[:, 1]))], n_vectors=int(len(test_vec)),
                  all_zero=int((test_vec.max(1) == 0).sum()), unique=n_unique(test_vec)),
        labels={LABEL_NAMES[k]: int((lab == k).sum()) for k in (1, -1, 0)},
        anomaly_row0=anom_rows, anomaly_channels_1based=[[r + 1, r + WIN] for r in anom_rows],
        excluded_sec0=sorted({int(t) for t in test_pos[lab == -1, 1]}),
        source_counts_per_window=dict(
            anomaly_mean=mean_src(lab == 1), excluded_mean=mean_src(lab == -1),
            background_mean=mean_src(lab == 0),
            background_with_any=int(((lab == 0) & (src_n > 0)).sum()),
            by_channel_start_full_source={f"{int(r) + 1}-{int(r) + WIN}": round(float(m), 1)
                                          for r, m in src_by_row if 72 <= r <= 112},
            injected_total=int(src.sum())),
        flatten_check=dict(train=flatten_check(train8, train_vec, train_pos),
                           test=flatten_check(test8, test_vec, test_pos)),
    )
    (out / "step3_params.json").write_text(json.dumps(params, indent=2))
    print(json.dumps(params, indent=2))
    return params


if __name__ == "__main__":
    main()
