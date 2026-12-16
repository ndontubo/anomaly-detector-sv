"""Step 2: build channel x second images and inject a simulated source.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020), neuromorphic gamma-ray anomaly detection.
Input: PLoS ONE S1 Table CSV (data_nueromorphic.csv).

Run:
    python model/step2_build_images.py data/S1_Table.csv --out data/step2_out

Outputs (in --out):
    train_8bit.npy        uint8, 1024 x 2048  (channels x seconds)
    test_8bit.npy         uint8, 1024 x 1024  (source in seconds 512-1023)
    test_counts.npy       int,   1024 x 1024  raw counts incl. source
    test_source_only.npy  int,   1024 x 1024  injected counts alone (ground truth)
    scaling_comparison.csv
    test_image.png
    step2_params.json    every number/choice made here, for the record
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

N_CH = 1024
DETECTOR = "SGM105211"
N_TRAIN, N_TEST = 2048, 1024
SRC_START, SRC_STOP = 512, 1024          # test seconds that get the source
SRC_RATE = 20.0                          # mean source counts/s
SRC_CENTER = 100                         # 1-based channel (CSV column s100)
SEED = 20201031

# D3S datasheet: < 7% FWHM at 662 keV (CsI(Tl)); FWHM scales ~ sqrt(E)
RES_662 = 0.07
# Background lines used for the channel -> keV calibration: (approx channel, keV)
CAL_LINES = {"Bi-214 609": (251, 609.3), "Bi-214 1120": (449, 1120.3), "K-40 1461": (576, 1460.8)}


# ---------------------------------------------------------------- step 1
def load_detector(csv_path, detector=DETECTOR):
    """One detector's spectra, time-ordered, overflow channel zeroed.
    Returns X (n_seconds x 1024 int array) and the time column."""
    df = pd.read_csv(csv_path)
    det = df[df["instrument"].astype(str).str.contains(detector)]
    det = det.sort_values("time", kind="stable").reset_index(drop=True)
    X = det[[f"s{i}" for i in range(1, N_CH + 1)]].to_numpy(np.int64, copy=True)
    X[:, N_CH - 1] = 0                   # s1024 = overflow bin
    return X, det["time"].to_numpy()


# ---------------------------------------------------------------- step 2
def split(X, n_train=N_TRAIN, n_test=N_TEST):
    """Contiguous, non-overlapping. Returns images as channels x seconds."""
    assert len(X) >= n_train + n_test, "not enough spectra"
    return X[:n_train].T.copy(), X[n_train:n_train + n_test].T.copy()


# ---------------------------------------------------------------- step 4 (sigma)
def _gauss_lin(x, a, mu, s, b0, b1):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2) + b0 + b1 * (x - mu)

def calibrate(X):
    """Fit background-line centroids in the summed spectrum; linear E(ch)."""
    S = X.sum(0).astype(float)
    cents, energies, widths = [], [], {}
    for name, (c0, e) in CAL_LINES.items():
        x = np.arange(c0 - 40, c0 + 40)          # 1-based channels
        y = S[x - 1]
        p, _ = curve_fit(_gauss_lin, x, y, p0=[y.max() - y.min(), c0, 10, y.min(), 0])
        cents.append(p[1]); energies.append(e); widths[name] = abs(p[2])
    slope, offset = np.polyfit(cents, energies, 1)
    return dict(slope=slope, offset=offset, centroids=dict(zip(CAL_LINES, cents)), sigmas_ch=widths)

def sigma_from_resolution(cal, center_ch=SRC_CENTER, res_662=RES_662):
    e = cal["slope"] * center_ch + cal["offset"]
    fwhm_kev = res_662 * 662.0 * np.sqrt(e / 662.0)
    return fwhm_kev / 2.355 / cal["slope"], e, fwhm_kev


# ---------------------------------------------------------------- step 3/5
def simulate_source(n_seconds, sigma, rate=SRC_RATE, center_ch=SRC_CENTER, n_ch=N_CH, rng=None):
    """Poisson(rate) counts per second, each at round(Normal(center_ch, sigma))."""
    rng = np.random.default_rng() if rng is None else rng
    img = np.zeros((n_ch, n_seconds), np.int64)
    n = rng.poisson(rate, n_seconds)
    for t in range(n_seconds):
        ch = np.rint(rng.normal(center_ch, sigma, n[t])).astype(int) - 1   # 0-based row
        ch = ch[(ch >= 0) & (ch < n_ch - 1)]                              # keep out of overflow
        np.add.at(img[:, t], ch, 1)
    return img

def inject(test, sigma, start=SRC_START, stop=SRC_STOP, seed=SEED):
    src = np.zeros_like(test)
    src[:, start:stop] = simulate_source(stop - start, sigma, rng=np.random.default_rng(seed))
    return test + src, src


# ---------------------------------------------------------------- step 6
def to_8bit(counts, gain, k=1, prev=None):
    """Trailing sum over k seconds (causal; prev primes the first k-1), x gain, clip at 255."""
    c = counts
    if k > 1:
        c = np.concatenate([prev[:, -(k - 1):], counts], 1) if prev is not None else \
            np.concatenate([np.zeros((counts.shape[0], k - 1), counts.dtype), counts], 1)
        cs = np.cumsum(np.pad(c, ((0, 0), (1, 0))), 1)
        c = cs[:, k:] - cs[:, :-k]
    return np.minimum(c * gain, 255).astype(np.uint8)

def compare_scalings(train, test, gains=(1, 2, 4, 8, 16, 32, 64), ks=(1, 4, 8, 16)):
    band = slice(SRC_CENTER - 9, SRC_CENTER + 7)   # channels 92-107 (16 ch)
    rows = []
    for k in ks:
        for g in gains:
            tr8, te8 = to_8bit(train, g, k), to_8bit(test, g, k, prev=train)
            rows.append(dict(k=k, gain=g,
                             train_saturated=float((tr8 == 255).mean()),
                             band_saturated=float((te8[band, SRC_START:] == 255).mean()),
                             train_max=int(tr8.max()), test_max=int(te8.max()),
                             levels_used=int(len(np.unique(te8)))))
    return pd.DataFrame(rows)

def pick_scaling(table):
    """Kept rule: no time sum (k=1), largest power-of-2 gain with zero saturation."""
    ok = table[(table.k == 1) & (table.train_saturated == 0) & (table.band_saturated == 0)]
    return int(ok.gain.max())


# ---------------------------------------------------------------- step 7
def plot_test_image(test8, path):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.35))
    ext = [-0.5, test8.shape[1] - 0.5, 0.5, N_CH + 0.5]
    for ax, (lo, hi), title in zip(axs, [(1, N_CH), (60, 140)], ["Full test image", "Zoom"]):
        im = ax.imshow(test8, origin="lower", aspect="auto", cmap="gray", vmin=0,
                       vmax=max(int(test8.max()), 1), interpolation="nearest", extent=ext)
        ax.set_ylim(lo - 0.5, hi + 0.5)
        ax.axvline(SRC_START, color="#C0392B", lw=0.6, ls=":")
        ax.set_xlabel("Test second"); ax.set_title(title, loc="left")
    axs[0].set_ylabel("Channel")
    fig.colorbar(im, ax=axs[1], fraction=0.06, pad=0.03).set_label("8-bit pixel value")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="data/step2_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    X, t = load_detector(a.csv)
    train, test_bg = split(X)

    cal = calibrate(X)
    sigma, e100, fwhm = sigma_from_resolution(cal)
    sigma = round(sigma, 1)

    test, src = inject(test_bg, sigma)

    table = compare_scalings(train, test)
    table.to_csv(out / "scaling_comparison.csv", index=False)
    gain = pick_scaling(table)
    train8, test8 = to_8bit(train, gain), to_8bit(test, gain)

    for name, arr in [("train_8bit", train8), ("test_8bit", test8),
                      ("test_counts", test), ("test_source_only", src)]:
        np.save(out / f"{name}.npy", arr)
    plot_test_image(test8, out / "test_image.png")

    band = slice(SRC_CENTER - 9, SRC_CENTER + 7)
    params = dict(
        detector=DETECTOR, n_spectra=int(len(X)), mean_rate=float(X.sum(1).mean()),
        train_rows=[0, N_TRAIN - 1], test_rows=[N_TRAIN, N_TRAIN + N_TEST - 1],
        train_epoch=[int(t[0]), int(t[N_TRAIN - 1])], test_epoch=[int(t[N_TRAIN]), int(t[N_TRAIN + N_TEST - 1])],
        calibration_keV=dict(slope=cal["slope"], offset=cal["offset"], centroids=cal["centroids"]),
        sigma_reasoning=f"D3S <{RES_662:.0%} FWHM @662 keV, sqrt(E) scaling to ch {SRC_CENTER} "
                        f"({e100:.0f} keV): FWHM {fwhm:.1f} keV -> sigma {sigma} ch",
        sigma_ch=sigma, source=dict(rate=SRC_RATE, center_ch_1based=SRC_CENTER,
                                    test_seconds=[SRC_START, SRC_STOP - 1], seed=SEED,
                                    injected_mean=float(src[:, SRC_START:].sum(0).mean())),
        scaling=dict(rule="fixed gain, saturate at 255, no time sum", gain=gain),
        band_check=dict(counts_per_s_before=float(test[band, :SRC_START].sum(0).mean()),
                        counts_per_s_after=float(test[band, SRC_START:].sum(0).mean()),
                        ch100_pixel_before=float(test8[SRC_CENTER - 1, :SRC_START].mean()),
                        ch100_pixel_after=float(test8[SRC_CENTER - 1, SRC_START:].mean())),
    )
    (out / "step2_params.json").write_text(json.dumps(params, indent=2))
    print(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
