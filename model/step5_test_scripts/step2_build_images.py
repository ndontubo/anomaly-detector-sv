"""Step 2 (Phase 5 checks copy): build channel x second images and inject a simulated source.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020), neuromorphic gamma-ray anomaly detection.
Copy of model/step2_build_images.py with the fixed choices turned into settings, for the
Phase 5 checks (checklist checks 3-8, 11, 12). Every default equals the value the main
pipeline uses, so with no options this script writes the same arrays as model/step2_build_images.py.

Run (from the repo root):
    python model/step5_test_scripts/step2_build_images.py data/S1_Table.csv --out data/variants/baseline/step2
    python model/step5_test_scripts/step2_build_images.py data/S1_Table.csv --detector all --order file --out ...
    python model/step5_test_scripts/step2_build_images.py data/S1_Table.csv --convert im2uint8 --out ...
    python model/step5_test_scripts/step2_build_images.py data/S1_Table.csv --sigma 3.0 --seed 7 --out ...

Settings (default = main pipeline):
    --detector SGM105211 | SGM104101 | all      which detector's rows (all = both, as in the file)
    --order time | file                          sort by epoch time, or keep the file's own row order
    --keep-overflow                              do not zero channel 1024 (the overflow bin)
    --offset 0, --n-train 2048, --n-test 1024    where the training and test blocks sit
    --source-model poisson | constant            Poisson(rate) counts per second, or the PLoS ONE
                                                 model c = efficiency x Pois(activity x 1 s), which is
                                                 nearly constant at the rate
    --rate 20, --center 100 (1-based channel), --sigma (default: from D3S resolution), --seed
    --convert auto | gain<N> | uint8 | im2uint8 | mat2gray_per_image | mat2gray_train_max
        auto                 main pipeline rule: largest power-of-2 gain with no saturation (16)
        gain<N>              fixed gain N, saturate at 255 (gain16 = main pipeline)
        uint8                MATLAB uint8(counts): raw counts, saturate at 255 (gain 1)
        im2uint8             MATLAB im2uint8(double counts): any count >= 1 becomes 255
        mat2gray_per_image   MATLAB im2uint8(mat2gray(img)) on each image separately
        mat2gray_train_max   the same, but both images use the training image's min and max

Outputs (in --out): as model/step2_build_images.py, and step2_params.json also holds
"settings" (every option above) and scaling.gain = null when the conversion is not a fixed gain.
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
ACTIVITY_BQ = 2.2e-3 * 3.7e10            # 2.2 mCi (PLoS ONE e0228048) for the "constant" model

# D3S datasheet: < 7% FWHM at 662 keV (CsI(Tl)); FWHM scales ~ sqrt(E)
RES_662 = 0.07
# Background lines used for the channel -> keV calibration: (approx channel, keV)
CAL_LINES = {"Bi-214 609": (251, 609.3), "Bi-214 1120": (449, 1120.3), "K-40 1461": (576, 1460.8)}
CONVERSIONS = ("auto", "uint8", "im2uint8", "mat2gray_per_image", "mat2gray_train_max")


#step 1
def load_detector(csv_path, detector=DETECTOR, order="time", zero_overflow=True):
    """Spectra as an (n_seconds x 1024) int array, plus the time column.
    detector: a serial (rows whose instrument contains it) or None/"all" for every row.
    order: "time" sorts by epoch (stable), "file" keeps the CSV's own row order.
    zero_overflow: set s1024 (the overflow bin) to 0."""
    df = pd.read_csv(csv_path)
    det = df if detector in (None, "all") else df[df["instrument"].astype(str).str.contains(detector)]
    if order == "time":
        det = det.sort_values("time", kind="stable")
    elif order != "file":
        raise ValueError("order must be 'time' or 'file'")
    det = det.reset_index(drop=True)
    X = det[[f"s{i}" for i in range(1, N_CH + 1)]].to_numpy(np.int64, copy=True)
    if zero_overflow:
        X[:, N_CH - 1] = 0                   # s1024 = overflow bin
    return X, det["time"].to_numpy()


#step 2
def split(X, n_train=N_TRAIN, n_test=N_TEST, offset=0):
    """Contiguous, non-overlapping blocks starting at row `offset`. Returns images as channels x seconds."""
    assert offset >= 0 and len(X) >= offset + n_train + n_test, "not enough spectra"
    tr = X[offset:offset + n_train]
    te = X[offset + n_train:offset + n_train + n_test]
    return tr.T.copy(), te.T.copy()


#step 4 (sigma)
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


#step 3 and 5
def source_counts_per_second(n_seconds, rate, model, rng):
    """Detected source counts in each second.
    poisson:  Poisson(rate)                               (main pipeline)
    constant: round(eff * Poisson(A)), A = 2.2 mCi in Bq, eff = rate / A  (PLoS ONE model; the
              Poisson spread of A is ~1e-4 relative, so this is nearly constant at the rate)"""
    if model == "poisson":
        return rng.poisson(rate, n_seconds)
    if model == "constant":
        return np.rint(rate / ACTIVITY_BQ * rng.poisson(ACTIVITY_BQ, n_seconds)).astype(np.int64)
    raise ValueError("source model must be 'poisson' or 'constant'")

def simulate_source(n_seconds, sigma, rate=SRC_RATE, center_ch=SRC_CENTER, n_ch=N_CH, rng=None,
                    model="poisson"):
    """Per-second source counts, each placed at round(Normal(center_ch, sigma))."""
    rng = np.random.default_rng() if rng is None else rng
    img = np.zeros((n_ch, n_seconds), np.int64)
    n = source_counts_per_second(n_seconds, rate, model, rng)
    for t in range(n_seconds):
        ch = np.rint(rng.normal(center_ch, sigma, n[t])).astype(int) - 1   # 0-based row
        ch = ch[(ch >= 0) & (ch < n_ch - 1)]                              # keep out of overflow
        np.add.at(img[:, t], ch, 1)
    return img

def inject(test, sigma, start=SRC_START, stop=SRC_STOP, seed=SEED, rate=SRC_RATE,
           center_ch=SRC_CENTER, model="poisson"):
    src = np.zeros_like(test)
    src[:, start:stop] = simulate_source(stop - start, sigma, rate=rate, center_ch=center_ch,
                                         rng=np.random.default_rng(seed), model=model)
    return test + src, src


#step 6
def to_8bit(counts, gain, k=1, prev=None):
    """Trailing sum over k seconds (causal; prev primes the first k-1), x gain, clip at 255."""
    c = counts
    if k > 1:
        c = np.concatenate([prev[:, -(k - 1):], counts], 1) if prev is not None else \
            np.concatenate([np.zeros((counts.shape[0], k - 1), counts.dtype), counts], 1)
        cs = np.cumsum(np.pad(c, ((0, 0), (1, 0))), 1)
        c = cs[:, k:] - cs[:, :-k]
    return np.minimum(c * gain, 255).astype(np.uint8)

def _im2uint8(v):
    """MATLAB im2uint8 of a double image: clip to [0, 1], x255, round half away from zero."""
    return np.floor(np.clip(v, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

def _mat2gray(a, lo, hi):
    """MATLAB mat2gray(a, [lo hi]): linear map of [lo, hi] to [0, 1], clipped."""
    if hi <= lo:
        return np.zeros(a.shape, float)
    return np.clip((a.astype(float) - lo) / (hi - lo), 0.0, 1.0)

def convert_8bit(train, test, method):
    """Counts -> uint8 for both images. Returns (train8, test8, gain), gain = the fixed integer
    gain where the conversion is one (distance = gain x counts distance), else None."""
    if method.startswith("gain"):
        g = int(method[4:])
        return to_8bit(train, g), to_8bit(test, g), g
    if method == "uint8":
        return to_8bit(train, 1), to_8bit(test, 1), 1
    if method == "im2uint8":
        return _im2uint8(train.astype(float)), _im2uint8(test.astype(float)), None
    if method == "mat2gray_per_image":
        return (_im2uint8(_mat2gray(train, train.min(), train.max())),
                _im2uint8(_mat2gray(test, test.min(), test.max())), None)
    if method == "mat2gray_train_max":
        lo, hi = train.min(), train.max()
        return _im2uint8(_mat2gray(train, lo, hi)), _im2uint8(_mat2gray(test, lo, hi)), None
    raise ValueError(f"unknown conversion {method!r}")

def compare_scalings(train, test, gains=(1, 2, 4, 8, 16, 32, 64), ks=(1, 4, 8, 16),
                     center_ch=SRC_CENTER, start=SRC_START):
    band = slice(center_ch - 9, center_ch + 7)     # 16 channels around the source
    rows = []
    for k in ks:
        for g in gains:
            tr8, te8 = to_8bit(train, g, k), to_8bit(test, g, k, prev=train)
            rows.append(dict(k=k, gain=g,
                             train_saturated=float((tr8 == 255).mean()),
                             band_saturated=float((te8[band, start:] == 255).mean()),
                             train_max=int(tr8.max()), test_max=int(te8.max()),
                             levels_used=int(len(np.unique(te8)))))
    return pd.DataFrame(rows)

def pick_scaling(table):
    """Kept rule: no time sum (k=1), largest power-of-2 gain with zero saturation."""
    ok = table[(table.k == 1) & (table.train_saturated == 0) & (table.band_saturated == 0)]
    return int(ok.gain.max())


#step 7
def plot_test_image(test8, path, start=SRC_START):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.35))
    ext = [-0.5, test8.shape[1] - 0.5, 0.5, N_CH + 0.5]
    for ax, (lo, hi), title in zip(axs, [(1, N_CH), (60, 140)], ["Full test image", "Zoom"]):
        im = ax.imshow(test8, origin="lower", aspect="auto", cmap="gray", vmin=0,
                       vmax=max(int(test8.max()), 1), interpolation="nearest", extent=ext)
        ax.set_ylim(lo - 0.5, hi + 0.5)
        ax.axvline(start, color="#C0392B", lw=0.6, ls=":")
        ax.set_xlabel("Test second"); ax.set_title(title, loc="left")
    axs[0].set_ylabel("Channel")
    fig.colorbar(im, ax=axs[1], fraction=0.06, pad=0.03).set_label("8-bit pixel value")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


#main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="data/variants/baseline/step2")
    ap.add_argument("--detector", default=DETECTOR, help="serial, or 'all' for both detectors")
    ap.add_argument("--order", choices=["time", "file"], default="time")
    ap.add_argument("--keep-overflow", action="store_true", help="do not zero channel 1024")
    ap.add_argument("--offset", type=int, default=0, help="first row of the training block")
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--source-model", choices=["poisson", "constant"], default="poisson")
    ap.add_argument("--rate", type=float, default=SRC_RATE, help="source counts/s")
    ap.add_argument("--center", type=int, default=SRC_CENTER, help="1-based source channel")
    ap.add_argument("--sigma", type=float, default=None, help="source width in channels (default: D3S resolution)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--src-start", type=int, default=SRC_START, help="first test second with the source")
    ap.add_argument("--src-stop", type=int, default=SRC_STOP, help="test second after the last with the source")
    ap.add_argument("--convert", default="auto", help="auto, gain<N>, " + ", ".join(CONVERSIONS[1:]))
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.convert not in CONVERSIONS and not (a.convert.startswith("gain") and a.convert[4:].isdigit()):
        ap.error(f"--convert must be one of {CONVERSIONS} or gain<N>")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    detector = None if a.detector == "all" else a.detector

    X, t = load_detector(a.csv, detector, order=a.order, zero_overflow=not a.keep_overflow)
    train, test_bg = split(X, a.n_train, a.n_test, a.offset)

    cal = calibrate(X)
    sigma_res, e_c, fwhm = sigma_from_resolution(cal, center_ch=a.center)
    if a.sigma is None:
        sigma = round(sigma_res, 1)
        sigma_reasoning = (f"D3S <{RES_662:.0%} FWHM @662 keV, sqrt(E) scaling to ch {a.center} "
                           f"({e_c:.0f} keV): FWHM {fwhm:.1f} keV -> sigma {sigma} ch")
    else:
        sigma = a.sigma
        sigma_reasoning = f"set by --sigma (resolution rule would give {sigma_res:.1f} ch)"

    test, src = inject(test_bg, sigma, start=a.src_start, stop=a.src_stop, seed=a.seed,
                       rate=a.rate, center_ch=a.center, model=a.source_model)

    table = compare_scalings(train, test, center_ch=a.center, start=a.src_start)
    table.to_csv(out / "scaling_comparison.csv", index=False)
    if a.convert == "auto":
        gain = pick_scaling(table)
        train8, test8 = to_8bit(train, gain), to_8bit(test, gain)
        rule = "fixed gain, saturate at 255, no time sum"
    else:
        train8, test8, gain = convert_8bit(train, test, a.convert)
        rule = a.convert

    for name, arr in [("train_8bit", train8), ("test_8bit", test8),
                      ("test_counts", test), ("test_source_only", src)]:
        np.save(out / f"{name}.npy", arr)
    if not a.no_plot:
        plot_test_image(test8, out / "test_image.png", start=a.src_start)

    band = slice(a.center - 9, a.center + 7)
    params = dict(
        detector=a.detector, n_spectra=int(len(X)), mean_rate=float(X.sum(1).mean()),
        train_rows=[a.offset, a.offset + a.n_train - 1],
        test_rows=[a.offset + a.n_train, a.offset + a.n_train + a.n_test - 1],
        train_epoch=[int(t[a.offset]), int(t[a.offset + a.n_train - 1])],
        test_epoch=[int(t[a.offset + a.n_train]), int(t[a.offset + a.n_train + a.n_test - 1])],
        calibration_keV=dict(slope=cal["slope"], offset=cal["offset"], centroids=cal["centroids"]),
        sigma_reasoning=sigma_reasoning,
        sigma_ch=sigma, source=dict(rate=a.rate, center_ch_1based=a.center,
                                    test_seconds=[a.src_start, a.src_stop - 1], seed=a.seed,
                                    model=a.source_model,
                                    injected_mean=float(src[:, a.src_start:a.src_stop].sum(0).mean())),
        scaling=dict(rule=rule, gain=gain),
        band_check=dict(counts_per_s_before=float(test[band, :a.src_start].sum(0).mean()),
                        counts_per_s_after=float(test[band, a.src_start:a.src_stop].sum(0).mean()),
                        ch100_pixel_before=float(test8[a.center - 1, :a.src_start].mean()),
                        ch100_pixel_after=float(test8[a.center - 1, a.src_start:a.src_stop].mean())),
        settings=dict(detector=a.detector, order=a.order, zero_overflow=not a.keep_overflow,
                      offset=a.offset, n_train=a.n_train, n_test=a.n_test,
                      source_model=a.source_model, rate=a.rate, center=a.center, sigma=sigma,
                      seed=a.seed, src_start=a.src_start, src_stop=a.src_stop, convert=a.convert),
    )
    (out / "step2_params.json").write_text(json.dumps(params, indent=2))
    print(json.dumps(params, indent=2))
    return params


if __name__ == "__main__":
    main()
