# Neuromorphic gamma-ray anomaly detector (SystemVerilog)

Replication of Zhou & Abbaszadeh, "Towards Real-Time Machine Learning for
Anomaly Detection", IEEE NSS/MIC 2020.

- `model/` Python reference model and data pipeline
- `rtl/`   SystemVerilog design
- `tb/`    testbenches
- `data/`  dataset and generated files (not committed)

## Data
Background spectra: S1 Table of Romanchek, Liu & Abbaszadeh, PLoS ONE 15(1): e0228048 (2020).

    curl -L -o data/S1_Table.csv "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0228048.s001"

## Checklist
Progress is tracked in the [project checklist](https://docs.google.com/document/d/18s38jBubYsdOEU-LBYMOl-QwD6WBUAo6Gx-TNIAtQ_c/edit?usp=sharing).

## Progress

### Phase 1: Data check (complete)
- Dataset: 14,077 one-second Kromek D3S spectra, 1,024 channels, recorded on the UIUC campus on 2017-10-22.
- The file interleaves two detectors: SGM105211 (7,077 spectra, 27.8 ± 5.3 counts/s) and SGM104101 (7,000 spectra, 52.9 ± 12.0 counts/s). The papers' 40 ± 16 counts/s is the two pooled.
- Main detector: **SGM105211** (no real time gaps). SGM104101 will be used as a cross-check after calibration.
- Source channel 100 = column `s100` (index 99, 0-based).
- Channel 1024 is an overflow bin and is zeroed; channels s1–s16 are below the detector threshold.
- 97.5% of pixels are zero. Background near channel 100 is about 2 counts/s, against the simulated source's 20 counts/s.
- Count rate is steady at 26–30 counts/s (60 s average) over the full 2 hours.

Reproduce:

    python model/step1_check_data.py data/S1_Table.csv --instrument "D3S SGM105211" --out data/step1_out

![Summed background spectrum](docs/figures/1_summed_spectrum.png)
![Raw image, first 1024 s](docs/figures/4_raw_image.png)

### Phase 2: Images and source injection (complete)
- Images are channels (rows) × seconds (columns), one pixel per channel per second, overflow channel zeroed.
- Training image: SGM105211 spectra 1–2,048. Test image: spectra 2,049–3,072 (contiguous, no overlap).
- Energy calibration from background lines (Bi-214 609 and 1120 keV, K-40 1461 keV): E ≈ 2.61 × channel − 47 keV, so channel 100 ≈ 214 keV.
- Source width: σ = 4.3 channels, from the D3S spec (< 7% FWHM at 662 keV) scaled as √E to 214 keV.
- Simulated source: Poisson(20) counts per second placed at round(Normal(100, 4.3)), added only to test seconds 512–1023 (seed 20201031).
- 8-bit scaling: fixed gain ×16 (4-bit left shift), saturating at 255, no summing over time. Largest power-of-2 gain with no saturated pixels.
- Check: counts in channels 92–107 rise from 2.06 to 20.69 counts/s after second 512, and the channel-100 pixel mean rises from 1.9 to 32.1.

Reproduce:

    python model/step2_build_images.py data/S1_Table.csv --out data/step2_out

![Step 2 test image: source band at channel 100 from second 512](docs/figures/step2_test_image.png)

### Phase 3: Windows and labels (complete)
- 16×16 windows at stride 4 along channel and time. Each window flattens to one 256-byte vector, the size of one CM1K neuron's memory.
- Training: 128,777 vectors (253 channel × 509 time positions). Test: 64,009 vectors (253 × 253).
- Flatten order: one second at a time (byte k = pixel (row0 + k mod 16, sec0 + k div 16)). It doesn't change L1 distances and fixes the byte order for the RTL.
- Labels: **anomaly** = window covers channel 100 and lies fully in test seconds 512–1023 (500 windows). Windows over channel 100 that only partly overlap the source time are **not scored** (12). Everything else is **background** (63,497).
- Flatten check passed: rebuilt windows match the image exactly.
- Note for calibration: the windows next to channel 100 (starting at channels 81 and 101) are labelled background but still catch source counts, which can raise the false positive rate.

Reproduce:

    python model/step3_windows.py --in data/step2_out --out data/step3_out

![Step 3 test windows: labels and source counts per window](docs/figures/step3_test_windows.png)

### Phase 4: NeuroMem reference model (complete)
- `model/neuromem.py` is a Python model of the CM1K (NeuroMem) neuron chain and the golden reference for the RTL. It uses the CM1K's integer widths: 256-byte prototypes, 16-bit distance and AIF, 15-bit category with bit 15 as the degenerate flag. Neuron IDs start at 1.
- Rules, from IBM's ZISC patent US5621863 (FIG. 15) and the CM1K Hardware User's Manual v4.0.3:
  - A neuron fires when its L1 distance D < AIF (strict).
  - Learning with category C: if a firing neuron has category C, nothing is stored. Otherwise the next free neuron stores the vector with AIF = min(MaxIF, smallest distance among the firing neurons).
  - Firing neurons of another category AIF reduce their AIF value to equal D. An AIF never goes below MinIF; reaching it sets the degenerate flag.
  - Category 0 never stores a neuron; it only reduces the AIF value of firing nuerons.
  - Winner = smallest distance, then lowest category, then lowest neuron ID. The last step is our choice: the manuals leave exact ties open.
  - Defaults MinIF = 2 and MaxIF = 0x4000. Anomaly = no neuron fired.
- With background-only training there is one category, so no AIF value ever reduces and thus it will always be MaxIF; thus, MaxIF is the only setting that matters for this experiment.
- `model/test_neuromem.py`: 27 unit tests on 4-byte vectors that can be checked by hand (strict firing edge, no uint8 wraparound, Dmin from firing neurons only, MinIF floor, both tie rules, full chain, training order). All pass.
- `model/step4_smoke.py` runs the model on the Phase 3 vectors in their saved order. Training skips repeated windows (44,032 distinct of 128,777), which leaves identical neurons when there is one category; checked against learning every window up to a full 1,024-neuron chain.
- Test runs with differnet MaxIF guessed values in order to observe TPR and FPR:

| MaxIF | Neurons | TPR | FPR |
| --- | --- | --- | --- |
| 3000 | 1 | 99.40% (497/500) | 0.01% (7/63,497) |
| 400 | 1,024 (chain full) | 100% (500/500) | 8.72% (5,540/63,497) |
| Paper | 239 | 99.80% | 0.08% |

- At MaxIF 3000 only one neuron is stored: the all-zero window from the channels below the detector threshold. With gain 16, a window's distance from zero is 16 × its counts, so this neuron acts as a count threshold (about 187 counts) and already beats the paper's FPR. At MaxIF 400 the chain fills early, so those rates are not meaningful. The paper's 239 neurons lie between the two.

Reproduce:

    python -m pytest model/test_neuromem.py -v
    python model/step4_smoke.py --maxif 3000
    python model/step4_smoke.py --maxif 400 --check 20000 --out data/step4_out_maxif400

### Phase 5: Calibration against the paper (in progress)

#### Calibration sweep (complete)

Inputs: the Phase 3 windows in `data/step3_out/`, built from detector SGM105211 (7,077 one-second spectra, mean 27.48 counts/s) with gain 16 and 16×16 windows at stride 4 along channel and time.
- Training set: 128,777 windows from the first 2,048 seconds.
- Test set: 64,009 windows from the next 1,024 seconds. The simulated source (Poisson mean 20 counts/s, peak at channel 100, σ = 4.3 channels) is in test seconds 512–1023.
- Test labels: 500 anomaly windows, 12 unscored windows, 63,497 background windows.
- MinIF = 2. With one training category, no influence field ever shrinks, so MinIF 2 is never reached.

Scripts and runs:
- `model/step5_calibrate.py` trains the NeuroMem model (`model/neuromem.py`) on the 128,777 training windows at one MaxIF value per run and scores the 64,009 test windows.
  - Each run adds one row to `data/step5_out/sweep.csv`.
  - Each run saves the committed neurons and the per-test-window results (fired or not fired, winning neuron, distance) to `data/step5_out/runs/maxif<MaxIF>_<order>[_s<seed>].npz`.
- Runs completed:
  - 43 runs at MaxIF 1200 to 1872 in steps of 16, saved training order.
  - 10 runs at MaxIF 1520 and MaxIF 1536 with shuffled training order, seeds 1 to 5.
  - 2 runs at MaxIF 1520 and MaxIF 1536 with reverse training order.
- `model/step5_analyze.py` reads `data/step5_out/sweep.csv` and `data/step5_out/runs/maxif1536_saved.npz` without retraining. It writes to `data/step5_out/`:
  - `step5_calibration.png` and `step5_fp_maxif1536.png`
  - `fp_windows_maxif1536.csv`, `fp_by_channel_maxif1536.csv` and `fp_summary_maxif1536.json`

Results at MaxIF 1536, the MaxIF value with the neuron count closest to the paper's 239 neurons:

| | This replication (MaxIF 1536) | Paper |
| --- | --- | --- |
| Neurons committed | 226 | 239 |
| True positive rate | 100% (500 of 500 anomaly windows) | 99.80% |
| False positive rate | 0.52% (333 of 63,497 background windows) | 0.08% |

Neurons committed against MaxIF, saved training order:

| MaxIF | Count threshold (MaxIF ÷ 16) | Neurons committed |
| --- | --- | --- |
| 1200 to 1376 | 75 to 86 counts | 1,024 (chain full) |
| 1392 | 87 counts | 1,003 |
| 1520 | 95 counts | 274 |
| 1536 | 96 counts | 226 |
| 1872 | 117 counts | 1 |

Findings from the sweep:

**The trained network acts as a total-count threshold.**
- In the saved training order, the first training window (channels 1–16, seconds 0–15) holds zero counts. Neuron 1 is therefore the all-zero window, with influence field MaxIF.
- 61,986 of the 128,777 training windows (48.1%) hold zero counts.
- With gain 16, the L1 distance between a window and the all-zero neuron equals 16 × the total counts in the window. A training window with fewer than MaxIF ÷ 16 counts fires neuron 1 and commits no new neuron.
- At MaxIF 1536 the count threshold is 96 counts. The training set holds 225 distinct windows with 96 or more counts. The smallest L1 distance between two of the 225 windows is 1,712, larger than MaxIF 1536, so each of the 225 windows commits a neuron.
- Neurons committed = 1 + 225 = 226.

**239 neurons cannot be reached with detector SGM105211 and gain 16.**
- Every pixel value is a multiple of 16, so every L1 distance is a multiple of 16. MaxIF therefore changes the count threshold only in steps of 1 count.
- MaxIF 1505 to 1520 gives a threshold of 95 counts: 273 distinct training windows with 95 or more counts, so 274 neurons.
- MaxIF 1521 to 1536 gives a threshold of 96 counts: 225 distinct training windows, so 226 neurons.
- No MaxIF value gives a neuron count between 226 and 274.

**Training order changes the network only through the first training window.**
- Shuffle seeds 3 and 5 put an all-zero window first. Both gave the same results as the saved order: 274 neurons at MaxIF 1520, 226 neurons at MaxIF 1536, and the same 333 false positives at MaxIF 1536.
- Shuffle seeds 1 and 4 put a window with 2 counts first: 266 neurons (seed 1) and 269 neurons (seed 4) at MaxIF 1536.
- Shuffle seed 2 put a window with 32 counts first: the 1,024-neuron chain filled at MaxIF 1520 and at MaxIF 1536.
- The reverse training order also starts with an all-zero window: the last window of the saved order, at channels 1009–1024 and seconds 2032–2047. The reverse order gave 274 neurons at MaxIF 1520, and 226 neurons with 333 false positives at MaxIF 1536, identical to the saved order.

**The gain of 16 cancels out of the results.**
- The largest pixel value is 80 (5 counts) in the training windows and 128 (8 counts) in the test windows. No pixel saturates at 255.
- Every L1 distance therefore equals 16 × the distance in counts. A different linear gain without saturation rescales MaxIF and leaves neuron counts, true positives and false positives unchanged.

**The true positive rate is 100% (500 of 500) in all 43 runs at MaxIF 1200 to 1872.**

![Neurons committed against MaxIF, and false positive rate against neurons committed](docs/figures/step5_calibration.png)

Left panel: neurons committed against MaxIF for the saved training order and the shuffled training orders, with the paper's 239 neurons marked. Right panel: false positive rate against neurons committed, scored over all background windows and over source-free background windows only, with the paper's result (239 neurons, 0.08%) marked.

False positives at MaxIF 1536 (333 windows):

**226 source-spillover false positives:** background-labelled test windows with injected source counts.
- All 226 windows start at channels 65 to 128: 99 windows start at channels 65–96, and 127 windows start at channels 97–128.
- During the source seconds, test windows starting at channel 101 (channels 101–116) average 142.9 injected counts, above the 96-count threshold.
- 808 background windows hold at least 1 injected count.

**107 pure-background false positives:** background windows with zero injected counts.
- The 107 windows are exactly the 107 source-free test windows with 96 or more counts. The 225 stored high-count neurons fire for 0 of the 107 windows.
- All 107 windows lie within channels 29 to 72 and hold 96 to 113 counts.
- 35 of the 107 windows end before test second 512. The other 72 windows overlap or follow test second 512.

**False positive rate with the source-spillover windows excluded:** 107 of 62,689 source-free background windows = 0.17%, 2.1 times the paper's 0.08%.

![Flagged test windows by time and channel, and counts per source-free background window](docs/figures/step5_fp_maxif1536.png)

Left panel: test time against channel for the 500 true positives, the 226 source-spillover false positives and the 107 pure-background false positives. Right panel: number of source-free background windows against counts per window, flagged and not flagged, with the 96-count threshold marked.

#### Why the results need further checks

The neuron count (226 against 239) and the false positive rate (0.52% against 0.08%) differ from the paper. The paper does not state:
- the labelling rule for windows next to the source channel
- the 8-bit conversion
- the source width σ in channels
- MaxIF

Re-reading the paper (Zhou & Abbaszadeh, IEEE NSS/MIC 2020) and the dataset paper (Romanchek, Liu & Abbaszadeh, PLoS ONE 15(1): e0228048, 2020) gives four candidate explanations:

**Scoring of windows next to channel 100.**
- The paper labels a window an anomaly when the window includes the source channel, and background when the window does not include the source channel.
- Under the paper's rule, the 125 test windows starting at channel 101 during the source seconds (channels 101–116, mean 142.9 injected counts) are background. The anomaly windows starting at channel 85 (channels 85–100) average 178.6 injected counts.
- A count threshold cannot separate windows averaging 142.9 injected counts from windows averaging 178.6 injected counts.
- Flagging the 125 windows starting at channel 101 alone gives a false positive rate of 0.20% (125 of 63,497), above the paper's 0.08%.

**Dataset.**
- The paper reports 14,077 spectra at 40 ± 16 counts/s.
- The full S1 Table, with detectors SGM105211 and SGM104101 interleaved, has 14,077 rows at 40.3 ± 15.6 counts/s.
- This replication uses detector SGM105211 alone: 7,077 spectra at 27.48 counts/s.

**8-bit conversion.** The paper used MATLAB and does not name the conversion. Three common MATLAB conversions differ from the fixed gain of 16:
- `uint8(counts)` keeps raw counts (gain 1, saturation at 255).
- `im2uint8` applied to a double-precision image sets every pixel with 1 or more counts to 255.
- `im2uint8(mat2gray(image))` rescales each image linearly from the image's own minimum and maximum to 0–255.

A conversion giving exactly 239 neurons would be strong evidence for the paper's conversion.

**Source simulation.**
- The PLoS ONE source model draws detected counts as geometric efficiency × Poisson(activity × 1 s), with activity 2.2 mCi.
- At 2.2 mCi the Poisson spread is 1.1 × 10⁻⁴ relative, so detected counts round to 20 in every second.
- This replication draws Poisson(20) counts per second.
- The source peak channel (s100 = 0-based index 99, or a neighbouring channel) and σ (4.3 channels) set the number of injected counts in the windows next to channel 100. Under the paper's labelling rule, σ and the peak channel therefore change the false positive rate.

#### Setup for the checks (complete)

Folder `model/step5_test_scripts/` holds configurable copies of the Phase 2, Phase 3 and Phase 5 scripts. Every default setting equals the value in the main pipeline. The main scripts (`model/step2_build_images.py`, `model/step3_windows.py`, `model/step5_calibrate.py`) are unchanged.

| Script | Purpose | Settings added |
| --- | --- | --- |
| `model/step5_test_scripts/step2_build_images.py` | Copy of `model/step2_build_images.py` | `--detector` (`SGM105211`, `SGM104101` or `all`), `--order` (`time` or `file`), `--offset`, `--n-train`, `--n-test`, `--keep-overflow`, `--source-model` (`poisson` or `constant`), `--rate`, `--center`, `--sigma`, `--seed`, `--src-start`, `--src-stop`, `--convert` (`auto`, `gain<N>`, `uint8`, `im2uint8`, `mat2gray_per_image`, `mat2gray_train_max`) |
| `model/step5_test_scripts/step3_windows.py` | Copy of `model/step3_windows.py` | `--window`, `--stride`, `--train-stride`, `--time-rule` (`full` or `partial`), `--no-train` |
| `model/step5_test_scripts/build_variant.py` | Runs `model/step5_test_scripts/step2_build_images.py` and `model/step5_test_scripts/step3_windows.py` in one command. Writes `data/variants/<name>/` in the format of `data/step3_out/`, plus `data/variants/<name>/variant_params.json` with every setting | `--test-only` (saves only the test windows, after checking that the training windows equal `data/step3_out/train_vectors.npy`), `--train-from`, `--force`, `--no-plot` |
| `model/step5_test_scripts/step5_calibrate.py` | Copy of `model/step5_calibrate.py` for variants | Reads the gain from `data/variants/<name>/step2/step2_params.json`. Accepts conversions without a fixed gain (`maxif_counts` left blank). Takes the vector length from the data (window sizes up to 16×16). Refuses `--test-only` variants. |

Verification of the copies with default settings, run in the Linux virtual machine of the Claude desktop app:
- `model/step5_test_scripts/build_variant.py baseline` reproduced all 10 arrays byte for byte:
  - in `data/step2_out/`: `train_8bit.npy`, `test_8bit.npy`, `test_counts.npy`, `test_source_only.npy`
  - in `data/step3_out/`: `train_vectors.npy`, `test_vectors.npy`, `test_labels.npy`, `test_source_counts.npy`, `train_positions.npy`, `test_positions.npy`
- `model/step5_test_scripts/step5_calibrate.py` on `data/variants/baseline/` at MaxIF 1536 committed 226 neurons. The prototypes, influence fields, categories, degenerate flags and per-test-window results equal `data/step5_out/runs/maxif1536_saved.npz`.

Verification on the Mac:
- `model/step5_test_scripts/build_variant.py baseline` printed the expected summary: 7,077 spectra, gain 16, σ 4.3, 44,032 distinct training windows, labels 500 / 12 / 63,497.
- The array comparison and the MaxIF 1536 retraining on the Mac are not yet run.

#### Planned checks

Run order:
1. `check_scoring.py` first. The labelling rule selected by `check_scoring.py` is used by `check_pipeline.py` and `check_source.py`.
2. `check_pipeline.py`.
3. `check_source.py`, on the pipeline variant selected by `check_pipeline.py`.

| Script | Question | Retraining | Tests | Planned output files |
| --- | --- | --- | --- | --- |
| `check_scoring.py` | Does a different labelling rule for windows next to channel 100 explain the false positive rate of 0.52% against 0.08%? | None. Reads `data/step5_out/runs/maxif1536_saved.npz` and `data/step3_out/` | (1) False positive rate under 7 labelling rules: strict (current); a guard band of 1 stride and of 2 strides around the anomaly windows; anomaly labels from injected-count thresholds of 1, 10, 32 and 64 counts. (2) The counting rules for anomaly and background windows that turn each true positive rate and false positive rate in Tables II and III of the paper into an exact ratio, for example 99.80% = 499 / 500. (3) Clopper-Pearson 95% confidence intervals for 500 of 500 and 499 of 500. (4) Test-time distribution of the 107 pure-background false positives. | `scoring_rules.csv` (one row per labelling rule: true positives, false positives, true positive rate, false positive rate); `denominators.csv` (one row per Table II / Table III cell and counting rule: anomaly and background window counts, match or no match to the paper); summary JSON |
| `check_pipeline.py` | Do the paper's dataset and 8-bit conversion differ from the dataset and 8-bit conversion of this replication? | Yes: a MaxIF sweep per variant | Target: exactly 239 neurons. Variants: (1) detectors SGM105211 and SGM104101 pooled, SGM105211 alone, SGM104101 alone. (2) Time order against file order. (3) Training block offset. (4) 8-bit conversions `uint8`, `im2uint8`, `mat2gray_per_image`, `mat2gray_train_max`, gain 8 and gain 32, each run first at the CM1K default MaxIF 16,384 (0x4000). (5) Training stride 1, 2, 4, 8 and 16. (6) Overflow channel 1024 kept. | `pipeline_variants.csv` (one row per variant: neurons committed at MaxIF 16,384; the MaxIF with the neuron count closest to 239; neuron count, true positive rate and false positive rate at the closest-to-239 MaxIF); plot of neurons committed against MaxIF, one line per variant |
| `check_source.py` | Does the simulated source of this replication differ from the paper's simulated source? | None. Rebuilds only the test image (`build_variant.py --test-only`) and scores the test windows with the neurons trained on the pipeline variant selected by `check_pipeline.py` (at present, the 226 neurons in `data/step5_out/runs/maxif1536_saved.npz`) | (1) σ = 3.0, 4.3 and 7.5 channels. (2) Peak channel 99, 100, 101 and 102. (3) Poisson(20) counts per second against a constant 20 counts per second. (4) 100 or more injection seeds. | `source_variants.csv` (one row per setting: true positive rate, false positive rate, injected counts in the windows starting at channels 81, 101 and 105); seed-spread summary (median and 95% range of the true positive rate and the false positive rate) |
| `model/test_neuromem.py` (additions) | Does `model/neuromem.py` follow the CM1K rules? | None | (1) RBF mode, L1 distance, strict firing (distance < influence field), influence field = MaxIF for a neuron committed when no neuron fires. (2) A second training pass over the 128,777 training windows commits 0 new neurons. | pytest pass or fail |

Reproduce:

    python model/step5_calibrate.py --maxif 1200:1872:16
    python model/step5_calibrate.py --maxif 1520 1536 --order shuffle --seed 1 2 3 4 5
    python model/step5_calibrate.py --maxif 1520 1536 --order reverse
    python model/step5_analyze.py
    python model/step5_test_scripts/build_variant.py baseline
    python model/step5_test_scripts/step5_calibrate.py --in data/variants/baseline --maxif 1536

### Next
1. On the Mac, run the array comparison and `python model/step5_test_scripts/step5_calibrate.py --in data/variants/baseline --maxif 1536`. Confirm 226 neurons, 500 true positives and 333 false positives.
2. Write and run `check_scoring.py`, then `check_pipeline.py`, then `check_source.py`.
3. Record the final MaxIF, MinIF, 8-bit conversion, σ and labelling rule in the project's data-sources doc.
