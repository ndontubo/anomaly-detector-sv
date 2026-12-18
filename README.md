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

### Next
Phase 5: tune MaxIF to about 239 neurons and compare TPR and FPR with the paper.
