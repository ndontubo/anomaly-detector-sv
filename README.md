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
![Step 2 test image: source band at channel 100 from second 512](docs/figures/step2_test_image.png)
