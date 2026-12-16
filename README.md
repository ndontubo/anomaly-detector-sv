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
