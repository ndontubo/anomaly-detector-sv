"""Phase 5 check: does a different labelling rule for the windows next to channel 100 explain the false positive rate?

Replication of Zhou & Abbaszadeh (NSS/MIC 2020). At MaxIF 1536 the replication flags 333 of 63,497
background test windows (false positive rate 0.52%) against 0.08% in the paper. 226 of the 333 false
positives are background-labelled windows holding injected source counts. check_scoring.py rescores
the saved MaxIF 1536 run under other labelling rules and counting rules. A labelling rule changes only
which test windows count as anomaly, background or unscored; whether each test window fired a neuron
is fixed in the run file, so no retraining is needed.

Run (from the repo root):
    python model/step5_test_scripts/check_scoring.py

Inputs:
    data/step5_out/runs/maxif1536_saved.npz     fired: 1 boolean per test window (64,009); flagged = ~fired
    data/step3_out/test_positions.npy           (row0, sec0) per test window, 0-based
    data/step3_out/test_labels.npy              1 anomaly, 0 background, -1 unscored
    data/step3_out/test_source_counts.npy       injected source counts per test window
    data/step3_out/test_vectors.npy             256 pixel values per test window; counts = sum / gain
    data/step2_out/step2_params.json            source channel (100), source seconds (512-1023), gain (16)
    data/step2_out/test_counts.npy, test_source_only.npy, train_8bit.npy   background counts for test 4

Tests:
    1. False positive rate under 7 labelling rules: strict, guard band of 1 and 2 strides, injected-count
       thresholds of 1, 10, 32 and 64 counts
    2. Window counts for the 15 window-size and stride cells of Tables II and III under each counting
       rule (source row 99 or 100, time rule full or partial, source seconds 512-1023 or 512-1024), and
       which counting rules turn every paper true positive rate into an exact ratio
    3. Clopper-Pearson 95% confidence intervals for 500 of 500, 499 of 500, 333 of 63,497,
       107 of 62,689 and 51 of 63,497
    4. Test-time distribution of the 107 pure-background false positives, and the background rate in
       channels 29-72 for test seconds 0-511, test seconds 512-1023 and the training seconds

Outputs (in --out, default data/step5_checks/scoring):
    scoring_rules.csv, denominators.csv, confidence_intervals.csv, noise_region.json, summary.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

# paper results for 16x16 windows at stride 4 (Zhou & Abbaszadeh 2020, abstract and Section IV)
PAPER = {"neurons": 239, "tpr": 99.80, "fpr": 0.08}

# Table II (true positive rate, %) and Table III (false positive rate, %), keyed by (window, stride)
PAPER_TPR = {(32, 32): 81.25, (32, 16): 88.71, (32, 8): 96.77, (32, 4): 95.67, (32, 2): 94.31,
             (16, 16): 96.88, (16, 8): 97.62, (16, 4): 99.80, (16, 2): 97.17,
             (8, 8): 95.31, (8, 4): 79.53, (8, 2): 82.68,
             (4, 4): 46.88, (4, 2): 67.45,
             (2, 2): 1.18}
PAPER_FPR = {(32, 32): 0.00, (32, 16): 0.03, (32, 8): 0.03, (32, 4): 0.05, (32, 2): 0.07,
             (16, 16): 0.00, (16, 8): 0.00, (16, 4): 0.08, (16, 2): 0.25,
             (8, 8): 0.04, (8, 4): 0.11, (8, 2): 0.14,
             (4, 4): 0.24, (4, 2): 0.40,
             (2, 2): 0.01}


def load_inputs(args):
    """Load the run file, the Step 3 test arrays and the Step 2 parameters into one dict."""
    step2, step3 = Path(args.step2), Path(args.step3)
    p2 = json.loads((step2 / "step2_params.json").read_text())
    gain = p2["scaling"]["gain"]
    vectors = np.load(step3 / "test_vectors.npy")
    p3 = json.loads((step3 / "step3_params.json").read_text())
    return dict(
        flagged=~np.load(args.run)["fired"], # True = flagged as anomaly
        pos=np.load(step3 / "test_positions.npy"), # (row0, sec0), 0-based
        labels=np.load(step3 / "test_labels.npy"), # 1 anomaly, 0 background, -1 unscored
        src_counts=np.load(step3 / "test_source_counts.npy"), # injected counts per test window
        counts=vectors.sum(axis=1, dtype=np.int64) // gain, # total counts per test window
        source_row=p2["source"]["center_ch_1based"] - 1, # 99 = channel 100 (column s100)
        src_seconds=(p2["source"]["test_seconds"][0], p2["source"]["test_seconds"][1] + 1), # (512, 1024), stop exclusive
        gain=gain,
        test_counts=np.load(step2 / "test_counts.npy"), # test image counts, background + source
        test_source=np.load(step2 / "test_source_only.npy"), # injected source counts alone
        train_8bit=np.load(step2 / "train_8bit.npy"), # training image, 8-bit
        window=p3["window"], # 16 = window size in channels and seconds
        stride=p3["stride_channel"], # 4 = stride along channel and time
    )
    
def guard_labels(labels, pos, src_seconds, window, stride, n_strides):
    """Strict labels, plus background windows next to the anomaly rows during the source seconds set to -1.
    
    A background window becomes unscored when the window start row lies within n_strides strides of
    the anomaly start rows (84, 88, 92, 96 for the current labels) and the window overlaps the source
    seconds. n_strides = 1 covers start rows 80 and 100 (channels 81-96 and 101-116);
    n_strides = 2 also covers start rows 76 and 104.
    """
    row0 = pos[:, 0].astype(int)
    sec0 = pos[:, 1].astype(int)
    anomaly_rows = np.unique(row0[labels == 1])
    lo = anomaly_rows.min() - n_strides * stride
    hi = anomaly_rows.max() + n_strides * stride
    start, stop = src_seconds # (512, 1024)
    overlaps_source = (sec0 < stop) & (sec0 + window > start)
    near_anomaly_rows = (row0 >= lo) & (row0 <= hi)
    out = labels.copy()
    out[(labels == 0) & near_anomaly_rows & overlaps_source] = -1
    return out

def count_labels(src_counts, k):
    """Labels from injected source counts alone: anomaly = at least k injected counts,
    background = 0 injected counts, unscored = 1 to k - 1 injected counts. k = 1 leaves no window unscored.
    Under the count-threshold rules, the windows next to channel 100 with many injected counts become anomalies instead of background.
    """
    out = np.zeros(len(src_counts), np.int8)
    out[src_counts >= k] = 1
    out[(src_counts > 0) & (src_counts < k)] = -1
    return out

def score(labels, flagged):
    """scores # of true positives, # of false positives and both tpr and fpr for one label array.
    """
    is_anomaly, is_background = labels == 1, labels == 0
    tp = int(flagged[is_anomaly].sum())
    fp = int(flagged[is_background].sum())
    return dict(n_anomaly=int(is_anomaly.sum()), n_background=int(is_background.sum()), n_unscored=int((labels == -1).sum()), tp=tp, fp=fp, tpr_pct=round(100 * tp / is_anomaly.sum(), 3), fpr_pct=round(100 * fp / is_background.sum(), 4))

def testing_labelling_rules(data):
    """Test 1: score the saved run under 7 labelling rules. Returns 1 row per rule.
    Strict check stops the script if data/step5_out/runs/maxif1536_saved.npz or the data/step3_out/ files differ from the files behind the Phase 5 result.
    Without the strict check, every other number in scoring_rules.csv would be compared against the wrong baseline. 
    """
    rules = {
        "strict": data["labels"],
        "guard1": guard_labels(data["labels"], data["pos"], data["src_seconds"], data["window"], data["stride"], n_strides=1), 
        "guard2": guard_labels(data["labels"], data["pos"], data["src_seconds"], data["window"], data["stride"], n_strides=2),
    }
    for k in (1, 10, 32, 64):
        rules[f"count_ge_{k}"] = count_labels(data["src_counts"], k)
    
    rows = [dict(rule=name, **score(lab, data["flagged"])) for name, lab in rules.items()]
    
    # the strict rule must be matching the phase 5 results at MaxIF = 1536
    strict = rows[0]
    expected = dict(n_anomaly=500, n_background=63497, n_unscored=12, tp=500, fp=333)
    got = {key: strict[key] for key in expected}
    if got != expected:
        raise SystemExit(f"strict rule is not able to reproduce the Phase 5 result: expected {expected}, returned {got}")
    return rows

def write_csv(path, rows):
    """Write a list of dicts with identical keys to the CSV file that is in the function variable path
    """
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    
def main():
    """Parse the arguments, load the inputs, run the tests and write the output files.
    1. make sure to check and run test 1 before writing test 2 and the next tests, i am going to now test this first test
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="data/step5_out/runs/maxif1536_saved.npz")
    ap.add_argument("--step2", default="data/step2_out")
    ap.add_argument("--step3", default="data/step3_out")
    ap.add_argument("--out", default="data/step5_checks/scoring")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_inputs(args)
    # tests 1-4 and summary.json go here (guide sections 3-7) => these are the labelling rules
    rule_rows = testing_labelling_rules(data)
    write_csv(out / "scoring_rules.csv", rule_rows)
    print("test1: false positive rate evaluated/tested under the 7 labelling rules (paper fpr: 0.08%)")
    print(f"  {'rule':<12} {'anomaly':>7} {'background':>10} {'unscored':>8} {'TP':>5} {'FP':>5} "
          f"{'TPR%':>8} {'FPR%':>8}")
    for r in rule_rows:
        print(f"  {r['rule']:<12} {r['n_anomaly']:>7} {r['n_background']:>10} {r['n_unscored']:>8} "
              f"{r['tp']:>5} {r['fp']:>5} {r['tpr_pct']:>8.2f} {r['fpr_pct']:>8.3f}")
    # to add: tests 2-4 and summary.json go here

if __name__ == "__main__":
    main()
