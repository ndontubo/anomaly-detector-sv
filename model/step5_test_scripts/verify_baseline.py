"""Verify that the Phase 5 check scripts with default settings reproduce the main pipeline exactly.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020). The scripts in model/step5_test_scripts/ are
configurable copies of model/step2_build_images.py, model/step3_windows.py and
model/step5_calibrate.py. Every later Phase 5 check compares a variant with the baseline variant,
so the baseline variant has to equal the main pipeline output exactly. verify_baseline.py runs
the 3 verification steps in one command and writes the result to a JSON file.

Run (from the repo root, with the .venv active):
    python model/step5_test_scripts/verify_baseline.py
    python model/step5_test_scripts/verify_baseline.py --skip-build    # reuse data/variants/baseline/

Steps:
    0. Build data/variants/baseline/ with model/step5_test_scripts/build_variant.py baseline
       (every default setting). Skipped with --skip-build.
    1. Array comparison: the 4 Step 2 arrays in data/variants/baseline/step2/ against
       data/step2_out/ and the 6 Step 3 arrays in data/variants/baseline/ against data/step3_out/.
       Each pair must have the same data type, the same shape and the same value in every element.
    2. Retraining: model/step5_test_scripts/step5_calibrate.py --in data/variants/baseline --maxif 1536.
       The neuron count, true positives and false positives in
       data/variants/baseline/step5/sweep.csv must equal the counts computed from the reference
       run file data/step5_out/runs/maxif1536_saved.npz and the labels in data/step3_out/test_labels.npy
       (226 neurons, 500 true positives, 333 false positives for MaxIF 1536).
    3. Field comparison: the 7 fields of data/variants/baseline/step5/runs/maxif1536_saved.npz
       (protos, aif, cat, deg, fired, nid, dist) must equal the 7 fields of the reference run file.

Output:
    Printed PASS or FAIL for each step, and data/variants/baseline/verification.json with the date,
    the Python, numpy and scipy versions, the platform and every comparison.
    Exit code 0 when every step passes, 1 when any step fails.
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEP2_ARRAYS = ("train_8bit", "test_8bit", "test_counts", "test_source_only")
STEP3_ARRAYS = ("train_vectors", "test_vectors", "test_labels", "test_source_counts",
                "train_positions", "test_positions")
RUN_FIELDS = ("protos", "aif", "cat", "deg", "fired", "nid", "dist")


def compare_arrays(new_path, ref_path):
    """Compare 2 .npy files: data type, shape and every element. Returns a result dict."""
    a, b = np.load(new_path), np.load(ref_path)
    same = a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    out = dict(new=str(new_path), reference=str(ref_path), identical=bool(same),
               dtype=[str(a.dtype), str(b.dtype)], shape=[list(a.shape), list(b.shape)])
    if not same and a.shape == b.shape:
        out["elements_differing"] = int(np.count_nonzero(a != b))
    return out


def run(cmd):
    """Run 1 command (a list of strings) from the repo root, print the command's output, return the exit code."""
    print("  $ " + " ".join(cmd[1:] if cmd[0] == sys.executable else cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in (p.stdout + p.stderr).strip().splitlines():
        print("    " + line)
    return p.returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/variants", help="folder holding the baseline variant folder")
    ap.add_argument("--name", default="baseline", help="name of the baseline variant folder")
    ap.add_argument("--ref-step2", default="data/step2_out", help="main pipeline Step 2 output folder")
    ap.add_argument("--ref-step3", default="data/step3_out", help="main pipeline Step 3 output folder")
    ap.add_argument("--maxif", type=int, default=1536, help="MaxIF of the retraining in step 2")
    ap.add_argument("--ref-run", default=None,
                    help="reference run file (default: data/step5_out/runs/maxif<MaxIF>_saved.npz)")
    ap.add_argument("--skip-build", action="store_true", help="reuse the existing baseline variant folder")
    a = ap.parse_args(argv)

    variant = Path(a.root) / a.name
    ref2, ref3 = Path(a.ref_step2), Path(a.ref_step3)
    ref_run = Path(a.ref_run) if a.ref_run else Path(f"data/step5_out/runs/maxif{a.maxif}_saved.npz")
    for p in (ref2, ref3, ref_run):
        if not p.exists():
            raise SystemExit(f"reference not found: {p}")

    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    report = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), platform=platform.platform(),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy_version,
                  variant=str(variant), maxif=a.maxif, reference_run=str(ref_run), steps={})
    results = {}

    # step 0: build the baseline variant with every default setting
    if a.skip_build:
        print("step 0: build skipped (--skip-build)")
        results["build"] = None
    else:
        print("step 0: build the baseline variant")
        code = run([sys.executable, str(HERE / "build_variant.py"), a.name, "--root", a.root])
        results["build"] = code == 0
        report["steps"]["build"] = dict(exit_code=code)
        if code != 0:
            print("FAIL step 0: build_variant.py exited with code", code)

    # step 1: the 10 arrays
    print("step 1: array comparison")
    arrays = []
    for name in STEP2_ARRAYS:
        arrays.append(compare_arrays(variant / "step2" / f"{name}.npy", ref2 / f"{name}.npy"))
    for name in STEP3_ARRAYS:
        arrays.append(compare_arrays(variant / f"{name}.npy", ref3 / f"{name}.npy"))
    for r in arrays:
        print(f"  {'OK  ' if r['identical'] else 'DIFF'} {r['reference']}")
    results["arrays"] = all(r["identical"] for r in arrays)
    report["steps"]["arrays"] = dict(passed=results["arrays"], comparisons=arrays)
    print(("PASS" if results["arrays"] else "FAIL") + f" step 1: {sum(r['identical'] for r in arrays)} of "
          f"{len(arrays)} arrays identical")

    # step 2: retrain at MaxIF and compare the counts with the reference run file
    print(f"step 2: retraining at MaxIF {a.maxif}")
    code = run([sys.executable, str(HERE / "step5_calibrate.py"), "--in", str(variant), "--maxif", str(a.maxif)])
    ref = np.load(ref_run)
    labels = np.load(ref3 / "test_labels.npy")
    flagged = ~ref["fired"]
    expected = dict(neurons=int(len(ref["protos"])), tp=int(flagged[labels == 1].sum()),
                    fp=int(flagged[labels == 0].sum()))
    got = None
    with open(variant / "step5" / "sweep.csv") as f:
        for row in csv.DictReader(f):
            if int(row["maxif"]) == a.maxif and row["order"] == "saved":
                got = dict(neurons=int(row["neurons"]), tp=int(row["tp"]), fp=int(row["fp"]))
    results["retraining"] = code == 0 and got == expected
    report["steps"]["retraining"] = dict(passed=results["retraining"], exit_code=code,
                                         expected=expected, got=got)
    print(("PASS" if results["retraining"] else "FAIL") + f" step 2: expected {expected}, got {got}")

    # step 3: the 7 fields of the new run file against the reference run file
    print("step 3: field comparison")
    new_run = variant / "step5" / "runs" / f"maxif{a.maxif}_saved.npz"
    new = np.load(new_run)
    fields = {k: bool(new[k].dtype == ref[k].dtype and new[k].shape == ref[k].shape and np.array_equal(new[k], ref[k]))
              for k in RUN_FIELDS}
    for k, same in fields.items():
        print(f"  {'OK  ' if same else 'DIFF'} {k}")
    results["fields"] = all(fields.values())
    report["steps"]["fields"] = dict(passed=results["fields"], new_run=str(new_run), fields=fields)
    print(("PASS" if results["fields"] else "FAIL") + f" step 3: {sum(fields.values())} of {len(fields)} fields identical")

    passed = all(v for v in results.values() if v is not None)
    report["passed"] = passed
    (variant / "verification.json").write_text(json.dumps(report, indent=2))
    print(("VERIFIED" if passed else "NOT VERIFIED") + f": baseline variant {variant} against the main pipeline"
          f" (Python {report['python']}, numpy {report['numpy']}, scipy {report['scipy']})")
    print(f"report: {variant / 'verification.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
