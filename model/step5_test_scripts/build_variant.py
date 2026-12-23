"""Build one pipeline variant for the Phase 5 checks: step 2 and step 3 in one command.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020). Runs the configurable copies
step5_test_scripts/step2_build_images.py and step5_test_scripts/step3_windows.py and writes a
folder in the same format as data/step3_out, so step5_calibrate.py and step5_analyze.py run on
it unchanged.

Run (from the repo root):
    python model/step5_test_scripts/build_variant.py baseline
    python model/step5_test_scripts/build_variant.py pooled_file --detector all --order file --sigma 4.3
    python model/step5_test_scripts/build_variant.py im2uint8 --convert im2uint8
    python model/step5_test_scripts/build_variant.py train_stride1 --train-stride 1
    python model/step5_test_scripts/build_variant.py sigma3 --sigma 3.0 --test-only

Options of this script:
    name                 folder name under --root
    --root data/variants
    --csv data/S1_Table.csv
    --test-only          keep only the test windows. For variants that change only the source or
                         the labels (sigma, seed, rate, peak channel, time rule). The training
                         windows must equal those in --train-from, which is checked; score these
                         variants with neurons already trained, not with step5_calibrate.py.
    --train-from data/step3_out   training windows that a --test-only variant shares
    --no-plot            skip the step 2 and step 3 pictures
    --force              rebuild a variant whose folder holds other settings
Every other option goes to the step 2 or step 3 copy (see their --help):
    step 3: --window --stride --train-stride --time-rule
    step 2: everything else (--detector --order --offset --n-train --n-test --keep-overflow
            --source-model --rate --center --sigma --seed --src-start --src-stop --convert)

Output (in <root>/<name>):
    step2/                      step 2 arrays and step2_params.json
    train_vectors.npy ...       step 3 arrays (no train_* with --test-only), step3_params.json
    variant_params.json         the command, every setting, the gain (null if not a fixed gain),
                                label counts and, with --test-only, the training check

Next, for a variant with training windows:
    python model/step5_calibrate.py --in <root>/<name> --step2 <root>/<name>/step2 \\
        --out <root>/<name>/step5 --maxif 1200:1872:16
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEP3_OPTS = {"--window", "--stride", "--train-stride", "--time-rule"}   # each takes one value


def load_module(name, filename):
    """Import the configurable copy by its path, never model/<filename> of the main pipeline."""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def route(extra):
    """Split the pass-through options into step 2 and step 3 arguments."""
    s2, s3, i = [], [], 0
    while i < len(extra):
        tok = extra[i]
        key = tok.split("=", 1)[0]
        if key in STEP3_OPTS:
            if "=" in tok:
                s3.append(tok); i += 1
            else:
                if i + 1 >= len(extra):
                    raise SystemExit(f"{tok} needs a value")
                s3 += [tok, extra[i + 1]]; i += 2
        else:
            s2.append(tok); i += 1
    return s2, s3


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def quiet(fn, *args):
    """Run a step's main() without its long JSON printout; show it only if the step fails."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            return fn(*args)
    except BaseException:
        sys.stdout.write(buf.getvalue())
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--root", default="data/variants")
    ap.add_argument("--csv", default="data/S1_Table.csv")
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--train-from", default="data/step3_out")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--force", action="store_true")
    a, extra = ap.parse_known_args(argv)
    if not a.name.replace("_", "").replace("-", "").isalnum():
        ap.error("name: letters, digits, _ and - only")
    s2_args, s3_args = route(extra)

    out = Path(a.root) / a.name
    step2_dir = out / "step2"
    vp_path = out / "variant_params.json"
    request = dict(step2=s2_args, step3=s3_args, test_only=a.test_only, csv=a.csv,
                   train_from=a.train_from if a.test_only else None)
    if vp_path.exists() and not a.force:
        old = json.loads(vp_path.read_text()).get("request")
        if old != request:
            raise SystemExit(f"{out} already holds a variant built with other settings:\n  {old}\n"
                             f"use another name, or --force to rebuild it")

    s2 = load_module("variant_step2", "step2_build_images.py")
    s3 = load_module("variant_step3", "step3_windows.py")
    t0 = time.perf_counter()

    plot = ["--no-plot"] if a.no_plot else []
    p2 = quiet(s2.main, [a.csv, "--out", str(step2_dir), *s2_args, *plot])
    s3_argv = ["--in", str(step2_dir), "--out", str(out), *s3_args, *plot]
    if a.test_only:
        s3_argv.append("--no-train")
    p3 = quiet(s3.main, s3_argv)

    train_check = None
    if a.test_only:
        ref = Path(a.train_from) / "train_vectors.npy"
        if not ref.exists():
            raise SystemExit(f"--test-only needs training windows to share: {ref} not found")
        vec, _ = s3.extract(np.load(step2_dir / "train_8bit.npy"), p3["window"], p3["train_stride"])
        same = digest(vec) == digest(np.load(ref))
        train_check = dict(train_from=str(Path(a.train_from)), identical=bool(same))
        if not same:
            vp_path.unlink(missing_ok=True)
            raise SystemExit(f"--test-only refused: this variant's training windows differ from {ref}.\n"
                             f"It changes the data, conversion or windowing, so build it without "
                             f"--test-only and train on it.")

    vp = dict(
        name=a.name, built=time.strftime("%Y-%m-%d %H:%M:%S"),
        command="python " + " ".join([str(Path(sys.argv[0]))] + (argv if argv is not None else sys.argv[1:])),
        request=request,
        step2_settings=p2["settings"], step3_settings=p3["settings"],
        gain=p2["scaling"]["gain"], conversion=p2["scaling"]["rule"],
        mean_rate=round(p2["mean_rate"], 2), n_spectra=p2["n_spectra"], sigma_ch=p2["sigma_ch"],
        injected_mean_per_s=round(p2["source"]["injected_mean"], 2),
        labels=p3["labels"], train_vectors=p3["train"]["n_vectors"], train_unique=p3["train"]["unique"],
        test_vectors=p3["test"]["n_vectors"], train_check=train_check,
        flatten_check=p3["flatten_check"], seconds=round(time.perf_counter() - t0, 1),
    )
    vp_path.write_text(json.dumps(vp, indent=2))

    print(f"variant {a.name} -> {out}  ({vp['seconds']} s)")
    print(f"  data: {p2['settings']['detector']}, order {p2['settings']['order']}, {vp['n_spectra']:,} spectra, "
          f"{vp['mean_rate']} counts/s; train rows {p2['train_rows']}, test rows {p2['test_rows']}")
    print(f"  8-bit: {vp['conversion']} (gain {vp['gain']}); source: {p2['settings']['source_model']}, "
          f"sigma {vp['sigma_ch']} ch, channel {p2['settings']['center']}, {vp['injected_mean_per_s']} counts/s")
    print(f"  windows: {p3['window']}x{p3['window']}, stride {p3['stride_channel']}, train stride "
          f"{p3['train_stride']}, time rule {p3['settings']['time_rule']}")
    print(f"  train {vp['train_vectors']:,} windows ({vp['train_unique']:,} distinct)"
          + ("  [not saved: shared with " + train_check["train_from"] + ", identical]" if a.test_only else ""))
    print(f"  test {vp['test_vectors']:,} windows; labels {vp['labels']}")
    if not a.test_only:
        print(f"next: python model/step5_calibrate.py --in {out} --step2 {step2_dir} --out {out / 'step5'} "
              f"--maxif 1200:1872:16")
    return vp


if __name__ == "__main__":
    main()
