# -*- coding: utf-8 -*-
"""Demo 3 (End-to-End): Raw 1-day IPP observations -> SDIonModel.exe (v2.4.9) -> 36-group protection bounds.

Steps:
  1. Extracts data/sample_ipp_2025_doy164.tar.xz (full-day 2025 DOY 164, 36 European stations).
  2. Generates a temporary runtime .opt file from bin/SIM_template.opt.
  3. Runs bin/SDIonModel.exe to produce compact20 *.sd_calibration and *.sd_loo_events outputs.
  4. Evaluates the freshly generated compact20 records using the frozen 36-group lookup table.
"""
from __future__ import annotations

import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sd_stec_overbound import StateDependentLookupTable, evaluate_compact20_file


def main() -> int:
    exe = REPO_ROOT / "bin" / "SDIonModel.exe"
    archive = REPO_ROOT / "data" / "sample_ipp_2025_doy164.tar.xz"
    tpl_opt = REPO_ROOT / "bin" / "SIM_template.opt"
    sv_file = REPO_ROOT / "bin" / "y2025_all_models_simple.txt"

    if not exe.is_file():
        print(f"Missing executable: {exe}", file=sys.stderr)
        return 1
    if not archive.is_file():
        print(f"Missing sample IPP archive: {archive}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="sd_stec_doy164_") as tmp:
        work = Path(tmp)
        ipp_root = work / "ipp"
        out_root = work / "out"
        ipp_root.mkdir()
        out_root.mkdir()

        t0 = time.time()
        print(f"[1/3] Extracting {archive.name} ...")
        with tarfile.open(archive, "r:xz") as tf:
            tf.extractall(ipp_root)
        ipp_dir = ipp_root / "164"
        n_ipp = len(list(ipp_dir.glob("*.ipp")))
        print(f"      Extracted {n_ipp} station IPP files in {time.time() - t0:.1f}s.")

        # Build sanitized runtime .opt from template (POSIX paths, no whitespace)
        out_prefix = out_root / "SIM_Kriging_universal_stec_2025164.poly"
        lines = []
        for ln in tpl_opt.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("input") and "=" in s:
                lines.append(f"input          = 1 {ipp_dir.resolve().as_posix()}")
            elif s.startswith("output") and "=" in s:
                lines.append(f"output         = {out_prefix.resolve().as_posix()}")
            elif s.startswith("Kriging_para_file") and "=" in s:
                lines.append(f"Kriging_para_file = {sv_file.resolve().as_posix()}")
            else:
                lines.append(ln)
        opt_path = work / "doy164.opt"
        opt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print(f"[2/3] Running {exe.name} on full-day DOY 164 (typically takes ~4–6 minutes on 1 CPU core) ...")
        t1 = time.time()
        proc = subprocess.run([str(exe), str(opt_path)], cwd=str(work), capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"SDIonModel exited with code {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
            return proc.returncode
        native_dir = ipp_dir / "R_IonModel"
        cal_files = list(native_dir.glob("*.sd_calibration"))
        assert len(cal_files) == 1, f"Expected 1 .sd_calibration file in {native_dir}, found {cal_files}"
        cal_path = cal_files[0]
        print(f"      Completed in {time.time() - t1:.1f}s -> {cal_path.name} ({cal_path.stat().st_size / (1024**2):.2f} MB)")

        print("[3/3] Evaluating freshly generated compact20 output with frozen 36-group lookup table ...")
        lut = StateDependentLookupTable.from_json()
        summary = evaluate_compact20_file(cal_path, lut)
        print(f"\n{'State':6s} | {'Eligible N':>10s} | {'RMSE (TECU)':>11s} | {'Mean H':>9s} | {'Median H':>9s} | {'Exceed':>6s}")
        print("-" * 66)
        for st in ("N", "S", "U", "ALL"):
            r = summary[st]
            print(
                f"{st:6s} | {r['n']:10d} | {r['rmse']:11.4f} | {r['mean_H']:9.4f} | {r['median_H']:9.4f} | {r['exceedances']:6d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
