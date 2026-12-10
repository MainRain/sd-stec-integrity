# Regional SD-STEC Integrity Monitoring (`sd-stec-integrity`)

Open-source Python overbounding library, frozen 36-group lookup table, validation summary datasets, and compiled Windows online monitoring executable accompanying the manuscript:

> **Integrity monitoring of kriging-based regional single-differenced slant TEC corrections using hierarchical fault detection and state-dependent Gaussian overbounding**  
> Yuhang Yang, Xiaodong Ren, Jianfeng Wu, Xuan Le, Linghuo Jian, and Xiaohong Zhang  
> *School of Geodesy and Geomatics, Wuhan University*

---

## Highlights & Key Results (Full-Year 2025 European Multi-GNSS Network)

- **Three-tier online hierarchical fault diagnosis (`SDIonModel 2.4.9`)**: resolves the universal-kriging LOO common-mode blind spot via coordinated reference-satellite, satellite-pair, and station-level screening, confirming **100%** of injected 4–12 TECU reference-satellite step and pulse faults at the first affected epoch and reducing paired SD-STEC RMSE by **73.4%**.
- **Variance-decomposed 36-group LP Gaussian overbounding**:
  - **State N** (24 groups): $H_i = 5.33 \sqrt{D_i + b_g P_i}$ (fixes propagated measurement noise variance $D_i$ and calibrates spatial process variance scaling $b_g$).
  - **States S & U** (6 + 6 groups): $H_i = 5.33 \sqrt{c_{m,g}(D_i + P_i)}$.
- **95-day mutually exclusive validation (`61,248,965` LOO records)**:
  - Reduces overall mean protection bound by **50.5%** vs. pooled calibration (**5.978 → 2.957 TECU**, and **1.579 TECU** median in the high-redundancy interior subgroup).
  - Avoids excessive WAAS-style low-DOF parametric inflation (which reaches 55,956 TECU at $\nu=1$).
  - Achieves an empirical exceedance rate of **$1.96 \times 10^{-7}$** (`12 / 61,248,965`, maximum excess **0.251 TECU**) with stable cross-season and diurnal transfer.

---

## Repository Structure

```text
.
├── bin/
│   ├── SDIonModel.exe                 # Compiled Windows x64 online monitor binary (v2.4.9)
│   ├── SIM_template.opt               # Sanitized runtime configuration template
│   ├── y2025_all_models_simple.txt    # 2025 kriging semi-variogram parameter table
│   └── README.md                      # Binary checksum, CLI usage & compact20 schema
├── sd_stec_overbound/
│   ├── lp_overbound.py                # Two-step LP Gaussian overbounding solver (SciPy HiGHS, bit-for-bit parity)
│   ├── process_search.py              # Feasibility-preserving variance multiplier search
│   ├── lookup_table.py                # 36-group lookup table loader & H_i bound predictor
│   └── compact20.py                   # Reader & published eligibility filter for SDIonModel compact20 outputs
├── data/
│   ├── sample_ipp_2025_doy164.tar.xz  # Full-day 2025 DOY 164 IPP observations (36 European IGS stations)
│   ├── models_36groups.json           # Frozen 36-group calibration parameters
│   ├── models_36groups.csv            # Human-readable table of all 36 groups
│   ├── design_2025_split.json         # Day-disjoint 223 calibration / 95 validation split
│   ├── stations_europe_2025.csv       # 37 European multi-GNSS station metadata
│   └── paper_results/                 # Aggregated summary CSVs backing manuscript tables & figures
└── examples/
    ├── demo_predict_bound.py          # Predict SD-STEC bounds using the frozen 36-group table
    ├── demo_lp_calibration.py         # Run two-step LP calibration on synthetic heavy-tailed data
    └── demo_end_to_end_doy164.py      # Full-day DOY 164 IPP -> SDIonModel.exe -> 36-group bound evaluation
```

---

## Quick Start

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. End-to-End 1-Day Demo (Windows x64: Raw IPP → `SDIonModel.exe` → Protection Bounds)

```powershell
python examples/demo_end_to_end_doy164.py
```

This extracts the included full-day 2025 DOY 164 IPP dataset (`data/sample_ipp_2025_doy164.tar.xz`, 36 stations), executes `bin/SDIonModel.exe` with `bin/SIM_template.opt`, and evaluates the freshly generated compact20 output against the frozen 36-group lookup table.

### 3. Predict Protection Bounds with the Frozen 36-Group Table

```bash
python examples/demo_predict_bound.py
```

### 4. Run Two-Step LP Gaussian Overbounding Calibration Demo

```bash
python examples/demo_lp_calibration.py
```

### 5. Verify the Compiled Online Monitor Binary (Windows x64)

```powershell
.\bin\SDIonModel.exe --version
```

Expected version: `SDIonModel 2.4.9 (2026-11-18) default_layered_detector=conditional_loo_v5_5_trial compact20 reference_recovery=vtec default_reference_cusum=4 reference_quarantine=reference_and_target` (SHA-256: `1bea026b032de70dafe50a497469645bc1cbb410bb9d579c64ddf76cd9054e8b`).

---

## Citation

If you use the frozen 36-group lookup table, Python LP overbounding module, or `SDIonModel` binary package in your research, please cite our accompanying manuscript (see `CITATION.cff`).

## License

Python code and datasets are released under the **MIT License** (see `LICENSE`). `bin/SDIonModel.exe` is provided as a compiled executable for academic research and reproducibility verification.
