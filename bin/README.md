# SDIonModel Compiled Executable Package (Windows x64)

This folder distributes the compiled Windows x64 binary of **SDIonModel 2.4.9** used to generate the regional SD-STEC kriging predictions, three-tier online hierarchical fault diagnosis states (`N`/`S`/`U`/`X`), and leave-one-out (LOO) compact calibration outputs reported in the paper.

## Binary Metadata

- **File**: `SDIonModel.exe` (1.72 MB)
- **Version string**: `SDIonModel 2.4.9 (2026-11-18) default_layered_detector=conditional_loo_v5_5_trial compact20 reference_recovery=vtec default_reference_cusum=4 reference_quarantine=reference_and_target`
- **SHA-256**: `1bea026b032de70dafe50a497469645bc1cbb410bb9d579c64ddf76cd9054e8b`
- **Runtime requirements**: Windows 10/11 (x64) with Microsoft Visual C++ 2015–2022 Redistributable (no external third-party DLLs required).

## Quick Verification

```powershell
.\SDIonModel.exe --version
```

## Running on IPP Observations

1. Edit `SIM_template.opt` to point `input` to a directory containing daily station `.ipp` files and set `output` to your desired prefix.
2. Run:
   ```powershell
   .\SDIonModel.exe SIM_template.opt
   ```
3. The binary writes `*.sd_calibration` (compact20 LOO records), `*.sd_loo_events` (online fault detection & isolation log), and `*.sd_unavailable` (excluded epochs/pairs) into `<input_ipp_dir>/R_IonModel/`.

### Compact20 Output Columns (`*.sd_calibration`)

`day`, `sod`, `target`, `reference`, `receiver`, `error`, `process_sigma`, `measurement_sigma`, `dof`, `Q`, `regional_state`, `regional_available`, `loo_state`, `loo_available`, `rcm2d`, `rfit2d`, `nearest_km`, `hull_km`, `condition_class` (`0:N, 1:S, 2:U, 3:X`), `condition_reason`.
