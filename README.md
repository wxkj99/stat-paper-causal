# stat-paper-causal

Lightweight reproducibility repository for the current thesis version. The local
`D:\stat-paper-final` package contains generated data and large full-data curve
CSV files, but those files are intentionally not tracked in git because ordinary
GitHub pushes reject files over 100 MB.

Included retained runs:

- `paper1_ohie_rx`
- `paper1_ohie_doc`
- `paper2_criteo_full_gbt`
- `paper3_ohie_ewm`, including the 500-replication empirical-population Monte Carlo diagnostic
- `paper3_ohie_ewm_oos_2000`, a 2,000-replication half-split OOS Monte Carlo diagnostic

Tracked repository contents:

- experiment code under `src/`
- preprocessing scripts under `preprocess/`
- retained experiment configs under `configs/`
- small run outputs, exported tables, and thesis figures under `runs/` and `reports/`

Large local files not tracked by git:

- `processed/ohie/ohie_processed.csv`
- `processed/criteo/criteo_full.csv`
- `runs/paper2_criteo_full_gbt/gbt_ignore_cost_curve.csv`
- `runs/paper2_criteo_full_gbt/gbt_direct_ratio_curve.csv`
- `runs/paper2_criteo_full_gbt/gbt_direct_roi_curve.csv`

Data SHA256:

- `ohie_processed.csv`: `79825a1b7fee436deed9d25587cc7e13b6e6f6952033ff818572e249bcc268ab`
- `criteo_full.csv`: `3c82af126c91938f877132f5863704dc65db3c779a28a9b0539d28e75331cb42`

Raw data sources:

- OHIE: Harvard Dataverse, `Replication Data for: Oregon Health Insurance Experiment`, https://doi.org/10.7910/DVN/SJG1ED. Download `oregon_puf.zip` after accepting the Dataverse terms and extract it so the `.dta` files are available under `OHIE_Public_Use_Files/OHIE_Data/`.
- Criteo: Criteo AI Lab, `Criteo Uplift Prediction Dataset`, https://ailab.criteo.com/criteo-uplift-prediction-dataset/. Use the unbiased v2.1 file `criteo-research-uplift-v2.1.csv.gz` or an extracted `criteo-uplift-v2.1.csv` at the repository root.

Regenerate processed data:

```bash
uv sync --extra dev --extra r --extra gbt
uv run python preprocess/preprocess_ohie.py
uv run python preprocess/preprocess_criteo.py
```

Re-run retained experiments after the processed files are available:

```bash
uv sync --extra dev --extra r --extra gbt
uv run stat-paper --config configs/paper1_ohie_rx.yaml
uv run stat-paper --config configs/paper1_ohie_doc.yaml
uv run stat-paper-2 --config configs/paper2_criteo_full_gbt.yaml
uv run stat-paper-3 --config configs/paper3_ohie_ewm.yaml
```

This package intentionally excludes manuscript PDFs, LaTeX/source/build files,
raw-data archives, historical or optional runs, tests, caches, bytecode, and
per-unit score CSV outputs.
