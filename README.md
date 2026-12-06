# Predicting Mobile Network Performance in Tunisia from Geospatial Data

Regression on open geospatial data to predict the **average mobile download speed (Mbps)** of each map tile in Tunisia, using **classical machine learning** (no deep learning).

One row = one Ookla Speedtest zoom-16 tile (about 610 m). The project follows the **CRISP-DM** methodology and focuses on clean data preparation, leakage-free feature design, honest validation, and interpretation.

> Mini-project, course *Machine Learning Implementations* (ENIT). Author: **Belsem Jemai** (3ATEL1.DSIC). Supervisor: **Dr. Wafa Mefteh**. Academic year 2026/2027.

## Key results

Spatial cross-validation (honest, pooled, Mbps):

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| **Random Forest** | **45.8** | 72.5 | -0.031 |
| XGBoost | 47.0 | 73.1 | -0.047 |
| Ridge | 47.3 | 115.7 | -1.622 |
| kNN | 47.4 | 73.5 | -0.058 |
| LightGBM | 47.7 | 73.5 | -0.058 |
| Baseline (governorate mean) | 51.2 | 70.8 | 0.016 |

Random Forest gives the lowest typical error (about 11% better than the baseline). Under honest spatial validation the R² stays near zero: most apparent skill is local spatial correlation, and the main missing driver is the cellular network itself (cell towers).

## Repository structure

```
.
├── src/                  # the pipeline and helper scripts
│   ├── pipeline.py         # full pipeline: load, clean, features, CV, models, error analysis
│   ├── download_data.py    # download the open datasets (cross-platform)
│   ├── make_synthetic.py   # generate fake data to dry-run the pipeline with no download
│   └── make_diagram.py     # regenerate the pipeline diagram
├── report/               # written report (PDF) and its LaTeX source
├── presentation/         # slide deck (PPTX and PDF)
└── results/              # example outputs: metric tables and figures
```

## Data sources

| Source | Content | License |
|--------|---------|---------|
| Ookla Speedtest Open Data (mobile) | target and network features | CC BY-NC-SA 4.0 |
| geoBoundaries (ADM1, ADM2) | governorates and delegations | CC BY 4.0 |
| WorldPop (Tunisia) | population density | CC BY 4.0 |
| OpenCellID (optional, not used here) | cell towers | CC BY-SA 4.0 |

Quarter used: Ookla mobile 2026 Q3. The datasets are **not** committed to this repository (size and license); download them with the script below.

## How to run

```bash
pip install -r requirements.txt

# option A: dry-run on fake data (no download)
python src/make_synthetic.py
python src/pipeline.py

# option B: real data
python src/download_data.py          # fills ./data
# then set the file paths in src/pipeline.py (CONFIG block) and run:
python src/pipeline.py
```

Outputs (metric tables, feature importance, predicted vs actual, residual maps) are written to `./outputs`.

## Method in short

1. Decode each tile centroid from its quadkey, clip to Tunisia, drop tiles with fewer than 3 tests, convert kbps to Mbps.
2. Build features: position, governorate, population density, measurement volume, and a **leakage-free** neighbour-speed feature (upload and latency are never used; neighbour speed is computed from training tiles only, in each fold).
3. Validate with **spatial GroupKFold** (honest) and a random split (optimistic reference).
4. Compare a baseline and five models (Ridge, kNN, Random Forest, XGBoost, LightGBM).
5. Interpret: feature importance, spatial vs random gap, and a detailed error analysis on two governorates (Médenine and Tataouine).

## License

Code is released under the MIT License. Data keeps the licenses listed above and is not redistributed here.
