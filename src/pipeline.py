"""
================================================================================
Predicting Mobile Network Performance in Tunisia from Geospatial Data
Regression on Ookla Speedtest open data  --  classical ML, no deep learning
================================================================================

Target : average mobile DOWNLOAD speed per tile, in Mbps.
One row = one Ookla zoom-16 tile (~610 m).

This single script runs the whole pipeline and is written to be DEFENDED at the
oral: every step prints what it does and why. Heavy geo dependencies
(geopandas / rasterio) are OPTIONAL -- if a layer is missing the matching
features are skipped with a warning, so the core pipeline always runs.

Edit the CONFIG block, then:  python pipeline.py
--------------------------------------------------------------------------------
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# =============================== CONFIG =======================================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "outputs")
os.makedirs(OUT, exist_ok=True)

# --- which data quarter you used (STATE IT in the report) ---
OOKLA_QUARTER = "2026-Q3"

# --- input files (PRE-CONFIGURED for your real downloads) ---
# To dry-run on fake data instead, repoint these at the synthetic_* files.
PARQUET_TILES = os.path.join(DATA, "ookla_mobile_2026Q3.parquet")
ADM1_PATH     = os.path.join(DATA, "geoBoundaries-TUN-ADM1.geojson")   # governorates
ADM2_PATH     = os.path.join(DATA, "geoBoundaries-TUN-ADM2.geojson")   # delegations (optional)
WORLDPOP_TIF  = os.path.join(DATA, "tun_worldpop_2020.tif")            # or None
TOWERS_CSV    = None                                                   # OpenCellID (optional)

# name of the field holding the governorate name in the ADM1 file
ADM1_NAME_FIELD = "shapeName"   # geoBoundaries uses "shapeName"

# --- your 2 assigned governorates for the detailed error analysis ---
# (use names exactly as they appear in ADM1_NAME_FIELD)
FOCUS_GOVERNORATES = ["Médenine", "Tataouine"]

# --- modelling choices ---
MIN_TESTS = 3           # drop tiles with fewer than 3 tests (required)
USE_LOG_TARGET = True   # model log1p(speed); speed is right-skewed. Metrics reported in Mbps.
N_SPLITS = 5            # spatial GroupKFold folds
NEIGHBOUR_K = 8         # k for the leak-safe neighbourhood-speed feature
SPATIAL_BLOCK_DEG = 0.25  # size of spatial blocks (deg) used to group CV folds
RANDOM_STATE = 42

# Columns that MUST NEVER be features (co-measured with the target => leakage)
FORBIDDEN_FEATURES = ["avg_u_kbps", "avg_lat_ms", "avg_d_kbps"]
# ==============================================================================


# ------------------------- quadkey -> centroid lon/lat ------------------------
def quadkey_to_tilexy(quadkey):
    x = y = 0
    z = len(quadkey)
    for i, ch in enumerate(quadkey):
        bit = z - 1 - i
        d = int(ch)
        if d & 1:
            x |= (1 << bit)
        if d & 2:
            y |= (1 << bit)
    return x, y, z


def tilexy_to_lonlat(x, y, z):
    n = 2.0 ** z
    lon = x / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y / n))))
    return lon, lat


def quadkeys_to_centroids(quadkeys):
    """Vectorised centroid (lon, lat) for an array of quadkey strings."""
    lons = np.empty(len(quadkeys)); lats = np.empty(len(quadkeys))
    for i, qk in enumerate(quadkeys):
        x, y, z = quadkey_to_tilexy(qk)
        lon0, lat0 = tilexy_to_lonlat(x, y, z)
        lon1, lat1 = tilexy_to_lonlat(x + 1, y + 1, z)
        lons[i] = (lon0 + lon1) / 2.0
        lats[i] = (lat0 + lat1) / 2.0
    return lons, lats


# --------------------------------- load ---------------------------------------
def step(msg):
    print("\n" + "=" * 78 + f"\n# {msg}\n" + "=" * 78)


def load_and_clean():
    step("1. LOAD + CLEAN")
    df = pd.read_parquet(PARQUET_TILES)
    print(f"raw tiles loaded: {len(df):,}")

    # centroids from quadkey
    df["lon"], df["lat"] = quadkeys_to_centroids(df["quadkey"].astype(str).values)

    # filter to Tunisia bounding box first (cheap pre-filter; polygon clip later)
    bbox = (df.lon.between(7.3, 11.8)) & (df.lat.between(30.0, 37.8))
    df = df[bbox].copy()
    print(f"after Tunisia bbox pre-filter: {len(df):,}")

    # REQUIRED: drop tiles with < MIN_TESTS tests
    before = len(df)
    df = df[df["tests"] >= MIN_TESTS].copy()
    print(f"dropped <{MIN_TESTS} tests: {before - len(df):,}  ->  remaining {len(df):,}")

    # target in Mbps
    df["dl_mbps"] = df["avg_d_kbps"] / 1000.0
    df = df[df["dl_mbps"] > 0].copy()
    print(f"target dl_mbps: mean={df.dl_mbps.mean():.2f}  median={df.dl_mbps.median():.2f}  "
          f"max={df.dl_mbps.max():.2f}  skew={df.dl_mbps.skew():.2f}")
    return df.reset_index(drop=True)


# ------------------------ spatial join: governorate ---------------------------
def add_governorate(df):
    step("2. SPATIAL JOIN -> governorate (ADM1) [+ delegation ADM2]")
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except Exception:
        print("geopandas not available -> skipping governorate join. "
              "Install geopandas for region features/error analysis.")
        df["governorate"] = "NA"
        return df, False

    pts = gpd.GeoDataFrame(df, geometry=[Point(xy) for xy in zip(df.lon, df.lat)],
                           crs="EPSG:4326")
    adm1 = gpd.read_file(ADM1_PATH).to_crs("EPSG:4326")[[ADM1_NAME_FIELD, "geometry"]]
    adm1 = adm1.rename(columns={ADM1_NAME_FIELD: "governorate"})
    joined = gpd.sjoin(pts, adm1, how="left", predicate="within").drop(columns="index_right")
    # tiles that fell on a border/outside polygon -> nearest governorate
    miss = joined["governorate"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(pts[miss.values], adm1, how="left")
        joined.loc[miss, "governorate"] = near["governorate"].values
    df = pd.DataFrame(joined.drop(columns="geometry"))
    df = df[df["governorate"].notna()].reset_index(drop=True)
    print(f"tiles assigned to {df.governorate.nunique()} governorates; "
          f"final clipped tiles: {len(df):,}")

    if ADM2_PATH:
        adm2 = gpd.read_file(ADM2_PATH).to_crs("EPSG:4326")
        namecol = [c for c in adm2.columns if "shapeName" in c or "NAME" in c.upper()]
        if namecol:
            adm2 = adm2[[namecol[0], "geometry"]].rename(columns={namecol[0]: "delegation"})
            pts2 = gpd.GeoDataFrame(df, geometry=[Point(xy) for xy in zip(df.lon, df.lat)],
                                    crs="EPSG:4326")
            df = pd.DataFrame(gpd.sjoin(pts2, adm2, how="left", predicate="within")
                              .drop(columns=["geometry", "index_right"]))
            print(f"delegations assigned: {df['delegation'].nunique()}")
    return df, True


# ------------------------ WorldPop population feature -------------------------
def add_population(df):
    step("3. FEATURE -> population density (WorldPop)")
    if not WORLDPOP_TIF:
        print("no WorldPop raster -> skipping population feature.")
        return df
    try:
        import rasterio
    except Exception:
        print("rasterio not available -> skipping population feature.")
        return df
    with rasterio.open(WORLDPOP_TIF) as src:
        nod = src.nodata
        vals = np.array([v[0] for v in src.sample(list(zip(df.lon, df.lat)))], dtype="float64")
    if nod is not None:
        vals = np.where(vals == nod, np.nan, vals)
    vals = np.where(vals < 0, np.nan, vals)
    df["population"] = vals
    df["population"] = df["population"].fillna(df["population"].median())
    df["log_pop"] = np.log1p(df["population"])
    print(f"population sampled: mean={df.population.mean():.1f} "
          f"median={df.population.median():.1f}")
    return df


# ------------------------ OpenCellID tower features ---------------------------
def add_towers(df):
    step("4. FEATURE -> tower density + distance to nearest site (OpenCellID)")
    if not TOWERS_CSV:
        print("no OpenCellID file -> skipping tower features.")
        return df
    try:
        from sklearn.neighbors import BallTree
    except Exception:
        print("sklearn.BallTree unavailable -> skipping tower features.")
        return df
    tw = pd.read_csv(TOWERS_CSV)
    tcol = {c.lower(): c for c in tw.columns}
    lon_c = tcol.get("lon") or tcol.get("longitude") or tcol.get("x")
    lat_c = tcol.get("lat") or tcol.get("latitude") or tcol.get("y")
    tw = tw.dropna(subset=[lon_c, lat_c])
    tree = BallTree(np.radians(tw[[lat_c, lon_c]].values), metric="haversine")
    q = np.radians(df[["lat", "lon"]].values)
    # distance to nearest tower (km)
    dist, _ = tree.query(q, k=1)
    df["dist_tower_km"] = dist[:, 0] * 6371.0
    # tower count within 5 km
    r = 5.0 / 6371.0
    df["towers_5km"] = tree.query_radius(q, r=r, count_only=True)
    print(f"dist_tower_km: median={df.dist_tower_km.median():.2f} ; "
          f"towers_5km: median={df.towers_5km.median():.0f}")
    return df


# ------------------- leak-safe neighbourhood-speed feature --------------------
def to_xy_metres(lon, lat):
    """Cheap equirectangular projection to metres for local KNN (Tunisia-sized)."""
    lat0 = np.radians(np.mean(lat))
    x = np.radians(lon) * 6371000.0 * np.cos(lat0)
    y = np.radians(lat) * 6371000.0
    return np.column_stack([x, y])


def neighbour_speed(train_xy, train_y, query_xy, k, exclude_self):
    """
    Mean download speed of the k nearest TRAINING tiles.
    - exclude_self=True for querying the training tiles themselves (drops the
      zero-distance self match) -> no tile ever sees its own target.
    - exclude_self=False for test/query tiles (self is not in the train set).
    This function is ONLY ever fed training targets => no leakage across the split.
    """
    from sklearn.neighbors import NearestNeighbors
    kk = k + 1 if exclude_self else k
    nn = NearestNeighbors(n_neighbors=min(kk, len(train_y))).fit(train_xy)
    _, idx = nn.kneighbors(query_xy)
    if exclude_self:
        idx = idx[:, 1:]          # drop the self match
    else:
        idx = idx[:, :k]
    return train_y[idx].mean(axis=1)


# --------------------------------- models -------------------------------------
def build_models():
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import lightgbm as lgb

    models = {
        "Ridge (linear)": Pipeline([("sc", StandardScaler()),
                                    ("m", Ridge(alpha=1.0))]),
        "kNN": Pipeline([("sc", StandardScaler()),
                         ("m", KNeighborsRegressor(n_neighbors=10))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=3,
            n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=RANDOM_STATE),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=RANDOM_STATE, verbose=-1),
    }
    return models


def metrics_mbps(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


# --------------------------- cross-validated evaluation -----------------------
def run_cv(df, have_geo, base_cols, gov_dummies, y, y_model, xy, folds, label):
    """One cross-validation pass over the given folds. The leak-safe neighbour
    feature is rebuilt inside every fold from TRAIN tiles only, so the same code
    is honest for both the spatial and the random split. Metrics are POOLED over
    all out-of-fold predictions (one estimate over every tile) -> more stable
    than averaging per-fold (a single bad fold cannot drag the R2 to -inf)."""
    models = build_models()
    names = ["Baseline (governorate mean)"] + list(models.keys())
    oof = {n: np.full(len(df), np.nan) for n in names}  # out-of-fold predictions

    for fold, (tr, te) in enumerate(folds, 1):
        nf_tr = neighbour_speed(xy[tr], y[tr], xy[tr], NEIGHBOUR_K, exclude_self=True)
        nf_te = neighbour_speed(xy[tr], y[tr], xy[te], NEIGHBOUR_K, exclude_self=False)
        Xtr = df.iloc[tr][base_cols].copy(); Xtr["neigh_speed"] = nf_tr
        Xte = df.iloc[te][base_cols].copy(); Xte["neigh_speed"] = nf_te
        if gov_dummies is not None:
            Xtr = pd.concat([Xtr, gov_dummies.iloc[tr]], axis=1)
            Xte = pd.concat([Xte, gov_dummies.iloc[te]], axis=1)

        # baseline: mean target per governorate (fallback national mean)
        nat = y[tr].mean()
        if have_geo:
            gmean = df.iloc[tr].assign(y=y[tr]).groupby("governorate")["y"].mean()
            base_pred = df.iloc[te]["governorate"].map(gmean).fillna(nat).values
        else:
            base_pred = np.full(len(te), nat)
        oof["Baseline (governorate mean)"][te] = base_pred

        for name, mdl in models.items():
            mdl.fit(Xtr.values, y_model[tr])
            pred = mdl.predict(Xte.values)
            if USE_LOG_TARGET:
                pred = np.expm1(pred)
            oof[name][te] = np.clip(pred, 0, None)

    rows = []
    for n in names:
        mae, rmse, r2 = metrics_mbps(y, oof[n])   # pooled over all tiles
        rows.append(dict(model=n, MAE_Mbps=mae, RMSE_Mbps=rmse, R2=r2))
    res = pd.DataFrame(rows).sort_values("MAE_Mbps").reset_index(drop=True)
    print(f"\n--- {label} CV  (pooled, Mbps) ---")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return res, oof


def evaluate(df, have_geo):
    step("5. CROSS-VALIDATION  -  SPATIAL vs RANDOM  (baseline + 5 models)")
    from sklearn.model_selection import GroupKFold, KFold

    # --- base feature columns (NEVER upload / latency / download) ---
    base_cols = ["lon", "lat", "tests", "devices"]
    for extra in ["log_pop", "dist_tower_km", "towers_5km"]:  # log_pop only (not raw pop: collinear)
        if extra in df.columns:
            base_cols.append(extra)
    assert not any(c in base_cols for c in FORBIDDEN_FEATURES), "LEAKAGE: forbidden col used!"
    print("base features:", base_cols)

    gov_dummies = pd.get_dummies(df["governorate"], prefix="gov") if have_geo else None
    y = df["dl_mbps"].values
    y_model = np.log1p(y) if USE_LOG_TARGET else y
    xy = to_xy_metres(df["lon"].values, df["lat"].values)

    # spatial blocks -> groups so neighbouring tiles stay in the same fold
    bx = np.floor(df["lon"].values / SPATIAL_BLOCK_DEG).astype(np.int64)
    by = np.floor(df["lat"].values / SPATIAL_BLOCK_DEG).astype(np.int64)
    block_key = (bx + 10000) * 100000 + (by + 10000)
    blocks = pd.factorize(block_key)[0]
    n_groups = len(np.unique(blocks))
    n_splits = min(N_SPLITS, n_groups)
    print(f"spatial blocks: {n_groups}  ->  {n_splits}-fold GroupKFold  +  "
          f"{N_SPLITS}-fold random KFold (for comparison)")

    spatial_folds = list(GroupKFold(n_splits=n_splits).split(xy, y_model, groups=blocks))
    random_folds = list(KFold(n_splits=N_SPLITS, shuffle=True,
                              random_state=RANDOM_STATE).split(xy))

    # SPATIAL = the honest headline estimate (generalising to UNSEEN regions)
    res_sp, oof_sp = run_cv(df, have_geo, base_cols, gov_dummies, y, y_model, xy,
                            spatial_folds, "SPATIAL (honest: unseen regions)")
    # RANDOM = optimistic estimate (neighbours leak across the split spatially)
    res_rd, oof_rd = run_cv(df, have_geo, base_cols, gov_dummies, y, y_model, xy,
                            random_folds, "RANDOM (optimistic)")

    res_sp.to_csv(os.path.join(OUT, "cv_results_spatial.csv"), index=False)
    res_rd.to_csv(os.path.join(OUT, "cv_results_random.csv"), index=False)
    res_sp.to_csv(os.path.join(OUT, "cv_results.csv"), index=False)  # headline = spatial

    # --- comparison table: the autocorrelation story in one place ---
    cmp = (res_sp.set_index("model")[["MAE_Mbps", "R2"]]
           .rename(columns={"MAE_Mbps": "MAE_spatial", "R2": "R2_spatial"})
           .join(res_rd.set_index("model")[["MAE_Mbps", "R2"]]
                 .rename(columns={"MAE_Mbps": "MAE_random", "R2": "R2_random"}))
           .reset_index().sort_values("MAE_spatial"))
    cmp.to_csv(os.path.join(OUT, "cv_comparison.csv"), index=False)
    print("\n--- SPATIAL vs RANDOM (pooled, Mbps) ---")
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nReading: R2_random >> R2_spatial means most of the apparent skill is "
          "local spatial autocorrelation; the SPATIAL numbers are the honest ones "
          "for predicting UNMEASURED areas.")

    best = res_sp.iloc[0]["model"]
    return res_sp, oof_sp, best, base_cols, gov_dummies, y, xy, blocks


# --------------------------- final fit + importances --------------------------
def final_model_importance(df, base_cols, gov_dummies, y, xy, best_name):
    step(f"6. FINAL MODEL + FEATURE IMPORTANCE  (best = {best_name})")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_model = np.log1p(y) if USE_LOG_TARGET else y
    nf = neighbour_speed(xy, y, xy, NEIGHBOUR_K, exclude_self=True)
    X = df[base_cols].copy(); X["neigh_speed"] = nf
    if gov_dummies is not None:
        X = pd.concat([X.reset_index(drop=True), gov_dummies.reset_index(drop=True)], axis=1)

    mdl = build_models().get(best_name)
    if mdl is None:  # best was the baseline -> still show a tree model's importances
        mdl = build_models()["RandomForest"]; best_name = "RandomForest"
    mdl.fit(X.values, y_model)

    # importance: native for tree models, permutation importance otherwise
    # (permutation importance is model-agnostic -> always produces a plot).
    core = mdl.named_steps["m"] if hasattr(mdl, "named_steps") else mdl
    if hasattr(core, "feature_importances_"):
        imp = pd.Series(core.feature_importances_, index=X.columns).sort_values(ascending=False)
        kind = "impurity"
    else:
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split
        Xtr, Xte, ytr, yte = train_test_split(X.values, y_model, test_size=0.2,
                                               random_state=RANDOM_STATE)
        mdl.fit(Xtr, ytr)
        pi = permutation_importance(mdl, Xte, yte, n_repeats=10,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
        mdl.fit(X.values, y_model)  # refit on all data
        kind = "permutation"
    imp.head(15)[::-1].plot(kind="barh", figsize=(7, 5))
    plt.title(f"Feature importance ({kind}) - {best_name}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "feature_importance.png"), dpi=130)
    plt.close()
    imp.to_csv(os.path.join(OUT, "feature_importance.csv"))
    print(f"top features ({kind}):\n", imp.head(10).to_string())
    return mdl


# ------------------------------ error analysis --------------------------------
def error_analysis(df, oof, best_name, have_geo):
    step("7. ERROR ANALYSIS  (focus governorates)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = oof[best_name]
    df = df.copy()
    df["pred"] = pred
    df["resid"] = df["dl_mbps"] - df["pred"]
    df["abs_err"] = df["resid"].abs()

    # per-governorate error table
    if have_geo:
        per = (df.groupby("governorate")
                 .agg(n=("dl_mbps", "size"), mean_speed=("dl_mbps", "mean"),
                      MAE=("abs_err", "mean"))
                 .sort_values("MAE", ascending=False))
        per.to_csv(os.path.join(OUT, "per_governorate_error.csv"))
        print("worst governorates by MAE:\n", per.head(8).to_string())

    # predicted vs actual (all tiles)
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(df["dl_mbps"], df["pred"], s=4, alpha=0.3)
    lim = [0, df["dl_mbps"].quantile(0.99)]
    plt.plot(lim, lim, "r--", lw=1)
    plt.xlabel("actual (Mbps)"); plt.ylabel("predicted (Mbps)")
    plt.title(f"Predicted vs actual - {best_name}")
    plt.xlim(lim); plt.ylim(lim); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "pred_vs_actual.png"), dpi=130); plt.close()

    # residual map for the 2 focus governorates
    if have_geo:
        foc = df[df["governorate"].isin(FOCUS_GOVERNORATES)]
        if len(foc):
            plt.figure(figsize=(7, 6))
            vmax = foc["resid"].abs().quantile(0.95) or 1
            sc = plt.scatter(foc["lon"], foc["lat"], c=foc["resid"], s=12,
                             cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            plt.colorbar(sc, label="residual (Mbps)  [+ = under-predicted]")
            plt.xlabel("lon"); plt.ylabel("lat")
            plt.title(f"Residual map - focus governorates {FOCUS_GOVERNORATES}")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT, "focus_residual_map.png"), dpi=130); plt.close()
            fmae = foc.groupby("governorate")["abs_err"].mean()
            print("\nfocus governorates MAE (Mbps):\n", fmae.to_string())
        else:
            print(f"WARNING: no tiles in FOCUS_GOVERNORATES={FOCUS_GOVERNORATES}. "
                  f"Available: {sorted(df.governorate.unique())[:10]} ...")

    df[["quadkey", "lon", "lat", "governorate", "dl_mbps", "pred", "resid"]].to_csv(
        os.path.join(OUT, "tile_predictions.csv"), index=False)
    print("\nsaved: outputs/pred_vs_actual.png, focus_residual_map.png, "
          "per_governorate_error.csv, tile_predictions.csv")


# ----------------------------------- main -------------------------------------
def main():
    print(f"Ookla quarter used: {OOKLA_QUARTER}")
    df = load_and_clean()
    df, have_geo = add_governorate(df)
    df = add_population(df)
    df = add_towers(df)
    res, oof, best, base_cols, gov_dummies, y, xy, blocks = evaluate(df, have_geo)
    final_model_importance(df, base_cols, gov_dummies, y, xy, best)
    error_analysis(df, oof, best, have_geo)
    step("DONE")
    print("All outputs written to:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
