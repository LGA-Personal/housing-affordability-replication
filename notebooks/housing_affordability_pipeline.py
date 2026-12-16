# %% [markdown]
# # Housing Affordability: final July-2026 submission (three current-view Kumo pipelines: V, K and R)
#
# **Score** = 0.2 x RMSE(seen ZIPs) + 0.8 x RMSE(new ZIPs). **No external data, no hand labels, fully reproducible.**
#
# The notebook trains three in-context Kumo pipelines on the June labels, each paired with the *July* (query-month) features of the
# labelled ZIPs, and writes two submissions.
#
# | component | features |
# |---|---|
# | **V** (spatial+unsup) | engineered set (group-relative deltas, ZIP3/ZIP4/state/metro target encodings, rent fill) + ICA/PCA/FA of demographics |
# | **K** (raw) | plain row features + numeric ZIP position + geo categoricals, nothing engineered |
# | **R** (rank/ratio) | V's spatial set *without* ICA/PCA/FA, plus month-pure within-group percentile ranks and share-of-total ratios (`rr_*` blocks; the pool is the 8,534 July ZIPs, label-free) |
#
# Their errors are only 0.95 correlated, so the blend beats either (OOF new-ZIP RMSE K 10.44, V 10.41, 50/50 10.31 vs the earlier 10.347 pick;
# on fold seeds 1-3: 10.30 / 10.28 / 10.33, gain vs the better single model -0.07 to -0.11, CIs exclude 0).
# An "own-month" V (June features next to June labels) scored better in May->June OOF, but is **biased ~4 pts low in July** because July features
# shift (e.g. household size +2.2%); it is therefore not used (see `REPORT.md`).
#
# * **Pick A (primary)** new ZIPs = (1 - W_R) x (0.5 V + 0.5 K) + W_R x R, W_R = 0.25 (cross-fitted NNLS weight on fold seeds 0-4: 0.16-0.32, mean 0.25; adding R to Pick A improved OOF RMSE on all 5 fold seeds by 0.002-0.025); seen ZIPs = June label + LightGBM delta correction + half of the May->June mean drift.
# * **Pick B (safer)** new ZIPs = 0.4 V + 0.6 K; seen ZIPs = plain June-label persistence.
#
# **How to run (Google Colab):** Runtime > Change runtime type > GPU (T4 free tier, or L4 for the byte-exact reference), then Runtime > Run all.
# When the data cell asks, upload `train.csv`, `test.csv`, `sample_submission.csv` downloaded from the Kaggle competition page (no data is bundled
# in this repository). Outputs are written to `/content/out`; the last cell compares them with the files submitted to the competition.
# Full instructions: `README.md`. Environment and tolerance: `docs/REPRODUCIBILITY.md`.

# %%
import os, sys, gc, random, time, subprocess, hashlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must be set before torch initialises cuBLAS (deterministic GEMMs)
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")

# %% [markdown]
# ### 1.1 Configuration
# Switches, the six seeds per component, and the blend weights. Pick A new-ZIP weights are V 0.375 / K 0.375 / R 0.25; Pick B is V 0.4 / K 0.6. The `HC_*` environment variables only exist for smoke tests; the defaults are what produced the submitted files.

# %%
# ---- configuration -------------------------------------------------------------------------------------------
USE_STUB = bool(int(os.environ.get("HC_STUB", "0")))     # 1 = LightGBM stand-in for Kumo (CPU smoke test only)
RUN_CHECK = bool(int(os.environ.get("HC_CHECK", "1")))   # re-score protocol fold 0 (May->June) with V and K as a sanity check
SEEDS_V = [int(s) for s in os.environ.get("HC_SEEDS_V", "6021,6022,6023,6024,6025,6026").split(",")]
SEEDS_K = [int(s) for s in os.environ.get("HC_SEEDS_K", "6021,6022,6023,6024,6025,6026").split(",")]
N_EST, BATCH = 4, 128                                    # Kumo ensemble passes / query batch size (as in the OOF runs)
SEEDS_R = [int(s) for s in os.environ.get("HC_SEEDS_R", "6021,6022,6023,6024,6025,6026").split(",")]
RUN_BIAS = bool(int(os.environ.get("HC_BIAS", "1")))  # seen-ZIP holdout from July features: is R biased vs V/K?
W_R = 0.25                                               # share of the new-ZIP blend given to R in pick A
W_A = dict(V=0.50 * (1 - W_R), K=0.50 * (1 - W_R), R=W_R)   # new-ZIP weights (A: equal V/K, shrunk to make room for R)
W_B = dict(V=0.40, K=0.60, R=0.0)                        # pick B unchanged: V/K only, leans to the raw-feature K
DRIFT_FRAC_A = 0.5                                       # fraction of the May->June mean seen-ZIP drift carried into pick A
OUT = Path(os.environ.get("HC_OUT", "/content/out" if Path("/content").exists() else "out")); OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### 1.2 Locate and verify the data
# Finds the three competition CSVs (on Colab it asks you to upload them) and checks their SHA-256 against the files used for the submission.

# %%
_find = lambda: next((Path(p) for p in [os.environ.get("DATA_DIR", ""), "/content", "data", "../data", "."]
                      if p and all((Path(p) / f).exists() for f in ("train.csv", "test.csv", "sample_submission.csv"))), None)
DATA_DIR = _find()
if DATA_DIR is None and Path("/content").exists():          # Colab: ask for the three Kaggle files
    from google.colab import files
    print("Upload train.csv, test.csv and sample_submission.csv from the Kaggle competition Data tab:")
    for _n, _b in files.upload().items(): (Path("/content") / _n).write_bytes(_b)
    DATA_DIR = _find()
assert DATA_DIR is not None, "train.csv / test.csv / sample_submission.csv not found: put them in ./data or /content, or set DATA_DIR"
_EXPECT = {"train.csv": "3a74b5fc7edb44e2e060ae0a300af538161494cd337330c65a7f95d680fc5cb2",
           "test.csv": "1f56c675fb742db79f8bad1ca859c8b4db118b3976717c72b1c41a34834740ea",
           "sample_submission.csv": "60bb82ccee8be800cf37d705159fd84e20431ee3fcf6b814376945cc11f951c4"}
for _f, _h in _EXPECT.items():
    _got = hashlib.sha256((DATA_DIR / _f).read_bytes()).hexdigest()
    print(f"{_f}: sha256 {'OK' if _got == _h else 'MISMATCH (got ' + _got + ')'}")
    assert _got == _h or os.environ.get("ALLOW_DATA_MISMATCH") == "1", f"{_f} differs from the competition file used for the submission"

# %% [markdown]
# ### 1.3 Install pinned packages and record the environment
# Installs the exact versions of torch, structured-data-models and lightgbm, switches on deterministic GPU kernels, and writes the versions, GPU and CPU to `env_versions.json`.

# %%
if not USE_STUB:
    # torch is pinned to the version of the reference run: Colab's preinstalled torch changes over time and a different torch changes the
    # last digits of the GPU results (L4: 1e-4 off with torch 2.14.1, byte-identical with 2.11.0).
    if "torch" in sys.modules and sys.modules["torch"].__version__.split("+")[0] != "2.11.0":
        raise RuntimeError("torch was imported before the pinned install: Runtime > Restart session, then Run all again")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch==2.11.0", "structured-data-models==0.2.1", "lightgbm==4.6.0"])
import torch, lightgbm as lgb
import importlib.metadata as _md, sklearn
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
ENV = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
       "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
       "structured-data-models": (None if USE_STUB else _md.version("structured-data-models")),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
       "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
       "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None) if Path("/proc/cpuinfo").exists() else None,
       "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
       "platform": __import__("platform").platform(), "cpu_count": os.cpu_count(),
       "ram_gb": (round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1e6, 1) if Path("/proc/meminfo").exists() else None)}
print("env:", ENV)
(OUT / "env_versions.json").write_text(__import__("json").dumps(ENV, indent=1))
print("data:", DATA_DIR, "| out:", OUT, "| stub:", USE_STUB, "| cuda:", torch.cuda.is_available())

# %% [markdown]
# ## Data and shared helpers

# %%
TARGET = "AffordabilityPercentageTrue"
NUM_COLS = ["SampleSize", "RentIndex", "AnnualMedianHouseholdIncome", "OwnerPercent", "RenterPercent",
            "MedianHomeLengthofResidence", "AvgNumberofChildren", "AvgNumberofAdults", "AvgHouseholdSize",
            "AvgGenerationsinHousehold", "YoungAdultinHouseholdPercent", "SeniorAdultinHouseholdPercent"]
CAT_COLS = ["State", "City", "Metro", "Zip2", "Zip3", "Zip4"]
MAY, JUNE, JULY = (pd.Period(f"2026-0{m}", "M") for m in (5, 6, 7))


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))

# %% [markdown]
# ### Load the data and split it by month
# `may` and `june` hold the labelled ZIPs (same 6,830 in both); `july` is the test month, split into `seen` (labelled earlier) and `new` (never labelled) ZIPs.

# %%
tr = pd.read_csv(DATA_DIR / "train.csv", dtype={"Zip": str}); te = pd.read_csv(DATA_DIR / "test.csv", dtype={"Zip": str})
for df in (tr, te):
    df["Zip"] = df["Zip"].str.zfill(5); df["Month"] = pd.to_datetime(df["Month"]).dt.to_period("M")
may = tr[tr.Month == MAY].sort_values("Zip").reset_index(drop=True)
june = tr[tr.Month == JUNE].sort_values("Zip").reset_index(drop=True)
july = te[te.Month == JULY].sort_values("Zip").reset_index(drop=True)
assert (may.Zip.values == june.Zip.values).all() and may.Zip.is_unique
seen = july[july.Zip.isin(set(june.Zip))].reset_index(drop=True)      # 6,830 ZIPs with June labels
new = july[~july.Zip.isin(set(june.Zip))].reset_index(drop=True)       # 1,704 ZIPs never labelled
print(f"May {len(may)} June {len(june)} July {len(july)} | seen {len(seen)} new {len(new)}")

# %% [markdown]
# ### Feature builders shared by all components
# `base_features` makes the engineered numeric columns (logs, rent-to-income, per-person ratios); `featurize` adds the ZIP position and geography codes used by component K.

# %%
def base_features(df):
    f = pd.DataFrame(index=df.index)
    for c in NUM_COLS: f[c] = df[c].astype(float)
    inc, rent = f.AnnualMedianHouseholdIncome, f.RentIndex
    f["rent_missing"] = rent.isna().astype(float)
    f["log_inc"] = np.log(inc); f["log_rent"] = np.log(rent)
    f["rent_to_inc"] = rent * 12 / inc; f["log_rti"] = np.log(f.rent_to_inc); f["log_ss"] = np.log(f.SampleSize)
    f["kids_per_adult"] = f.AvgNumberofChildren / f.AvgNumberofAdults
    f["inc_per_person"] = inc / f.AvgHouseholdSize; f["inc_per_adult"] = inc / f.AvgNumberofAdults
    f["rent_per_person"] = rent / f.AvgHouseholdSize; f["owner_x_inc"] = f.OwnerPercent * f.log_inc
    return f


def featurize(df):
    """Row-wise frame used by component K: engineered numerics + numeric ZIP position + string geo categoricals."""
    f = base_features(df)
    z = df["Zip"].astype(str).str.zfill(5)
    f["zip_num"] = z.astype(float).to_numpy(); f["zip3_num"] = z.str[:3].astype(float).to_numpy()
    for c in ("State", "City", "Metro"): f[c] = df[c].astype("string").fillna("Unknown").astype(str).to_numpy()
    f["Zip2"], f["Zip3"], f["Zip4"] = z.str[:2].to_numpy(), z.str[:3].to_numpy(), z.str[:4].to_numpy()
    return f


NUM_FEATURES = [c for c in featurize(may.head(5)).columns if c not in CAT_COLS]

# %% [markdown]
# ### The context object
# A `Ctx` says which ZIPs supply labels (context: label-month labels plus query-month features) and which ZIPs are predicted. Labels of predicted ZIPs are never present.

# %%
@dataclass
class Ctx:
    """Label month = rows with labels; query month = the month being predicted.  Labels of query ZIPs are never present.
       train_label_rows : label-month rows (with target) of the context ZIPs
       train_query_X    : query-month feature rows of the same context ZIPs, no target
       eval_X           : query-month feature rows of the ZIPs to predict"""
    fold: int
    train_zips: np.ndarray
    eval_zips: np.ndarray
    train_label_rows: pd.DataFrame
    train_query_X: pd.DataFrame
    eval_X: pd.DataFrame

    @property
    def y(self): return self.train_label_rows[TARGET].to_numpy(float)

# %% [markdown]
# ### Deployment context and validation mirror
# `deploy_ctx` is the real July setup (6,830 labelled ZIPs predict the 1,704 new ones). `protocol_ctx` mirrors it on May-to-June for the sanity check.

# %%
def deploy_ctx():
    """July deployment: context = seen ZIPs (June labels, July features), query = new ZIPs' July features."""
    j = june[june.Zip.isin(set(seen.Zip))].sort_values("Zip").reset_index(drop=True)
    sx = seen.sort_values("Zip").reset_index(drop=True)
    assert (j.Zip.values == sx.Zip.values).all()
    return Ctx(0, j.Zip.to_numpy(), new.Zip.to_numpy(), j, sx, new.reset_index(drop=True))


def protocol_ctx(k):
    """OOF mirror (May labels / June query): state-stratified 5-fold ZIP split, seed 0 = the shared protocol k5_s0_current_6cd11a6d57."""
    from sklearn.model_selection import StratifiedKFold
    st = may.State.fillna("_NA"); lab = np.where(st.map(st.value_counts()) < 5, "_rare", st)
    fold = np.empty(len(may), int)
    for f, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(may.Zip.to_numpy(), lab)): fold[b] = f
    m = fold == k
    return Ctx(k, may.Zip.to_numpy()[~m], may.Zip.to_numpy()[m], may[~m].reset_index(drop=True),
               june[~m].drop(columns=[TARGET]).reset_index(drop=True), june[m].drop(columns=[TARGET]).reset_index(drop=True)), fold

# %% [markdown]
# ## Component V: engineered spatial features + ICA/PCA/FA, current (query-month) features
# Group statistics and unsupervised rotations only ever see label-free rows (context rows in their label month plus the
# query rows in the query month); target encodings use ZIP-grouped inner folds for context rows.

# %%
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA, FastICA, FactorAnalysis

CORE = ["log_inc", "log_rent", "log_rti", "OwnerPercent", "MedianHomeLengthofResidence", "AvgNumberofChildren",
        "AvgNumberofAdults", "AvgHouseholdSize", "AvgGenerationsinHousehold", "YoungAdultinHouseholdPercent",
        "SeniorAdultinHouseholdPercent", "log_ss", "kids_per_adult", "inc_per_person"]
TE = [("z3", ["zip3"]), ("z4", ["zip4"]), ("st", ["State"]), ("me", ["metro_k"])]
CATS_V = ["State", "Zip3"]

# %% [markdown]
# ### Label-free building blocks: ZIP table, rent fill, group-relative deltas
# Summaries of each ZIP and how it compares with other ZIPs in its ZIP3, state and metro. None of this uses labels.

# %%
def zip_table(rows):
    z = rows.groupby("Zip").agg({**{c: "mean" for c in NUM_COLS}, "State": "first", "Metro": "first"})
    z["zip3"] = z.index.str[:3]; z["zip4"] = z.index.str[:4]
    return z


def fill_rent_group_ratio(df, z):
    """Missing RentIndex := state-median(rent*12/income) x own income / 12 (label-free)."""
    d = df.copy(); miss = d.RentIndex.isna()
    zr = z.RentIndex * 12 / z.AnnualMedianHouseholdIncome
    med = zr.groupby(z.State).median().reindex(d.State).to_numpy()
    d.loc[miss, "RentIndex"] = (med * d.AnnualMedianHouseholdIncome / 12)[miss.to_numpy()]
    return d


def group_relative(df, z, levels=("zip3", "state", "metro"), cols=None):
    """Leave-self-out delta of a ZIP's features vs the other ZIPs in its zip3/state/metro; query keys come from the row itself."""
    cols = cols or ["log_inc", "log_rent", "rent_to_inc", "OwnerPercent", "AvgHouseholdSize",
                    "MedianHomeLengthofResidence", "SeniorAdultinHouseholdPercent", "YoungAdultinHouseholdPercent"]
    zf = pd.DataFrame(index=z.index)
    zf["log_inc"] = np.log(z.AnnualMedianHouseholdIncome); zf["log_rent"] = np.log(z.RentIndex)
    zf["rent_to_inc"] = z.RentIndex * 12 / z.AnnualMedianHouseholdIncome
    for c in cols:
        if c not in zf: zf[c] = z[c]
    zkey = {"zip3": z.zip3, "zip4": z.zip4, "state": z.State, "metro": z.Metro.fillna("NA")}
    zs = df.Zip.astype(str)
    dkey = {"zip3": zs.str[:3], "zip4": zs.str[:4], "state": df.State, "metro": df.Metro.fillna("NA")}
    rowf = pd.DataFrame({"log_inc": np.log(df.AnnualMedianHouseholdIncome), "log_rent": np.log(df.RentIndex),
                         "rent_to_inc": df.RentIndex * 12 / df.AnnualMedianHouseholdIncome})
    for c in cols:
        if c not in rowf: rowf[c] = df[c].astype(float)
    out = pd.DataFrame(index=df.index); zself = zf[cols].reindex(df.Zip)
    for lv in levels:
        g = zkey[lv]; s = zf[cols].groupby(g).sum(); n = zf[cols].notna().groupby(g).sum(); zg = dkey[lv].to_numpy()
        ssum = s.reindex(zg).fillna(0).to_numpy() - zself.fillna(0).to_numpy()
        scnt = n.reindex(zg).fillna(0).to_numpy() - zself.notna().to_numpy()
        mean_o = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
        for i, c in enumerate(cols): out[f"d_{lv}_{c}"] = rowf[c].to_numpy() - mean_o[:, i]
        out[f"n_{lv}"] = scnt[:, 0]
    return out

# %% [markdown]
# ### Spatial features and target encodings (`build_fm`)
# ZIP position, group-relative deltas and smoothed regional label averages, computed with inner folds so a ZIP never sees its own label.

# %%
def _geo(df):
    f = pd.DataFrame(index=df.index); f["zip_num"] = df.Zip.astype(int); f["zip3_num"] = df.Zip.str[:3].astype(int); return f


def _enc(src, dst, keys, gm, w=5.0):
    g = src.groupby(keys)["y"].agg(["sum", "count"])
    j = dst[keys].join(g, on=keys[0]) if len(keys) == 1 else dst[keys].merge(g, left_on=keys, right_index=True, how="left")
    s, c = j["sum"].fillna(0).to_numpy(), j["count"].fillna(0).to_numpy()
    return (s + w * gm) / (c + w), c


def build_fm(ctx, z, seed=0):
    """Spatial feature set: base + zip position + group-relative deltas + target encodings (inner ZIP folds on context rows)."""
    a, b = ctx.train_query_X.copy(), ctx.eval_X.copy()
    a["y"] = ctx.y
    for d in (a, b):
        d["zip3"] = d.Zip.str[:3]; d["zip4"] = d.Zip.str[:4]; d["metro_k"] = d.Metro.fillna("NA")
    Xs = []
    for d in (a, b):
        d2 = fill_rent_group_ratio(d, z)
        X = base_features(d2).join(_geo(d2)).drop(columns="rent_missing").join(group_relative(d2, z))
        Xs.append(X)
    Xa, Xb = Xs; gm = a.y.mean(); zips = a.Zip.unique()
    for name, keys in TE:
        ea = np.zeros(len(a)); ca = np.zeros(len(a))
        for i, j in KFold(5, shuffle=True, random_state=seed).split(zips):
            ma = a.Zip.isin(zips[i]).to_numpy(); mb = a.Zip.isin(zips[j]).to_numpy()
            e, c = _enc(a[ma], a[mb], keys, gm); ea[mb] = e; ca[mb] = c
        eb, cb = _enc(a, b, keys, gm)
        Xa["te_" + name], Xa["tc_" + name], Xb["te_" + name], Xb["tc_" + name] = ea, ca, eb, cb
    return Xa, Xb, a.y.to_numpy()

# %% [markdown]
# ### Unsupervised rotations (ICA, PCA, factor analysis)
# Fitted on the label-free pool of all July rows, then applied to context and query rows.

# %%
class UnsupFit:
    """Median-impute + standardise + ICA(14)/PCA/FA(10) on label-free ``rows``; transform any frame."""
    def __init__(self, rows, seed=0):
        X = base_features(rows)[CORE]; self.med = X.median(); X = X.fillna(self.med)
        self.mu, self.sd = X.mean(), X.std(ddof=0).replace(0, 1)
        Z = ((X - self.mu) / self.sd).to_numpy()
        self.m = [("ica", FastICA(n_components=14, random_state=seed, max_iter=2000, whiten="unit-variance").fit(Z)),
                  ("pca", PCA(random_state=seed).fit(Z)), ("fa", FactorAnalysis(n_components=10, random_state=seed).fit(Z))]

    def transform(self, df):
        X = base_features(df)[CORE].fillna(self.med); Z = ((X - self.mu) / self.sd).to_numpy(); out = {}
        for p, m in self.m:
            T = m.transform(Z)
            for i in range(T.shape[1]): out[f"{p}{i}"] = T[:, i]
        return pd.DataFrame(out)

# %% [markdown]
# ### V's feature matrix
# Assembles the spatial features and the rotations for context and query rows, using July (current-month) features next to the June labels.

# %%
def feats_V(ctx, view="current"):
    """view 'current' (used): the context rows carry their QUERY-month features next to the label-month labels, so context and
    query share one feature regime.  view 'own' (analysed, NOT used: biased ~-4 pts in July because July features shift): the context
    rows carry their label-month features.  Pool for the label-free transforms = context rows + the query ZIPs' query-month rows."""
    c = ctx if view == "current" else replace(ctx, train_query_X=ctx.train_label_rows.drop(columns=[TARGET]).reset_index(drop=True))
    cols = ["Zip", "State", "Metro"] + NUM_COLS
    pool = pd.concat([c.train_query_X[cols], c.eval_X[cols]], ignore_index=True)
    z = zip_table(pool)
    Xa, Xb, y = build_fm(c, z)
    for X, raw in ((Xa, c.train_query_X), (Xb, c.eval_X)):
        X["State"] = raw.State.astype("string").fillna("Unknown").astype(str).to_numpy(); X["Zip3"] = raw.Zip.str[:3].to_numpy()
    uf = UnsupFit(pool)
    for X, raw in ((Xa, c.train_query_X), (Xb, c.eval_X)):
        U = uf.transform(raw); U.index = X.index
        for col in U: X[col] = U[col]
    return Xa.reset_index(drop=True), Xb.reset_index(drop=True), y

# %% [markdown]
# ## Kumo predictors (in-context foundation model, `structured-data-models`) and the CPU stand-in

# %%
def _set_seed(seed):
    """Single seeding helper: python, numpy, torch (cpu + all cuda devices), hash seed."""
    seed = int(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# %% [markdown]
# ### CPU stand-in (smoke test only)
# A LightGBM replacement for Kumo so the code path can be tested without a GPU. It is not used in the real run.

# %%
def _stub_predict(xc, xq, y, seed):
    cats = [c for c in xc if not pd.api.types.is_numeric_dtype(xc[c])]
    f = lambda d: d.assign(**{c: pd.Categorical(d[c], categories=sorted(set(xc[c]) | set(xq[c]))) for c in cats})
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=31, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, random_state=int(seed), verbose=-1)
    return m.fit(f(xc), y).predict(f(xq))

# %% [markdown]
# ### The Kumo call
# Turns features into tensors, fits Kumo-Tabular (large) in-context on the labelled rows, predicts the query rows in batches and averages its 999 quantiles into a point prediction.

# %%
def kumo_predict(xc, xq, y, seed, cat_cols, device="cuda:0", n_est=N_EST, batch=BATCH):
    """Kumo large, regression; point prediction = mean of the 999 predicted quantiles.  Categoricals -> integer codes."""
    if USE_STUB: return np.clip(_stub_predict(xc, xq, y, seed), 0, 100)
    import sdm
    _set_seed(seed)
    both = pd.concat([xc.reset_index(drop=True), xq.reset_index(drop=True)], ignore_index=True); n = len(xc)
    cats = [c for c in both if c in cat_cols]; nums = [c for c in both if c not in cats]
    num = np.column_stack([pd.to_numeric(both[c]).to_numpy(dtype=np.float32, na_value=np.nan) for c in nums]).astype(np.float32)
    codes, vocab = [], []
    for c in cats:
        code, uniq = pd.factorize(both[c].astype("string").fillna("Unknown").astype(str), sort=True)
        codes.append(code.astype(np.int64)); vocab.append(torch.arange(len(uniq), dtype=torch.int64, device=device))
    cat_t = sdm.CategoricalTensor(code=torch.as_tensor(np.ascontiguousarray(np.column_stack(codes)), dtype=torch.long, device=device), categories=tuple(vocab))
    xy = sdm.TableTensor(columns={"numerical": nums, "categorical": cats}, numerical=torch.as_tensor(np.ascontiguousarray(num), dtype=torch.float32, device=device), categorical=cat_t, device=device)
    yt = sdm.TableTensor(columns={"numerical": [TARGET]}, numerical=torch.as_tensor(np.asarray(y, np.float32).reshape(-1, 1), dtype=torch.float32, device=device), device=device)
    model = sdm.models.KumoTabular(task="regression", size="large", pretrained=True, device=device)
    model.eval(); out = []
    try:
        with torch.inference_mode():
            model.fit(x=xy[:n], y=yt, num_estimators=n_est, estimator_batch_size=1)
            for s in range(0, len(xq), batch):
                q = model.predict(xy[n + s:n + min(s + batch, len(xq))]).numerical
                assert q.ndim == 2 and q.shape[1] == 999
                out.append(q.mean(dim=-1).detach().float().cpu().numpy())
    finally:
        model.clear(); del model, xy, yt; torch.cuda.empty_cache(); gc.collect()
    return np.clip(np.concatenate(out).astype(float), 0, 100)

# %% [markdown]
# ### V and K predictors
# Thin wrappers: build each component's features, then call Kumo.

# %%
def predict_V(ctx, seed):
    xc, xq, y = feats_V(ctx, "current"); assert len(xc) == len(y) and set(ctx.train_zips).isdisjoint(ctx.eval_zips)
    return kumo_predict(xc, xq, y, seed, CATS_V)


def predict_K(ctx, seed):
    xc, xq = featurize(ctx.train_query_X).reset_index(drop=True), featurize(ctx.eval_X).reset_index(drop=True)
    assert set(ctx.train_zips).isdisjoint(ctx.eval_zips) and list(xc) == list(xq)
    return kumo_predict(xc, xq, ctx.y, seed, CAT_COLS)


# %% [markdown]
# ## Component R: V's spatial set (no unsupervised block) + month-pure rank / ratio blocks
# Percentiles are taken against the other ZIPs of the same month, so a whole-month level shift (July household size +2.2%) cancels.
# Pool = every ZIP's query-month features (context + query rows, no labels).

# %%
RANK_COLS = ["log_inc", "log_rent", "rent_to_inc", "OwnerPercent", "MedianHomeLengthofResidence", "AvgNumberofChildren",
             "AvgNumberofAdults", "AvgHouseholdSize", "AvgGenerationsinHousehold", "YoungAdultinHouseholdPercent",
             "SeniorAdultinHouseholdPercent", "log_ss", "kids_per_adult", "inc_per_person"]
LEVELS = {"state": "State", "metro": "Metro", "city": "City", "zip3": "Zip3", "nat": None}


def rr_prep(df):
    f = base_features(df); f.index = df.Zip.to_numpy()
    for c in ("State", "Metro", "City"): f[c] = df[c].astype("string").fillna("Unknown").astype(str).to_numpy()
    f["Zip3"] = df.Zip.str[:3].to_numpy()
    return f

# %% [markdown]
# ### Rank and ratio blocks
# Within-group percentiles and shares of group totals, computed within one month so a month-wide shift in level cancels out.

# %%
def rank_block(f, cols=RANK_COLS, levels=("state", "metro", "city", "zip3", "nat"), min_group=4):
    """Within-group percentile (avg-rank - .5)/n_nonnull in (0,1); NaN when the group has < min_group valid values."""
    out = {}
    for lvl in levels:
        g = pd.Series(0, index=f.index) if LEVELS[lvl] is None else f[LEVELS[lvl]]
        for c in cols:
            s = f[c]; n = s.groupby(g).transform("count"); r = s.groupby(g).rank(method="average")
            out[f"rk_{lvl}_{c}"] = ((r - .5) / n).where(n >= min_group).to_numpy()
        if lvl != "nat": out[f"n_{lvl}"] = f.groupby(LEVELS[lvl])[cols[0]].transform("size").to_numpy()
    return pd.DataFrame(out, index=f.index)


def ratio_block(f, levels=("state", "metro", "zip3")):
    """Ratios of related count/average columns + each ZIP's share of its group's total (same month)."""
    r = pd.DataFrame(index=f.index); hh = f.AvgHouseholdSize
    r["kids_share"] = f.AvgNumberofChildren / hh
    r["adult_share"] = f.AvgNumberofAdults / hh
    r["other_share"] = 1 - (f.AvgNumberofChildren + f.AvgNumberofAdults) / hh
    r["gen_per_hh"] = f.AvgGenerationsinHousehold / hh
    r["gen_per_adult"] = f.AvgGenerationsinHousehold / f.AvgNumberofAdults
    r["young_per_senior"] = np.log1p(f.YoungAdultinHouseholdPercent) - np.log1p(f.SeniorAdultinHouseholdPercent)
    r["young_senior_share"] = f.YoungAdultinHouseholdPercent / (f.YoungAdultinHouseholdPercent + f.SeniorAdultinHouseholdPercent + 1e-6)
    r["log_owner_renter"] = np.log((f.OwnerPercent + .5) / (f.RenterPercent + .5))
    r["inc_over_rent"] = f.AnnualMedianHouseholdIncome / (12 * f.RentIndex)
    ss = f.SampleSize
    cnt = pd.DataFrame({"ss": ss, "own_hh": ss * f.OwnerPercent / 100, "rent_hh": ss * f.RenterPercent / 100,
                        "kids": ss * f.AvgNumberofChildren, "persons": ss * hh, "senior_hh": ss * f.SeniorAdultinHouseholdPercent / 100})
    for lvl in levels:
        tot = cnt.groupby(f[LEVELS[lvl]]).transform("sum")
        for c in ("ss", "own_hh", "rent_hh", "kids", "senior_hh"): r[f"sh_{lvl}_{c}"] = (cnt[c] / tot[c]).to_numpy()
        r[f"{lvl}_rent_share"] = (tot.rent_hh / tot.ss).to_numpy()
        r[f"{lvl}_kids_per_person"] = (tot.kids / tot.persons).to_numpy()
        r[f"rel_{lvl}_rent_share"] = (f.RenterPercent / 100) / r[f"{lvl}_rent_share"]
        r[f"rel_{lvl}_kids_per_person"] = (f.AvgNumberofChildren / hh) / r[f"{lvl}_kids_per_person"]
    return r.replace([np.inf, -np.inf], np.nan)

# %% [markdown]
# ### R's feature matrix and predictor
# V's spatial features without the rotations, plus the rank and ratio blocks.

# %%
def feats_R(ctx, pool_raw=None):
    """V's current-view spatial features (no ICA/PCA/FA) + rank and ratio blocks computed on the label-free pool of query-month rows."""
    c = ctx; cols = ["Zip", "State", "Metro"] + NUM_COLS
    pool = pd.concat([c.train_query_X[cols], c.eval_X[cols]], ignore_index=True)
    Xa, Xb, y = build_fm(c, zip_table(pool))
    for X, raw in ((Xa, c.train_query_X), (Xb, c.eval_X)):
        X["State"] = raw.State.astype("string").fillna("Unknown").astype(str).to_numpy(); X["Zip3"] = raw.Zip.str[:3].to_numpy()
    pr = pool_raw if pool_raw is not None else pd.concat([c.train_query_X, c.eval_X], ignore_index=True)
    f = rr_prep(pr); B = pd.concat([rank_block(f), ratio_block(f)], axis=1)
    for X, raw in ((Xa, c.train_query_X), (Xb, c.eval_X)):
        U = B.reindex(raw.Zip.to_numpy()); U.index = X.index
        for col in U: X[col] = U[col]
    return Xa.reset_index(drop=True), Xb.reset_index(drop=True), y


def predict_R(ctx, seed, pool_raw=None):
    xc, xq, y = feats_R(ctx, pool_raw); assert len(xc) == len(y) and set(ctx.train_zips).isdisjoint(ctx.eval_zips)
    return kumo_predict(xc, xq, y, seed, CATS_V)

# %% [markdown]
# ## Bias check: seen-ZIP holdout with July features
# June labels are the target, July features are both the context features and the held-out ZIPs' features (current view), so this
# is the deployment regime on ZIPs whose label we know.  Every model carries the true June->July seen-ZIP drift, so the number to
# read is the *relative* bias of R against V and K (the own-month V was ~4 pts low here).

# %%
if RUN_BIAS:
    from sklearn.model_selection import KFold as _KF
    sz = seen.Zip.to_numpy(); jl = june.set_index("Zip").loc[sz, TARGET].to_numpy(float)
    bias = {k: np.full(len(sz), np.nan) for k in "VKR"}
    for k, (tri, tei) in enumerate(_KF(5, shuffle=True, random_state=0).split(sz)):
        trz, tez = sz[tri], sz[tei]
        cj = june[june.Zip.isin(set(trz))].sort_values("Zip").reset_index(drop=True)
        cx = seen[seen.Zip.isin(set(trz))].sort_values("Zip").reset_index(drop=True)
        ev = seen[seen.Zip.isin(set(tez))].sort_values("Zip").reset_index(drop=True)
        cb = Ctx(k, cx.Zip.to_numpy(), ev.Zip.to_numpy(), cj, cx, ev); idx = pd.Index(sz).get_indexer(ev.Zip)
        for nm, fn in (("V", lambda c: predict_V(c, SEEDS_V[0])), ("K", lambda c: predict_K(c, SEEDS_K[0])),
                       ("R", lambda c: predict_R(c, SEEDS_R[0], july))):
            bias[nm][idx] = fn(cb)
        print("bias fold", k, {n: round(float(np.nanmean(bias[n][idx] - jl[idx])), 3) for n in bias}, flush=True)
    rows = {n: dict(rmse=rmse(jl, bias[n]), bias=float(np.mean(bias[n] - jl))) for n in bias}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(f"relative bias R-V {rows['R']['bias'] - rows['V']['bias']:+.3f}  R-K {rows['R']['bias'] - rows['K']['bias']:+.3f}  "
          f"| rmse blend 0.75*(V+K)/2+0.25R {rmse(jl, (1-W_R)*(bias['V']+bias['K'])/2 + W_R*bias['R']):.3f} vs (V+K)/2 {rmse(jl, (bias['V']+bias['K'])/2):.3f}")
    pd.DataFrame({"Zip": sz, "June": jl, **{f"pred_{n}": bias[n] for n in bias}}).to_csv(OUT / "bias_check_seen_holdout.csv", index=False)

# %% [markdown]
# ## Optional sanity check: re-score protocol fold 0 (May labels -> June, held-out ZIPs = "new")
# Saved OOF reference for fold 0 (shared protocol): K 10.15; V-current about 10.2; 50/50 about 10.1.

# %%
if RUN_CHECK:
    t0 = time.time(); c0, fold_ids = protocol_ctx(0); y0 = c0.eval_X.merge(june[["Zip", TARGET]], on="Zip")[TARGET].to_numpy()
    pv, pk = predict_V(c0, SEEDS_V[0]), predict_K(c0, SEEDS_K[0])
    print(f"fold0 ({len(y0)} held-out ZIPs): V {rmse(y0, pv):.3f}  K {rmse(y0, pk):.3f}  A-blend {rmse(y0, (W_A['V']*pv + W_A['K']*pk)/(W_A['V'] + W_A['K'])):.3f}"
          f"  B-blend {rmse(y0, W_B['V']*pv + W_B['K']*pk):.3f}  ({time.time()-t0:.0f}s)")

# %% [markdown]
# ## Train the new-ZIP components on the June labels and predict July

# %%
ctx = deploy_ctx()
assert len(ctx.train_zips) == 6830 and len(ctx.eval_zips) == 1704 and TARGET not in ctx.eval_X
res = {"V": [], "K": [], "R": []}
for name, fn, seeds in (("V", predict_V, SEEDS_V), ("K", predict_K, SEEDS_K), ("R", predict_R, SEEDS_R)):
    for s in seeds:
        t0 = time.time(); p = fn(ctx, s); res[name].append(p)
        pd.DataFrame({"Zip": ctx.eval_zips, "Pred": p}).to_csv(OUT / f"member_{name}_seed{s}.csv", index=False)
        print(f"{name} seed {s}: mean {p.mean():.2f} std {p.std():.2f} ({time.time()-t0:.0f}s)", flush=True)

# %% [markdown]
# ### Average the seeds and compare the components
# Six seeds per component are averaged; the printed correlations show how similar V, K and R are on the new ZIPs.

# %%
PV, PK, PR = (np.mean(res[n], 0) for n in "VKR")
print("corr(V,K) on new ZIPs:", np.corrcoef(PV, PK)[0, 1].round(4), "| rmse(V,K):", round(rmse(PV, PK), 3))
print(f"R vs (V+K)/2 on new ZIPs: corr {np.corrcoef(PR, (PV+PK)/2)[0,1]:.4f}  rmse {rmse(PR, (PV+PK)/2):.3f}  mean diff {np.mean(PR - (PV+PK)/2):+.3f}")

# %% [markdown]
# ## Seen ZIPs
# Pick B: persistence (July = June label). Pick A: June label + a LightGBM correction learned from the May->June pairs of all
# 6,830 ZIPs (inputs: features and the earlier label, target: the *demeaned* month-over-month change), plus `DRIFT_FRAC_A` of the
# May->June mean change. Cross-validated on ZIPs, this model scores 1.216 (no drift) and 1.170 (full drift) vs 1.252 for persistence.

# %%
states = sorted(set(may.State.fillna("NA")) | set(july.State.fillna("NA")))
def seen_X(feat_rows, label):
    X = featurize(feat_rows)[NUM_FEATURES].copy(); X["y_prev"] = label
    X["state"] = pd.Categorical(feat_rows.State.fillna("NA"), categories=states).codes
    return X

# %% [markdown]
# ### Drift model for Pick A
# Learns the typical May-to-June change from features and the earlier label; Pick B skips this and just repeats the June label.

# %%
d_may_june = june[TARGET].to_numpy() - may[TARGET].to_numpy(); drift = float(d_may_june.mean())
Xtr = seen_X(may, may[TARGET].to_numpy()); med = Xtr.median(); Xtr = Xtr.fillna(med)
jj = june[june.Zip.isin(set(seen.Zip))].reset_index(drop=True)
Xse = seen_X(jj, jj[TARGET].to_numpy()).fillna(med)
corr = np.mean([lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, verbose=-1, random_state=s).fit(Xtr, d_may_june - drift).predict(Xse)
                for s in range(5)], 0)
seen_B = jj[TARGET].to_numpy(float)
seen_A = np.clip(seen_B + corr + DRIFT_FRAC_A * drift, 0, 100)
print(f"May->June mean drift {drift:+.3f}; correction std {corr.std():.3f}; mean shift applied in A {np.mean(seen_A - seen_B):+.3f}")

# %% [markdown]
# ## Write the submissions

# %%
sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"Zip": str}); sample["Zip"] = sample["Zip"].str.zfill(5)
def assemble(w, seen_pred):
    pred = dict(zip(ctx.eval_zips, np.clip(w["V"] * PV + w["K"] * PK + w["R"] * PR, 0, 100)))
    pred.update(dict(zip(jj.Zip, seen_pred)))
    out = sample[["Zip", "State"]].copy(); out[TARGET] = out.Zip.map(pred)
    assert out[TARGET].notna().all() and len(out) == 8534 and out.Zip.is_unique
    return out

# %% [markdown]
# ### Build and save both picks
# Pick A and Pick B differ only in the new-ZIP weights and the seen-ZIP rule. `submission.csv` is a copy of Pick A.

# %%
sub_A, sub_B = assemble(W_A, seen_A), assemble(W_B, seen_B)
for nm, s in (("A", sub_A), ("B", sub_B)):
    s.to_csv(OUT / f"housing_affordability_July2026_pick{nm}.csv", index=False)
    print(nm, s[TARGET].describe().round(2).to_dict())
print("A vs B rmse:", round(rmse(sub_A[TARGET], sub_B[TARGET]), 3))
sub_A.to_csv(OUT / "submission.csv", index=False)      # default upload = pick A
pd.Series({"seeds_V": SEEDS_V, "seeds_K": SEEDS_K, "seeds_R": SEEDS_R, "W_A": W_A, "W_B": W_B, "drift_may_june": drift, "drift_frac_A": DRIFT_FRAC_A,
           "n_est": N_EST, "stub": USE_STUB, "data_sha": hashlib.sha1(pd.util.hash_pandas_object(tr).values.tobytes()).hexdigest()[:12]}).to_json(OUT / "manifest.json", indent=1)
print("wrote", sorted(p.name for p in OUT.iterdir() if not p.name.startswith("member_")))

# %% [markdown]
# ## Environment record and comparison with the submitted files
# Writes `pip_freeze.txt` and runs `scripts/verify_outputs.py` logic inline against `reference/submitted/` when the repo is present.

# %%
subprocess.run(f"{sys.executable} -m pip freeze > {OUT / 'pip_freeze.txt'}", shell=True)
_ref = next((Path(p) for p in ["reference/submitted", "../reference/submitted"] if (Path(p) / "submission.csv").exists()), None)
if _ref is None:
    print("reference/submitted not found (notebook was run without the repo). Download scripts/verify_outputs.py and reference/ from the repo to compare.")
else:
    for _f in ("submission.csv", "housing_affordability_July2026_pickB.csv"):
        a = pd.read_csv(OUT / _f, dtype={"Zip": str}); b = pd.read_csv(_ref / _f, dtype={"Zip": str})
        assert (a.Zip.values == b.Zip.values).all()
        d = np.abs(a[TARGET].to_numpy() - b[TARGET].to_numpy())
        print(f"{_f}: byte-identical={(OUT/_f).read_bytes()==(_ref/_f).read_bytes()}  max|diff|={d.max():.2e}  RMSE diff={np.sqrt((d**2).mean()):.2e}")
