# Sparkov GSP — data preparation and graph construction baseline
# GSP scoring and evaluation; exploratory transductive baseline.
# Initial exploratory setup reproduces the original GAE graph and splits.

import argparse
import time
import resource
import sys
from pathlib import Path
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.data import Data

parser = argparse.ArgumentParser()
parser.add_argument("--data_path", default="data/fraudTrain.csv")
parser.add_argument("--k_customer", type=int, default=1)
parser.add_argument("--k_merchant", type=int, default=0)
parser.add_argument("--temporal_k", type=int, default=2)
parser.add_argument("--use_merchant_edges", action="store_true")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_nodes", type=int, default=0, help="Chronological prefix; 0 uses all rows")
parser.add_argument("--chunk_size", type=int, default=100000)
parser.add_argument("--output_dir", default="gsp_results")
args = parser.parse_args()
if args.chunk_size <= 0 or args.max_nodes < 0:
    parser.error("chunk_size must be positive and max_nodes nonnegative")
start = time.perf_counter()
def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


seed = args.seed
graph_seed = 42  # Matches original graph sampling seed
np.random.seed(seed)
torch.manual_seed(seed)

def haversine_np(lat1, lon1, lat2, lon2):

    lat1 = np.radians(lat1)

    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)

    lon2 = np.radians(lon2)



    dlat = lat2 - lat1

    dlon = lon2 - lon1



    a = (

        np.sin(dlat / 2.0) ** 2

        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2

    )



    return 3958.8 * (2 * np.arcsin(np.sqrt(a)))


def add_rolling_features(df):

    df = df.sort_values("trans_date_trans_time").reset_index(drop=True)

    df["hour"] = df["trans_date_trans_time"].dt.hour

    df["dayofweek"] = df["trans_date_trans_time"].dt.dayofweek

    df["month"] = df["trans_date_trans_time"].dt.month

    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)



    if "dob" in df.columns:

        dob = pd.to_datetime(df["dob"], errors="coerce")

        df["age"] = (df["trans_date_trans_time"] - dob).dt.days / 365.25

        df["age"] = df["age"].fillna(df["age"].median())

    else:

        df["age"] = 0.0



    df["log_amt"] = np.log1p(df["amt"].astype(float))



    if {"lat", "long", "merch_lat", "merch_long"}.issubset(df.columns):

        df["cust_merchant_dist"] = haversine_np(

            df["lat"].astype(float),

            df["long"].astype(float),

            df["merch_lat"].astype(float),

            df["merch_long"].astype(float),

        )

    else:

        df["cust_merchant_dist"] = 0.0



    g = df.groupby("cc_num", sort=False)

    df["cust_txn_count_prev"] = g.cumcount()



    df["cust_rolling_amt_mean"] = (

        g["amt"]

        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

        .fillna(df["amt"].median())

    )



    df["cust_rolling_amt_std"] = (

        g["amt"]

        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).std())

        .fillna(0.0)

    )



    df["cust_amt_z"] = (

        (df["amt"] - df["cust_rolling_amt_mean"])

        / df["cust_rolling_amt_std"].replace(0, np.nan)

    )



    df["cust_amt_z"] = (

        df["cust_amt_z"]

        .replace([np.inf, -np.inf], np.nan)

        .fillna(0.0)

    )



    if "merchant" in df.columns:

        df["merchant_count_prev"] = df.groupby("merchant", sort=False).cumcount()

    else:

        df["merchant_count_prev"] = 0



    return df


def label_encode_columns(df, cols):

    for col in cols:

        if col in df.columns:

            le = LabelEncoder()

            df[col] = le.fit_transform(df[col].fillna("missing").astype(str))

    return df


def preprocess_sparkov(df):

    if "trans_date_trans_time" not in df.columns:

        raise ValueError("Expected trans_date_trans_time column.")

    if "is_fraud" not in df.columns:

        raise ValueError("Expected is_fraud column.")

    if "cc_num" not in df.columns:

        raise ValueError("Expected cc_num column.")

    if "amt" not in df.columns:

        raise ValueError("Expected amt column.")



    df = df.copy()

    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")

    df = df.dropna(subset=["trans_date_trans_time"]).copy()

    df = df.sort_values("trans_date_trans_time").reset_index(drop=True)



    df = add_rolling_features(df)



    cat_cols = ["merchant", "category", "gender", "city", "state", "job"]

    df = label_encode_columns(df, cat_cols)



    feature_cols = [

        "amt",

        "log_amt",

        "hour",

        "dayofweek",

        "month",

        "is_weekend",

        "is_night",

        "age",

        "cust_merchant_dist",

        "cust_txn_count_prev",

        "cust_rolling_amt_mean",

        "cust_rolling_amt_std",

        "cust_amt_z",

        "merchant_count_prev",

        "city_pop",

        "lat",

        "long",

        "merch_lat",

        "merch_long",

    ]



    feature_cols += [c for c in cat_cols if c in df.columns]

    feature_cols = [c for c in feature_cols if c in df.columns]



    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)



    scaler = StandardScaler()

    X = scaler.fit_transform(X_df).astype(np.float32)



    y = df["is_fraud"].astype(int).to_numpy()



    return df, X, y, feature_cols


def build_edges_from_groups(group_values, k):

    if k <= 0:

        return []



    edges = []

    groups = {}



    for idx, g in enumerate(group_values):

        groups.setdefault(g, []).append(idx)



    rng = np.random.default_rng(graph_seed)



    for _, idxs in groups.items():

        if len(idxs) <= 1:

            continue



        idxs = np.array(idxs)



        for src in idxs:

            possible = idxs[idxs != src]



            if len(possible) == 0:

                continue



            if len(possible) > k:

                dsts = rng.choice(possible, size=k, replace=False)

            else:

                dsts = possible



            for dst in dsts:

                edges.append((int(src), int(dst)))



    return edges


def build_temporal_edges(n_nodes, temporal_k):

    edges = []



    if temporal_k <= 0:

        return edges



    for i in range(n_nodes):

        for j in range(1, temporal_k + 1):

            if i + j < n_nodes:

                edges.append((i, i + j))



    return edges


def make_undirected_edge_index(edges, n_nodes):

    if len(edges) == 0:

        raise ValueError("No edges created.")



    edge_arr = np.array(edges, dtype=np.int64)

    edge_arr = edge_arr[edge_arr[:, 0] != edge_arr[:, 1]]



    rev = edge_arr[:, [1, 0]]

    edge_arr = np.vstack([edge_arr, rev])

    edge_arr = np.unique(edge_arr, axis=0)



    edge_index = torch.tensor(edge_arr.T, dtype=torch.long)



    if edge_index.numel() > 0 and edge_index.max().item() >= n_nodes:

        raise ValueError("edge_index contains invalid node IDs.")



    return edge_index


def safe_auc(y_true, scores):

    valid = np.isfinite(scores)

    if valid.sum() == 0:

        return np.nan



    yv = y_true[valid]

    sv = scores[valid]



    if len(np.unique(yv)) < 2:

        return np.nan



    return roc_auc_score(yv, sv)


def safe_auprc(y_true, scores):

    valid = np.isfinite(scores)

    if valid.sum() == 0:

        return np.nan



    yv = y_true[valid]

    sv = scores[valid]



    if len(np.unique(yv)) < 2:

        return np.nan



    return average_precision_score(yv, sv)


# ============================================================
# Load, split, and build graph
# ============================================================
df_raw = pd.read_csv(args.data_path)
if args.max_nodes:
    df_raw = df_raw.sort_values("trans_date_trans_time").head(args.max_nodes).copy()



print("Raw shape:", df_raw.shape)

print("Raw fraud count:", int(df_raw["is_fraud"].sum()))



df, X_all, y_all, feature_cols = preprocess_sparkov(df_raw)



n_nodes = len(y_all)
preprocess_seconds = time.perf_counter() - start
preprocess_peak_mb = peak_mb()



print("Processed shape:", X_all.shape)

print("Processed fraud count:", int(y_all.sum()))





# ============================================================

# Single split

# ============================================================

skf = StratifiedKFold(n_splits=5, shuffle=False)



for train_full_idx, test_idx in skf.split(X_all, y_all):

    pass



split_point = int(0.8 * len(train_full_idx))

train_pool_idx = train_full_idx[:split_point]

val_idx = train_full_idx[split_point:]



train_idx = train_pool_idx[y_all[train_pool_idx] == 0]



print("Train pool size:", len(train_pool_idx))

print("Train normal-only used:", len(train_idx))

print("Val size:", len(val_idx), "| fraud:", int(y_all[val_idx].sum()))

print("Test size:", len(test_idx), "| fraud:", int(y_all[test_idx].sum()))





# ============================================================

# Build graph once

# ============================================================

edges = []



graph_start = time.perf_counter()
print("Building customer edges...")

edges += build_edges_from_groups(df["cc_num"].values, args.k_customer)



if args.use_merchant_edges and "merchant" in df.columns:

    print("Building merchant edges...")

    edges += build_edges_from_groups(df["merchant"].values, args.k_merchant)



print("Building temporal edges...")

edges += build_temporal_edges(n_nodes, args.temporal_k)



edge_index = make_undirected_edge_index(edges, n_nodes)
del edges



print("edge_index shape:", edge_index.shape)

print("Num edges:", int(edge_index.shape[1]))



data = Data(

    x=torch.tensor(X_all, dtype=torch.float32),

    y=torch.tensor(y_all, dtype=torch.long).view(-1, 1),

    edge_index=edge_index,

)





# ============================================================

# GSP scoring and evaluation

graph_seconds = time.perf_counter() - graph_start
graph_peak_mb = peak_mb()

@torch.no_grad()
def gsp_local_variation(X, edge_index, method="normalized", chunk_size=100000):
    src, dst = edge_index
    degree = torch.bincount(src, minlength=len(X))
    valid = degree > 0
    if method == "residual":
        accumulator = torch.zeros_like(X)
    else:
        accumulator = X.new_zeros(len(X))
    for begin in range(0, src.numel(), chunk_size):
        a = src[begin:begin+chunk_size]
        b = dst[begin:begin+chunk_size]
        diff = X[a] - X[b]
        if method == "residual":
            accumulator.index_add_(0, a, diff)
        else:
            accumulator.scatter_add_(0, a, diff.square().sum(dim=1))
    scores = X.new_full((len(X),), float("nan"))
    if method == "residual":
        scores[valid] = (accumulator[valid] / degree[valid, None]).square().sum(dim=1)
    elif method == "normalized":
        scores[valid] = accumulator[valid] / degree[valid]
    elif method == "unnormalized":
        scores[valid] = accumulator[valid]
    else:
        raise ValueError(method)
    return scores


def evaluate(y, scores, val_idx, test_idx):
    vy, vs = y[val_idx], scores[val_idx]
    ty, ts = y[test_idx], scores[test_idx]
    v = np.isfinite(vs)
    t = np.isfinite(ts)
    result = dict(val_roc_auc=safe_auc(vy, vs), val_average_precision=safe_auprc(vy, vs),
                  test_roc_auc=safe_auc(ty, ts), test_average_precision=safe_auprc(ty, ts),
                  test_coverage=float(t.mean()), test_fraud=int(ty.sum()),
                  test_unscored_fraud=int(ty[~t].sum()))
    threshold = np.nan
    if v.any() and len(np.unique(vy[v])) == 2:
        p, r, thresholds = precision_recall_curve(vy[v], vs[v])
        f = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-15)
        threshold = float(thresholds[np.argmax(f)])
    result['threshold'] = threshold
    if np.isfinite(threshold):
        pred = t & (ts >= threshold)
        result.update(test_f1=f1_score(ty, pred, zero_division=0),
                      test_precision=precision_score(ty, pred, zero_division=0),
                      test_recall=recall_score(ty, pred, zero_division=0))
    budgets = []
    eligible = np.flatnonzero(t)
    order = eligible[np.argsort(-ts[eligible], kind="stable")]
    for fraction in [0.001, 0.005, 0.01, 0.05]:
        k = max(1, int(np.ceil(fraction*len(ty))))
        chosen = order[:k]
        hits = int(ty[chosen].sum())
        budgets.append(dict(budget_fraction=fraction, requested_k=k, investigated=len(chosen),
                            fraud_found=hits, precision_at_k=hits/len(chosen) if len(chosen) else np.nan,
                            recall_at_k=hits/ty.sum() if ty.sum() else np.nan))
    return result, budgets

out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
rows, budget_rows = [], []
for method in ["normalized", "unnormalized", "residual"]:
    tick = time.perf_counter()
    scores = gsp_local_variation(data.x, data.edge_index, method, args.chunk_size).cpu().numpy()
    scoring_seconds = time.perf_counter() - tick
    scoring_peak_mb = peak_mb()
    metrics, budgets = evaluate(y_all, scores, val_idx, test_idx)
    row = dict(method=method, nodes=n_nodes, directed_edges=edge_index.shape[1],
               features=data.x.shape[1], chunk_size=args.chunk_size, seed=seed,
               preprocessing_seconds=preprocess_seconds, graph_seconds=graph_seconds,
               training_seconds=0.0, scoring_seconds=scoring_seconds,
               pipeline_seconds=preprocess_seconds+graph_seconds+scoring_seconds,
               preprocessing_peak_rss_mb=preprocess_peak_mb, graph_peak_rss_mb=graph_peak_mb,
               cumulative_peak_rss_mb=scoring_peak_mb, **metrics)
    rows.append(row)
    budget_rows.extend(dict(method=method, nodes=n_nodes, **b) for b in budgets)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(out / "budgets.csv", index=False)
    print(row, flush=True)
print("Results saved to", out)
