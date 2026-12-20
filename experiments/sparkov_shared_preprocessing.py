import time, resource, sys, hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, f1_score, precision_score, recall_score

def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == 'darwin' else 1024)

def split_indices(y):
    for full, test in StratifiedKFold(n_splits=5, shuffle=False).split(np.zeros(len(y)), y):
        pass
    cut = int(.8 * len(full))
    pool, val = full[:cut], full[cut:]
    return pool, pool[y[pool] == 0], val, test

def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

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


def add_rolling_features(df, train_pool):

    df = df.sort_values("trans_date_trans_time").reset_index(drop=True)

    df["hour"] = df["trans_date_trans_time"].dt.hour

    df["dayofweek"] = df["trans_date_trans_time"].dt.dayofweek

    df["month"] = df["trans_date_trans_time"].dt.month

    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)



    if "dob" in df.columns:

        dob = pd.to_datetime(df["dob"], errors="coerce")

        df["age"] = (df["trans_date_trans_time"] - dob).dt.days / 365.25

        df["age"] = df["age"].fillna(df["age"].iloc[train_pool].median())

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

        .fillna(df["amt"].iloc[train_pool].median())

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


def label_encode_columns(df, cols, train_pool):

    for col in cols:

        if col in df.columns:

            le = LabelEncoder()

            values = df[col].fillna("missing").astype(str)
            le.fit(values.iloc[train_pool])
            df[col] = values.map(dict(zip(le.classes_, range(len(le.classes_))))).fillna(-1).astype(int)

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



    y = df["is_fraud"].astype(int).to_numpy()
    train_pool, _, _, _ = split_indices(y)
    df = add_rolling_features(df, train_pool)



    cat_cols = ["merchant", "category", "gender", "city", "state", "job"]

    encoded = label_encode_columns(df.copy(), cat_cols, train_pool)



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



    X_df = encoded[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)



    scaler = StandardScaler()

    scaler.fit(X_df.iloc[train_pool])
    X = scaler.transform(X_df).astype(np.float32)



    y = df["is_fraud"].astype(int).to_numpy()



    return df, X, y, feature_cols


def build_edges_from_groups(group_values, k):

    if k <= 0:

        return []



    edges = []

    groups = {}



    for idx, g in enumerate(group_values):

        groups.setdefault(g, []).append(idx)



    rng = np.random.default_rng(42)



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
    result['val_f1'] = float(np.max(f)) if np.isfinite(threshold) else np.nan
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
