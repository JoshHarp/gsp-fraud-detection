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
parser.add_argument("--method", choices=["normalized", "unnormalized", "residual", "all"], default="all")
parser.add_argument("--chunk_size", type=int, default=100000)
parser.add_argument("--output_dir", default="results/gsp_train_only")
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

from sparkov_shared_preprocessing import preprocess_sparkov, build_edges_from_groups, build_temporal_edges, make_undirected_edge_index, evaluate, fingerprint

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



out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
rows, budget_rows = [], []
for method in (["normalized", "unnormalized", "residual"] if args.method == "all" else [args.method]):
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
    row.update(preprocessing_protocol="train_pool_only", device="cpu", graph_hash=fingerprint(edge_index.numpy()), test_hash=fingerprint(test_idx), feature_hash=fingerprint(X_all), train_hash=fingerprint(train_idx), val_hash=fingerprint(val_idx), scored_nodes=n_nodes)
    pd.DataFrame(dict(node_id=test_idx, label=y_all[test_idx], score=scores[test_idx])).to_csv(out / f"scores_{method}.csv", index=False)
    rows.append(row)
    budget_rows.extend(dict(method=method, nodes=n_nodes, **b) for b in budgets)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(out / "budgets.csv", index=False)
    print(row, flush=True)
print("Results saved to", out)
