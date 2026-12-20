import os
import time
from pathlib import Path
from sparkov_shared_preprocessing import preprocess_sparkov, split_indices, build_edges_from_groups, build_temporal_edges, make_undirected_edge_index, evaluate, fingerprint, peak_mb

import gc

import copy

import argparse

import numpy as np

import pandas as pd

import torch



from sklearn.model_selection import StratifiedKFold

from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score



from torch_geometric.data import Data

from torch_geometric.loader import NeighborLoader





parser = argparse.ArgumentParser()



parser.add_argument("--model", required=True, choices=["gat", "gcnii", "transformer", "pna"])

parser.add_argument("--data_path", default="data/fraudTrain.csv")

parser.add_argument("--latent_dims", nargs="+", type=int, default=[32])



parser.add_argument("--k_customer", type=int, default=1)

parser.add_argument("--k_merchant", type=int, default=0)

parser.add_argument("--temporal_k", type=int, default=2)

parser.add_argument("--use_merchant_edges", action="store_true")



parser.add_argument("--epochs", type=int, default=100)

parser.add_argument("--patience", type=int, default=15)

parser.add_argument("--lr", type=float, default=1e-3)

parser.add_argument("--num_layers", type=int, default=2)

parser.add_argument("--seed", type=int, default=42)



parser.add_argument(

    "--results_csv",

    default="sparkov_gae_fixed_split_uncertainty_results.csv"

)



parser.add_argument(

    "--best_csv",

    default="sparkov_gae_fixed_split_uncertainty_best_results.csv"

)

parser.add_argument("--output_dir", default="results/gnn_train_only")
parser.add_argument("--max_nodes", type=int, default=0)
args = parser.parse_args()



seed = args.seed

graph_seed = 42



np.random.seed(seed)

torch.manual_seed(seed)



if torch.cuda.is_available():

    torch.cuda.manual_seed_all(seed)



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



if args.model == "pna":

    NUM_NEIGHBORS = [6, 3]

    TRAIN_BATCH_SIZE = 256

    EVAL_BATCH_SIZE = 512

else:

    NUM_NEIGHBORS = [10, 5]

    TRAIN_BATCH_SIZE = 1024

    EVAL_BATCH_SIZE = 2048



percentiles = [90, 92, 94, 95, 96, 97, 98, 99]



print("Device:", device)

print("Model:", args.model)

print("Latent dims:", args.latent_dims)

print("Results CSV:", os.path.abspath(args.results_csv))

print("Best CSV:", os.path.abspath(args.best_csv))





def append_df(df, path):

    if df is None or len(df) == 0:

        return

    if os.path.exists(path):

        df.to_csv(path, mode="a", header=False, index=False)

    else:

        df.to_csv(path, index=False)





if args.model == "gat":

    from models import GraphAutoEncoder

elif args.model == "gcnii":

    from gae_gcnii import GraphAutoEncoderGCNII

elif args.model == "transformer":

    from gae_transformer import GraphAutoEncoderTransformer

elif args.model == "pna":

    from gae_pna import GraphAutoEncoderPNA, compute_deg_histogram





def build_model(model_name, data, latent_dim):

    input_dim = data.num_node_features



    if model_name == "gat":

        return GraphAutoEncoder(

            input_dim=input_dim,

            latent_dim=latent_dim,

        ).to(device)



    if model_name == "gcnii":

        return GraphAutoEncoderGCNII(

            input_dim=input_dim,

            latent_dim=latent_dim,

            num_layers=args.num_layers,

        ).to(device)



    if model_name == "transformer":

        return GraphAutoEncoderTransformer(

            input_dim=input_dim,

            latent_dim=latent_dim,

            num_layers=args.num_layers,

        ).to(device)



    if model_name == "pna":

        deg = compute_deg_histogram(

            data.edge_index,

            num_nodes=data.num_nodes,

            max_degree=2000,

        )



        return GraphAutoEncoderPNA(

            input_dim=input_dim,

            latent_dim=latent_dim,

            deg=deg,

        ).to(device)



    raise ValueError(model_name)





def forward_recon(model, batch):

    out = model(batch)

    if isinstance(out, (tuple, list)) and len(out) == 2:

        return out[1]

    return out





def make_loader(data, input_idx, shuffle=False, eval_loader=False):

    input_nodes = torch.tensor(input_idx, dtype=torch.long)



    return NeighborLoader(

        data,

        input_nodes=input_nodes,

        num_neighbors=NUM_NEIGHBORS,

        batch_size=EVAL_BATCH_SIZE if eval_loader else TRAIN_BATCH_SIZE,

        shuffle=shuffle,

        num_workers=2,

    )





def recon_scores(model, loader, n_nodes):

    model.eval()

    scores = np.full(n_nodes, np.nan, dtype=np.float32)



    with torch.no_grad():

        for batch in loader:

            batch = batch.to(device)

            seed_n = batch.batch_size



            recon_x = forward_recon(model, batch)

            recon_x = torch.nan_to_num(recon_x, nan=0.0, posinf=0.0, neginf=0.0)



            diff = (batch.x[:seed_n] - recon_x[:seed_n]) ** 2

            diff = torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)



            err = diff.mean(dim=1).detach().cpu().numpy()

            seed_ids = batch.n_id[:seed_n].detach().cpu().numpy()



            scores[seed_ids] = err



    return scores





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





def train_unsupervised(model, data, train_idx, val_idx, y_all, latent_dim):

    train_loader = make_loader(data, train_idx, shuffle=True, eval_loader=False)

    val_loader = make_loader(data, val_idx, shuffle=False, eval_loader=True)



    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)



    best_state = None

    best_val_auc = -float("inf")

    wait = 0



    for epoch in range(args.epochs):

        model.train()



        total_loss = 0.0

        n_batches = 0



        for batch in train_loader:

            batch = batch.to(device)

            optimizer.zero_grad(set_to_none=True)



            seed_n = batch.batch_size



            recon_x = forward_recon(model, batch)

            recon_x = torch.nan_to_num(recon_x, nan=0.0, posinf=0.0, neginf=0.0)



            y_seed = batch.y[:seed_n].view(-1)

            normal_mask = y_seed == 0



            if normal_mask.sum().item() == 0:

                continue



            x_seed = batch.x[:seed_n][normal_mask]

            r_seed = recon_x[:seed_n][normal_mask]



            x_seed = torch.nan_to_num(x_seed, nan=0.0, posinf=0.0, neginf=0.0)

            r_seed = torch.nan_to_num(r_seed, nan=0.0, posinf=0.0, neginf=0.0)



            loss = model.loss_function(x_seed, r_seed)



            if not torch.isfinite(loss):

                continue



            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()



            total_loss += float(loss.item())

            n_batches += 1



        if n_batches == 0:

            print("No valid batches; stopping")

            break



        avg_loss = total_loss / n_batches



        val_scores = recon_scores(model, val_loader, data.num_nodes)

        val_auc = safe_auc(y_all[val_idx], val_scores[val_idx])



        print(

            f"{args.model.upper()} latent={latent_dim} "

            f"Epoch {epoch+1:03d} | loss={avg_loss:.6f} | val_auc={val_auc:.6f}"

        )



        if np.isfinite(val_auc) and val_auc > best_val_auc:

            best_val_auc = val_auc

            best_state = copy.deepcopy(model.state_dict())

            wait = 0

        else:

            wait += 1



            if wait >= args.patience:

                print("Early stopping")

                break



    if best_state is not None:

        model.load_state_dict(best_state)



    del train_loader, val_loader

    gc.collect()



    if torch.cuda.is_available():

        torch.cuda.empty_cache()



    return model, best_val_auc, epoch + 1






def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()

start = time.perf_counter()
df_raw = pd.read_csv(args.data_path)
if args.max_nodes:
    df_raw = df_raw.sort_values("trans_date_trans_time").head(args.max_nodes).copy()
df, X_all, y_all, feature_cols = preprocess_sparkov(df_raw)
n_nodes = len(y_all)
train_pool_idx, train_idx, val_idx, test_idx = split_indices(y_all)
preprocessing_seconds = time.perf_counter() - start
preprocessing_peak_rss_mb = peak_mb()
tick = time.perf_counter()
edges = build_edges_from_groups(df["cc_num"].values, args.k_customer)
if args.use_merchant_edges and "merchant" in df:
    edges += build_edges_from_groups(df["merchant"].values, args.k_merchant)
edges += build_temporal_edges(n_nodes, args.temporal_k)
edge_index = make_undirected_edge_index(edges, n_nodes)
del edges
data = Data(x=torch.tensor(X_all, dtype=torch.float32), y=torch.tensor(y_all, dtype=torch.long).view(-1,1), edge_index=edge_index)
graph_seconds = time.perf_counter() - tick
graph_peak_rss_mb = peak_mb()
meta = dict(preprocessing_protocol="train_pool_only", graph_hash=fingerprint(edge_index.numpy()), feature_hash=fingerprint(X_all), train_hash=fingerprint(train_idx), val_hash=fingerprint(val_idx), test_hash=fingerprint(test_idx), nodes=n_nodes, directed_edges=edge_index.shape[1], features=data.x.shape[1], seed=seed, device=str(device), preprocessing_seconds=preprocessing_seconds, graph_seconds=graph_seconds, preprocessing_peak_rss_mb=preprocessing_peak_rss_mb, graph_peak_rss_mb=graph_peak_rss_mb)
for latent_dim in args.latent_dims:
    out = Path(args.output_dir) / f"{args.model}_seed{seed}_latent{latent_dim}"
    out.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(); tick = time.perf_counter()
    model = build_model(args.model, data, latent_dim)
    model, best_val_auc, epochs_run = train_unsupervised(model, data, train_idx, val_idx, y_all, latent_dim)
    sync(); training_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    val_loader = make_loader(data, val_idx, eval_loader=True)
    test_loader = make_loader(data, test_idx, eval_loader=True)
    val_scores = recon_scores(model, val_loader, n_nodes)
    test_scores = recon_scores(model, test_loader, n_nodes)
    sync(); scoring_seconds = time.perf_counter() - tick
    scores = test_scores.copy(); scores[val_idx] = val_scores[val_idx]
    metrics, budgets = evaluate(y_all, scores, val_idx, test_idx)
    row = dict(**meta, method="gae_"+args.model, latent_dim=latent_dim, epochs_run=epochs_run, best_val_auc=best_val_auc, training_seconds=training_seconds, scoring_seconds=scoring_seconds, scored_nodes=len(val_idx)+len(test_idx), pipeline_seconds=preprocessing_seconds+graph_seconds+training_seconds+scoring_seconds, cumulative_peak_rss_mb=peak_mb(), gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2 if device.type=="cuda" else 0, **metrics)
    pd.DataFrame([row]).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame([dict(method=row["method"], nodes=n_nodes, **b) for b in budgets]).to_csv(out / "budgets.csv", index=False)
    pd.DataFrame(dict(node_id=test_idx, label=y_all[test_idx], score=scores[test_idx])).to_csv(out / "scores.csv", index=False)
    print(row, flush=True)
    del model, val_loader, test_loader, val_scores, test_scores, scores
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()
