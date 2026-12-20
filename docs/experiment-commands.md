# Experiment run record

The commands below describe the experiment configuration. Run them from the project root with `data/fraudTrain.csv` and the necessary environment. The full-size run uses all input rows and reaches 1,296,675 nodes only with the corresponding original input. The four model files match the supplied files confirmed as used in the workstation runs; the exact original environment remains unverified.

```bash
python3 experiments/sparkov_gsp_revised.py --data_path data/fraudTrain.csv --max_nodes 50000 --output_dir results/gsp_50k
python3 experiments/sparkov_gsp_revised.py --data_path data/fraudTrain.csv --max_nodes 250000 --output_dir results/gsp_250k
python3 experiments/sparkov_gsp_revised.py --data_path data/fraudTrain.csv --output_dir results/gsp_train_only

for model in gat gcnii transformer pna; do
  python3 experiments/sparkov_gae_revised.py --model "$model" --latent_dims 32 --seed 42 --max_nodes 50000 --output_dir results/gnn_50k
  python3 experiments/sparkov_gae_revised.py --model "$model" --latent_dims 32 --seed 42 --max_nodes 250000 --output_dir results/gnn_250k
  python3 experiments/sparkov_gae_revised.py --model "$model" --latent_dims 32 --seed 42 --output_dir results/gnn_train_only
done

python3 experiments/sparkov_consolidate_results.py
```

The loop groups the runs by model and has not been executed in this environment. The consolidation script requires individual metrics, budget, and per-node score files for all configurations. It refuses to overwrite an existing `sparkov_consolidated_results` directory; choose a new output directory if needed.

The GNN configuration uses Adam, learning rate 0.001, up to 100 epochs, patience 15, and gradient clipping 1.0. The graph uses customer k=1 and temporal k=2, with merchant edges disabled. Training uses normal transactions, checkpoint selection uses validation ROC-AUC, and threshold selection uses maximum validation F1. Both methods ran on the GPU workstation; the GSP operations used CPU and the GNNs used CUDA. Investigation budgets were 0.1%, 0.5%, 1%, and 5%. Fanouts were [10, 5] with training/evaluation batches 1024/2048 for GAT, GCNII, and TransformerConv, and [6, 3] with batches 256/512 for PNA.

## Dependencies to verify

The supplied scripts import Python packages NumPy, pandas, scikit-learn, PyTorch, PyTorch Geometric, and Matplotlib. Exact versions, Python version, CUDA version, and any PyTorch Geometric sampling extensions used in the original runs are not recorded in the supplied material. Install compatible versions for the target platform and record them before claiming reproducibility.
