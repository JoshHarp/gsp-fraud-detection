# Graph Signal Processing for Fraud Detection

This project compares graph signal processing (GSP) anomaly scores with graph autoencoders on simulated Sparkov credit-card transactions. It examines fraud detection performance, investigation budgets, and computational costs across three graph sizes.

## Experiments

The experiment uses 50,000, 250,000, and 1,296,675 transactions. Each size includes normalized, unnormalized, and residual GSP scores, plus graph autoencoders using GAT, GCNII, TransformerConv, and PNA. The GNN configuration uses latent dimension 32 and seed 42. See [experiment commands](docs/experiment-commands.md) for the run configuration.

Reported aggregate metrics, budget evaluations, resource summaries, a Pareto analysis, and figures are in `results/`. The original verification report records 957 passing checks; it is not an independent rerun. Its scope and limitations are described in [the original results README](results/README.txt).

On the full graph, the residual GSP score achieved ROC-AUC 0.912 and average precision 0.112; GCNII achieved ROC-AUC 0.862 and average precision 0.278. Their recorded pipeline times were approximately 40.67 and 1,146.14 seconds, respectively. Both ran on the GPU workstation, but the GSP operations used CPU and GNN operations used CUDA, so the timings are not a same-device comparison.

## Interpretation

These results use a single seed and transductive graphs. Both methods ran on the GPU workstation; the GSP script uses CPU operations and GNNs used CUDA. The saved verification checks do not reconstruct the graph, independently verify all preprocessing fingerprints, or reproduce validation threshold selection. Operational-constraint selections are retrospective. Consult the original results README for further measurement limitations.

## Reproduction status

The `experiments/` directory contains the experiment scripts and model files. The four model files match the supplied files confirmed as used in the workstation runs. Original per-run outputs, the dataset, and the exact software environment are not included. The full experiments have not been rerun in this environment, so exact reproduction is not yet established. See [dependencies](docs/dependencies.md) and [experiment commands](docs/experiment-commands.md).
