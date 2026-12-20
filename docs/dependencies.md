# Dependencies

The scripts import NumPy, pandas, scikit-learn, PyTorch, PyTorch Geometric, and Matplotlib. Python 3.10 or later is specified by the consolidation script. The original workstation's exact versions and CUDA environment are not known. PyTorch Geometric neighbor sampling may require a compatible `pyg-lib` or `torch-sparse` installation; use the installation guidance for the particular PyTorch, operating system, and CUDA combination.

One separate local environment has Python 3.12.1, NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, PyTorch 2.9.0, PyTorch Geometric 2.7.0, and Matplotlib 3.10.7. These are local observations, not evidence of the original experiment environment, and do not guarantee full-run compatibility.

Create an isolated Python environment and install compatible versions of these packages. Record the resolved versions, CUDA runtime and hardware for a reproduced experiment. The original experiments used CUDA for GNN runs; the script automatically falls back to CPU if CUDA is unavailable, which changes timing and potentially numerical behavior.

Run the small graph utility check from the project root with `python -m unittest discover -s tests`. This check does not train a model or validate experimental results.
