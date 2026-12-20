"""
Graph AutoEncoder variant using TransformerConv as the encoder backbone.

Why try this:
- Attention-style message passing can help with longer-range dependencies and heterophily-ish patterns.
- In practice, TransformerConv + residuals + (LayerNorm/BatchNorm) often outperforms plain GAT stacks.

Requires:
- torch
- torch_geometric

Usage sketch:
    from gae_transformer import GraphAutoEncoderTransformer
    model = GraphAutoEncoderTransformer(input_dim=data.num_features, latent_dim=64)

Notes:
- This uses concat=False to keep dimensions stable across layers (easier drop-in).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import TransformerConv


class GraphEncoderTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        heads: int = 4,
        dropout: float = 0.2,
        use_layernorm: bool = True,
    ):
        super().__init__()

        self.lin_in = nn.Linear(input_dim, hidden_dim)

        self.convs = nn.ModuleList(
            [
                TransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    heads=heads,
                    concat=False,      # keep output dim = hidden_dim
                    dropout=dropout,
                    beta=True,         # learnable skip connection (if supported)
                )
                for _ in range(num_layers)
            ]
        )

        if use_layernorm:
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers + 1)])
        else:
            self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers + 1)])

        self.dropout = dropout

        self.lin_out = nn.Linear(hidden_dim, latent_dim)
        self.bn_out = nn.BatchNorm1d(latent_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.lin_in(x)
        x = self.norms[0](x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        for i, conv in enumerate(self.convs, start=1):
            h = conv(x, edge_index)
            # Explicit residual (in addition to beta skip inside TransformerConv, if enabled)
            x = x + h
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.lin_out(x)
        x = self.bn_out(x)
        return x


class GraphDecoderMLP(nn.Module):
    """Same decoder style as your current implementation (MLP to reconstruct x)."""

    def __init__(self, latent_dim: int, output_dim: int):
        super().__init__()

        self.fc1 = nn.Linear(latent_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.drop1 = nn.Dropout(0.1)

        self.fc2 = nn.Linear(64, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.1)

        self.fc3 = nn.Linear(128, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.drop3 = nn.Dropout(0.15)

        self.fc4 = nn.Linear(256, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.bn1(self.fc1(z)))
        z = self.drop1(z)

        z = F.relu(self.bn2(self.fc2(z)))
        z = self.drop2(z)

        z = F.relu(self.bn3(self.fc3(z)))
        z = self.drop3(z)

        out = self.fc4(z)
        return out


class GraphAutoEncoderTransformer(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, **encoder_kwargs):
        super().__init__()
        self.encoder = GraphEncoderTransformer(input_dim, latent_dim, **encoder_kwargs)
        self.decoder = GraphDecoderMLP(latent_dim, input_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        z = self.encoder(x, edge_index)
        recon_x = self.decoder(z)
        return z, recon_x

    @staticmethod
    def loss_function(x: torch.Tensor, recon_x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(recon_x, x, reduction="mean")

    # -------------------------
    # Anomaly scoring utilities
    # -------------------------
    @torch.no_grad()
    def fit_scoring(
        self,
        data,
        normal_mask: torch.Tensor | None = None,
        feature_scale: str | None = "std",
        latent_ridge: float = 1e-3,
    ):
        """
        Fit statistics used for anomaly scoring.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph data containing x and edge_index.
        normal_mask : BoolTensor, optional
            If you have known-normal nodes (one-class setting), pass a boolean mask of shape [N]
            indicating nodes to use to fit statistics. If None, uses all nodes.
        feature_scale : {"std","mad",None}
            Per-feature scaling used in reconstruction error:
            - "std": standard deviation over normal nodes
            - "mad": median absolute deviation over normal nodes (robust)
            - None: no scaling
        latent_ridge : float
            Diagonal ridge added to latent covariance before inversion (stability).
        """
        device = data.x.device
        x, edge_index = data.x, data.edge_index

        # Encode/reconstruct all nodes (full graph context), then subset for stats.
        z = self.encoder(x, edge_index)
        recon_x = self.decoder(z)

        if normal_mask is None:
            normal_mask = torch.ones(x.size(0), dtype=torch.bool, device=device)

        x_n = x[normal_mask]
        recon_n = recon_x[normal_mask]
        z_n = z[normal_mask]

        # --- Feature scaling for reconstruction error ---
        self._feat_scale = None
        if feature_scale is not None:
            fs = feature_scale.lower()
            if fs == "std":
                scale = x_n.std(dim=0, unbiased=False)
            elif fs == "mad":
                med = x_n.median(dim=0).values
                scale = (x_n - med).abs().median(dim=0).values
                scale = 1.4826 * scale  # consistent with std under normality
            else:
                raise ValueError("feature_scale must be one of {'std','mad',None}")

            # Avoid division by ~0
            scale = torch.clamp(scale, min=1e-6)
            self._feat_scale = scale.detach()

        # --- Recon-score stats (for z-scoring / hybrid) ---
        recon_scores = self._node_recon_error(x_n, recon_n, metric="mse", reduce="mean", feat_scale=self._feat_scale)
        self._recon_mu = recon_scores.mean().detach()
        self._recon_std = torch.clamp(recon_scores.std(unbiased=False), min=1e-6).detach()

        # --- Latent Mahalanobis stats ---
        self._z_mu = z_n.mean(dim=0, keepdim=True).detach()
        zc = (z_n - self._z_mu)

        cov = (zc.T @ zc) / max(int(zc.size(0)) - 1, 1)
        cov = cov + latent_ridge * torch.eye(cov.size(0), device=device, dtype=cov.dtype)
        self._z_inv_cov = torch.linalg.inv(cov).detach()

        mahal_scores = self._latent_mahalanobis(z_n)
        self._mahal_mu = mahal_scores.mean().detach()
        self._mahal_std = torch.clamp(mahal_scores.std(unbiased=False), min=1e-6).detach()

        return self

    @staticmethod
    def _node_recon_error(
        x: torch.Tensor,
        recon_x: torch.Tensor,
        metric: str = "mse",
        reduce: str = "mean",
        feat_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute per-node reconstruction error.

        Returns
        -------
        scores : Tensor [N]
            One score per node. Higher means more anomalous.
        """
        if feat_scale is not None:
            diff = (x - recon_x) / feat_scale
        else:
            diff = (x - recon_x)

        metric = metric.lower()
        reduce = reduce.lower()

        if metric == "mse":
            per_feat = diff.pow(2)
        elif metric == "mae":
            per_feat = diff.abs()
        else:
            raise ValueError("metric must be 'mse' or 'mae'")

        if reduce == "mean":
            return per_feat.mean(dim=1)
        elif reduce == "sum":
            return per_feat.sum(dim=1)
        else:
            raise ValueError("reduce must be 'mean' or 'sum'")

    @torch.no_grad()
    def _latent_mahalanobis(self, z: torch.Tensor) -> torch.Tensor:
        """
        Per-node Mahalanobis distance in latent space using fitted (mu, inv_cov).
        Call fit_scoring() first.
        """
        if not hasattr(self, "_z_mu") or self._z_mu is None or not hasattr(self, "_z_inv_cov") or self._z_inv_cov is None:
            raise RuntimeError("Call fit_scoring(...) before using latent_mahalanobis scoring.")

        d = (z - self._z_mu)
        return torch.sum((d @ self._z_inv_cov) * d, dim=1)

    @torch.no_grad()
    def score_nodes(
        self,
        data,
        score_type: str = "recon_mse",
        recon_metric: str = "mse",
        recon_reduce: str = "mean",
        use_feature_scale: bool = True,
    ) -> torch.Tensor:
        """
        Compute anomaly scores for all nodes.

        score_type:
            - "recon_mse" / "recon_mae": reconstruction error (no stats needed)
            - "mahal": latent Mahalanobis distance (requires fit_scoring)
            - "hybrid": z-scored recon + z-scored mahal (requires fit_scoring)

        Returns
        -------
        scores : Tensor [N]
            Higher means more anomalous.
        """
        self.eval()
        x, edge_index = data.x, data.edge_index
        z = self.encoder(x, edge_index)
        recon_x = self.decoder(z)

        feat_scale = self._feat_scale if (use_feature_scale and hasattr(self, "_feat_scale")) else None

        st = score_type.lower()
        if st in {"recon_mse", "recon_mae"}:
            if st == "recon_mae":
                recon_metric = "mae"
            else:
                recon_metric = "mse"
            return self._node_recon_error(x, recon_x, metric=recon_metric, reduce=recon_reduce, feat_scale=feat_scale)

        if st == "mahal":
            return self._latent_mahalanobis(z)

        if st == "hybrid":
            if not (hasattr(self, "_recon_mu") and hasattr(self, "_recon_std") and hasattr(self, "_mahal_mu") and hasattr(self, "_mahal_std")):
                raise RuntimeError("Call fit_scoring(...) before using hybrid scoring.")

            recon = self._node_recon_error(x, recon_x, metric=recon_metric, reduce=recon_reduce, feat_scale=feat_scale)
            recon_z = (recon - self._recon_mu) / self._recon_std

            mahal = self._latent_mahalanobis(z)
            mahal_z = (mahal - self._mahal_mu) / self._mahal_std

            return recon_z + mahal_z

        raise ValueError("score_type must be one of {'recon_mse','recon_mae','mahal','hybrid'}")
