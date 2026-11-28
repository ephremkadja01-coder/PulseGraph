import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvLayer(nn.Module):
    """
    Convolution spectrale sur graphe d'ordre 1 :
    H_out = A_norm @ H_in @ W + b
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, Time, Nodes, Channels)
        # adj_norm shape: (Nodes, Nodes)
        support = self.linear(x)
        out = torch.einsum("ij,btjc->btic", adj_norm, support)
        return out


class TemporalGatedConv(nn.Module):
    """
    Convolution temporelle 1D avec Gated Linear Unit (GLU) :
    separe les canaux en deux moities P et Q et calcule P * sigmoid(Q).
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=2 * out_channels,
            kernel_size=(kernel_size, 1),
            padding=(padding, 0),
        )
        self.residual = (
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, Time, Nodes, Channels) -> permute vers (Batch, Channels, Time, Nodes)
        x_perm = x.permute(0, 3, 1, 2)
        res = self.residual(x_perm)
        conv_out = self.conv(x_perm)
        p, q = torch.chunk(conv_out, 2, dim=1)
        gated = (p * torch.sigmoid(q)) + res
        return gated.permute(0, 2, 3, 1)


class STGCNBlock(nn.Module):
    """
    Bloc Spatio-Temporel (Sandwich Architecture : Temporal -> Spatial -> Temporal).
    """

    def __init__(self, in_channels: int, spatial_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.temp1 = TemporalGatedConv(in_channels, spatial_channels)
        self.graph_conv = GraphConvLayer(spatial_channels, spatial_channels)
        self.temp2 = TemporalGatedConv(spatial_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = self.temp1(x)
        h = F.relu(self.graph_conv(h, adj_norm))
        h = self.temp2(h)
        h = self.norm(h)
        return self.dropout(h)


class PulseSTGCN(nn.Module):
    """
    Reseau de Neurones Spatio-Temporel complet pour la prediction de vitesse sur graphe routier.
    Entree : (Batch, Seq_Len, Nodes, Features)
    Sortie : (Batch, Horizon, Nodes)
    """

    def __init__(
        self,
        in_features: int = 3,
        hidden_channels: int = 32,
        seq_len: int = 12,
        horizon: int = 12,
    ):
        super().__init__()
        self.block1 = STGCNBlock(in_features, hidden_channels, hidden_channels)
        self.block2 = STGCNBlock(hidden_channels, hidden_channels, hidden_channels)
        self.temporal_proj = nn.Linear(seq_len * hidden_channels, horizon)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = x.shape
        h = self.block1(x, adj_norm)
        h = self.block2(h, adj_norm)
        # Aplatissement de la dimension temporelle par noeud : (B, N, T * C)
        h_flat = h.permute(0, 2, 1, 3).reshape(b, n, t * h.shape[-1])
        # Projection vers l'horizon futur : (B, N, Horizon) -> (B, Horizon, N)
        out = self.temporal_proj(h_flat).permute(0, 2, 1)
        return out
