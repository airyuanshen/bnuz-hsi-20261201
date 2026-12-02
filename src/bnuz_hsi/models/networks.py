"""Unified PyTorch GPU model architectures for hyperspectral classification."""
import torch
import torch.nn as nn
import torch.nn.functional as F_nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, ch), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class ResSEBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = SEBlock(c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if (stride != 1 or c_in != c_out) else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F_nn.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F_nn.relu(out + self.skip(x), inplace=True)


class CNN1D(nn.Module):
    """2-channel 1D-CNN on 245-band reflectance + 1st spectral derivative."""
    def __init__(self, in_ch: int = 2, n_cls: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, n_cls),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN2D(nn.Module):
    """Compact 12-channel 15x15 spectral-spatial 2D-CNN."""
    def __init__(self, in_ch: int = 12, n_cls: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(96, n_cls),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleSSRN(nn.Module):
    """Dual-scale (9x9 fine + 29x29 canopy context) residual SE attention network."""
    def __init__(self, in_ch: int = 12, n_cls: int = 10, ps_small: int = 9):
        super().__init__()
        self.ps_small = ps_small
        self.stem_fine = nn.Sequential(
            nn.Conv2d(in_ch, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), SEBlock(32)
        )
        self.fine = nn.Sequential(ResSEBlock(32, 48, stride=1), ResSEBlock(48, 64, stride=2))
        self.stem_macro = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), SEBlock(32)
        )
        self.macro = nn.Sequential(ResSEBlock(32, 48, stride=2), ResSEBlock(48, 64, stride=2))
        self.head = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(64 * 4, 96), nn.ReLU(inplace=True),
            nn.Dropout(0.25), nn.Linear(96, n_cls),
        )

    def forward(self, x_large: torch.Tensor) -> torch.Tensor:
        c0 = (x_large.shape[-1] - self.ps_small) // 2
        x_fine = x_large[:, :, c0:c0 + self.ps_small, c0:c0 + self.ps_small]
        ff = self.fine(self.stem_fine(x_fine))
        fm = self.macro(self.stem_macro(x_large))
        feat = torch.cat([
            ff.mean(dim=(2, 3)), ff.amax(dim=(2, 3)),
            fm.mean(dim=(2, 3)), fm.amax(dim=(2, 3)),
        ], dim=1)
        return self.head(feat)


class ResMLP(nn.Module):
    """Residual MLP for tabular + DINO cross-modal feature fusion."""
    def __init__(self, d_in: int, n_cls: int = 10, hid: int = 256):
        super().__init__()
        self.in_l = nn.Sequential(nn.Linear(d_in, hid), nn.LayerNorm(hid), nn.GELU())
        self.b1 = nn.Sequential(nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
                                nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.b2 = nn.Sequential(nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
                                nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(hid, n_cls))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_l(x)
        h = F_nn.gelu(h + self.b1(h))
        h = F_nn.gelu(h + self.b2(h))
        return self.head(h)


class SparseGATLayer(nn.Module):
    """Pure-PyTorch sparse edge-weighted residual Graph Attention layer."""
    def __init__(self, d_in: int, d_out: int, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        assert d_out % heads == 0
        self.heads = heads
        self.dh = d_out // heads
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.dh))
        self.att_dst = nn.Parameter(torch.empty(heads, self.dh))
        self.att_aff = nn.Parameter(torch.ones(heads))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.skip = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, aff: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        h = self.lin(self.drop(x)).view(N, self.heads, self.dh)
        alpha_s = (h * self.att_src).sum(dim=-1)
        alpha_d = (h * self.att_dst).sum(dim=-1)
        e = F_nn.leaky_relu(alpha_s[src] + alpha_d[dst] + aff.unsqueeze(-1) * self.att_aff, 0.2).clamp(-10.0, 10.0)
        ew = torch.exp(e)
        num = torch.zeros((N, self.heads, self.dh), device=x.device, dtype=h.dtype)
        den = torch.zeros((N, self.heads, 1), device=x.device, dtype=h.dtype)
        num.index_add_(0, dst, h[src] * ew.unsqueeze(-1))
        den.index_add_(0, dst, ew.unsqueeze(-1))
        agg = (num / (den + 1e-6)).reshape(N, -1)
        return self.norm(F_nn.elu(agg + self.skip(x)))


class SuperpixelGAT(nn.Module):
    """3-layer residual GAT over full-scene SLIC Region Adjacency Graph (~38 ms full map!)."""
    def __init__(self, d_in: int, n_cls: int = 10, hidden: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ELU())
        self.gat1 = SparseGATLayer(hidden, hidden, heads=4, dropout=0.25)
        self.gat2 = SparseGATLayer(hidden, hidden, heads=4, dropout=0.25)
        self.gat3 = SparseGATLayer(hidden, hidden, heads=4, dropout=0.25)
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(hidden * 2, hidden // 2),
                                  nn.ELU(), nn.Linear(hidden // 2, n_cls))

    def forward(self, x, src, dst, aff):
        h0 = self.in_proj(x)
        h3 = self.gat3(self.gat2(self.gat1(h0, src, dst, aff), src, dst, aff), src, dst, aff)
        return self.head(torch.cat([h0, h3], dim=1))
