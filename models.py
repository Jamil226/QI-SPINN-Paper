"""QI-SPINN v2 architectures for Experiment 2 (completely isolated from Experiment 1).

Upgrades over v1:
1. CayleySpectralUnitary: exact Cayley eigenbasis Q = (I + iK)^{-1}(I - iK) avoiding matrix_exp,
   with log-spaced multi-scale spectral initialization matching/exceeding Fourier bandwidth.
2. UnitaryResidualMLP (Track 1): norm-preserving Cayley-orthogonal linear residual blocks
   inside the trunk (genuine architectural expressivity beyond input Fourier layers).
3. PiecewiseDirectPINN_v2 (SMIB switching): 3-segment domain decomposition across fault
   application/clearing boundaries with C^0 continuity penalties.
4. StructuredVectorField_v2 (Track 2): gated residual state map [x, alpha * U(tau(x)) psi]
   plus periodic unitary/Fourier time features for driven forcing B_theta(t, x) u(t).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
IMPL = ROOT / "new-paper-implementation"
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))

from src.models.features import make_features  # noqa: E402
from src.models.integrated import HNNVectorField  # noqa: E402
from src.models.pinn import DirectPINN, MLP, count_params  # noqa: E402
from src.physics.operators import psd, skew, structured_field  # noqa: E402
from src.quantum.encoding import AmplitudePhaseEncoder, complex_to_real  # noqa: E402
from src.quantum.unitary import HermitianGenerator, realify  # noqa: E402


class CayleySpectralUnitary(nn.Module):
    """Fast exact unitary U(tau) = Q diag(exp(-i lam tau)) Q^H via Cayley eigenbasis Q."""

    def __init__(self, n: int, dtype: torch.dtype = torch.float64,
                 lam_min: float = 0.5, lam_max: float = 22.0,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.n = n
        # Log-spaced multi-scale frequencies spanning slow envelopes through fast harmonics
        grid = torch.logspace(math.log10(lam_min), math.log10(lam_max), n, dtype=dtype)
        signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=dtype)
        self.lam = nn.Parameter(grid * signs)
        self.K = HermitianGenerator(n, 0.35, dtype, generator)
        self._cached_Q = None

    def train(self, mode: bool = True):
        self._cached_Q = None
        return super().train(mode)

    def eigvecs(self) -> torch.Tensor:
        if not self.training and self._cached_Q is not None:
            return self._cached_Q
        K = self.K()
        eye = torch.eye(self.n, dtype=K.dtype, device=K.device)
        A = 1j * K
        Q = torch.linalg.solve(eye + A, eye - A)
        if not self.training:
            self._cached_Q = Q.detach()
        return Q

    def forward(self, psi: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        Q = self.eigvecs()
        c = psi @ Q.conj()
        phase = torch.polar(torch.ones_like(tau * self.lam), -tau * self.lam)
        return (c * phase) @ Q.transpose(-1, -2)


class MultiScaleQIFeatures(nn.Module):
    """Track 1 & Track 2 upgraded quantum-inspired feature map.

    - Track 1 (in_dim == 1): stationary initial complex state psi_0 evolved by multi-scale
      CayleySpectralUnitary U(z) without distorting softplus(amp(z)) curvature.
    - Track 2 (in_dim >= 2): gated residual combination [x, alpha * realify(U(tau(x)) psi(x))]
      so constant operators (J, R) pass directly while nonlinear terms use state-dependent U.
    """

    def __init__(self, in_dim: int = 1, n_quantum: int = 8, include_input: bool = True,
                 lam_min: float = 0.5, lam_max: float = 22.0, residual_gate: float = 0.5,
                 dtype: torch.dtype = torch.float64, **_):
        super().__init__()
        self.in_dim = in_dim
        self.n = n_quantum
        self.include_input = include_input
        self.U = CayleySpectralUnitary(n_quantum, dtype=dtype, lam_min=lam_min, lam_max=lam_max)
        if in_dim == 1:
            # Stationary learnable initial complex state (unit-normalized)
            self.psi0_re = nn.Parameter(torch.ones(n_quantum, dtype=dtype) / math.sqrt(2 * n_quantum))
            self.psi0_im = nn.Parameter(torch.zeros(n_quantum, dtype=dtype))
            self.enc = None
            self.tau_proj = None
            self.alpha = None
            self.out_dim = 2 * n_quantum + (1 if include_input else 0)
        else:
            self.enc = AmplitudePhaseEncoder(in_dim, n_quantum, normalize=True, phase_init_scale=1.5, dtype=dtype)
            self.tau_proj = nn.Linear(in_dim, 1, dtype=dtype)
            self.alpha = nn.Parameter(torch.tensor(residual_gate, dtype=dtype))
            self.out_dim = 2 * n_quantum + 1 + (in_dim if include_input else 0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.in_dim == 1:
            psi0 = torch.complex(self.psi0_re, self.psi0_im)
            psi0 = psi0 / torch.linalg.vector_norm(psi0).clamp_min(1e-12)
            psi = self.U(psi0.view(*([1] * (z.ndim - 1)), -1).expand(*z.shape[:-1], -1), z[..., :1])
            feats = [complex_to_real(psi)]
        else:
            psi, mag = self.enc(z)
            tau = self.tau_proj(z)
            psi = self.U(psi, tau)
            feats = [self.alpha * complex_to_real(psi), self.alpha * torch.log(mag)]
        return torch.cat(([z] if self.include_input else []) + feats, -1)


class CayleyOrthogonalResidualBlock(nn.Module):
    """Residual block with Cayley-orthogonal linear mixing for 1-Lipschitz gradient stability."""

    def __init__(self, width: int, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.width = width
        # Real skew-symmetric generator S = A - A^T -> orthogonal Q = (I + S)^{-1}(I - S)
        self.A = nn.Parameter(0.05 * torch.randn(width, width, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(width, dtype=dtype))
        self.gate = nn.Parameter(torch.tensor(0.5, dtype=dtype))
        self._cached_Q = None

    def train(self, mode: bool = True):
        self._cached_Q = None
        return super().train(mode)

    def orthogonal_matrix(self) -> torch.Tensor:
        if not self.training and self._cached_Q is not None:
            return self._cached_Q
        S = self.A - self.A.T
        eye = torch.eye(self.width, dtype=S.dtype, device=S.device)
        Q = torch.linalg.solve(eye + S, eye - S)
        if not self.training:
            self._cached_Q = Q.detach()
        return Q

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        Q = self.orthogonal_matrix()
        return h + self.gate * torch.tanh(h @ Q.T + self.bias)


class UnitaryTrunkMLP(nn.Module):
    """MLP mixing standard projection with Cayley-orthogonal residual hidden blocks."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 64, depth: int = 4,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        self.inp = nn.Linear(in_dim, width, dtype=dtype)
        nn.init.xavier_normal_(self.inp.weight)
        nn.init.zeros_(self.inp.bias)
        self.blocks = nn.ModuleList([CayleyOrthogonalResidualBlock(width, dtype=dtype) for _ in range(max(1, depth - 1))])
        self.out = nn.Linear(width, out_dim, dtype=dtype)
        nn.init.xavier_normal_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.inp(x))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


class DirectPINN_v2(nn.Module):
    """Track 1 QI-SPINN v2: MultiScaleQIFeatures + UnitaryTrunkMLP."""

    def __init__(self, out_dim: int, t_range, feature_kw=None, width: int = 56, depth: int = 4,
                 dtype: torch.dtype = torch.float64, positive_output: bool = False):
        super().__init__()
        self.t0, self.t1 = float(t_range[0]), float(t_range[1])
        self.features = MultiScaleQIFeatures(1, dtype=dtype, **(feature_kw or {}))
        self.trunk = UnitaryTrunkMLP(self.features.out_dim, out_dim, width=width, depth=depth, dtype=dtype)
        self.positive_output = bool(positive_output)

    def scale(self, t: torch.Tensor) -> torch.Tensor:
        return 2.0 * (t - self.t0) / (self.t1 - self.t0) - 1.0

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        y = self.trunk(self.features(self.scale(t)))
        if self.positive_output:
            return torch.exp(torch.clamp(y, -15.0, 15.0))
        return y


class PiecewiseDirectPINN_v2(nn.Module):
    """3-segment piecewise-smooth DirectPINN_v2 for fault-switching trajectories."""

    def __init__(self, out_dim: int, switch_times: list[float], t_range, feature_kw=None,
                 width: int = 32, depth: int = 3, dtype: torch.dtype = torch.float64):
        super().__init__()
        bounds = [float(t_range[0])] + [float(s) for s in switch_times] + [float(t_range[1])]
        self.bounds = bounds
        self.segments = nn.ModuleList([
            DirectPINN_v2(out_dim, (bounds[i], bounds[i + 1]), feature_kw=feature_kw,
                          width=width, depth=depth, dtype=dtype)
            for i in range(len(bounds) - 1)
        ])

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        out = torch.empty((t.shape[0], self.segments[0].trunk.out.out_features), dtype=t.dtype, device=t.device)
        t_flat = t.reshape(-1)
        for i, seg in enumerate(self.segments):
            lo, hi = self.bounds[i], self.bounds[i + 1]
            if i == 0:
                m = t_flat <= hi + 1e-12
            elif i == len(self.segments) - 1:
                m = t_flat > lo + 1e-12
            else:
                m = (t_flat > lo + 1e-12) & (t_flat <= hi + 1e-12)
            if m.any():
                out[m] = seg(t[m])
        return out


class StructuredVectorField_v2(nn.Module):
    """Track 2 QI-SPINN v2: gated residual Cayley-unitary operators + periodic time forcing."""

    def __init__(self, dim: int, feature_kw: dict | None = None, width: int = 44, depth: int = 3,
                 learn_energy: bool = False, dissipative: bool = True, split_dissipation: bool = False,
                 driven: bool = False, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.dim = dim
        self.learn_energy = learn_energy
        self.dissipative = dissipative
        self.split_dissipation = split_dissipation
        self.driven = driven

        self.features = MultiScaleQIFeatures(dim, dtype=dtype, **(feature_kw or {}))
        fdim = self.features.out_dim
        out_dim = dim * dim
        if dissipative:
            out_dim += dim * dim
        if split_dissipation:
            out_dim += dim * dim
        self.op_net = MLP(fdim, out_dim, width=width, depth=depth, dtype=dtype)
        if learn_energy:
            self.E_net = MLP(fdim, 1, width=max(16, width // 2), depth=max(2, depth - 1), dtype=dtype)
            self.E_net.net[-1].bias = None
        if driven:
            # Periodic multi-frequency unitary time encoding for bounded extrapolation of u(t)
            self.time_features = MultiScaleQIFeatures(1, n_quantum=6, include_input=False,
                                                      lam_min=0.4, lam_max=6.0, dtype=dtype)
            self.drive_net = MLP(self.time_features.out_dim + fdim, dim, width=max(16, width // 2), depth=2, dtype=dtype)
        if dim % 2 == 0:
            self.H_skew = HermitianGenerator(dim // 2, init_scale=0.15, dtype=dtype)
        else:
            self.H_skew = None
        self._cached_J_skew = None

    def train(self, mode: bool = True):
        self._cached_J_skew = None
        return super().train(mode)

    def energy_and_grad(self, x: torch.Tensor):
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True) if not x.requires_grad else x
            E = self.E_net(self.features(xr)).squeeze(-1)
            (gE,) = torch.autograd.grad(E.sum(), xr, create_graph=self.training)
        return E, gE

    def operators(self, t: torch.Tensor, x: torch.Tensor):
        bs = x.shape[:-1]
        d = self.dim
        feat = self.features(x)
        raw = self.op_net(feat)
        off = 0
        A = raw[..., off:off + d * d].reshape(*bs, d, d)
        off += d * d
        J = skew(A)
        if self.H_skew is not None:
            if not self.training and self._cached_J_skew is not None:
                J_sk = self._cached_J_skew
            else:
                J_sk = realify(-1j * self.H_skew())
                if not self.training:
                    self._cached_J_skew = J_sk.detach()
            J = J + J_sk
        if self.dissipative:
            Ld = raw[..., off:off + d * d].reshape(*bs, d, d)
            off += d * d
            R = psd(Ld)
            if self.split_dissipation:
                La = raw[..., off:off + d * d].reshape(*bs, d, d)
                R = R - psd(La)
        else:
            R = torch.zeros_like(J)
        Bu = None
        if self.driven:
            if torch.is_tensor(t):
                tv = (t.unsqueeze(-1) if t.shape == bs else t).expand(*bs, 1)
            else:
                tv = torch.full((*bs, 1), float(t), dtype=x.dtype, device=x.device)
            tf = self.time_features(tv.reshape(-1, 1)).reshape(*bs, -1)
            Bu = self.drive_net(torch.cat([tf, feat], dim=-1))
        return J, R, Bu

    def forward(self, t: torch.Tensor, x: torch.Tensor, grad_E: torch.Tensor | None = None) -> torch.Tensor:
        J, R, Bu = self.operators(t, x)
        if grad_E is None:
            _, grad_E = self.energy_and_grad(x)
        return structured_field(J, R, grad_E, Bu)


def width_for_v2_track1(target: int, out_dim: int, t_range, feature_kw=None, depth: int = 4,
                        switch_times=None, lo: int = 8, hi: int = 256):
    best = None
    for w in range(lo, hi + 1):
        if switch_times:
            m = PiecewiseDirectPINN_v2(out_dim, switch_times, t_range, feature_kw=feature_kw, width=w, depth=depth)
        else:
            m = DirectPINN_v2(out_dim, t_range, feature_kw=feature_kw, width=w, depth=depth)
        n = count_params(m)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
        if n >= target:
            break
    return best


def width_for_v2_track2(target: int, dim: int, feature_kw=None, depth: int = 3,
                        learn_energy: bool = False, dissipative: bool = True,
                        split_dissipation: bool = False, driven: bool = False,
                        lo: int = 8, hi: int = 256):
    best = None
    for w in range(lo, hi + 1):
        m = StructuredVectorField_v2(dim, feature_kw=feature_kw, width=w, depth=depth,
                                     learn_energy=learn_energy, dissipative=dissipative,
                                     split_dissipation=split_dissipation, driven=driven)
        n = count_params(m)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
        if n >= target:
            break
    return best
