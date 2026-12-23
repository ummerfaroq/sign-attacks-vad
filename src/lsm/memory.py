"""Memory modules compared in this study (v2).

All variants share one interface and, since v2, the same two fixes:
  * inputs are standardised per feature dimension with TRAINING statistics (set_norm) -
    raw CLIP tokens have a few huge dimensions that otherwise dominate the error;
  * memory items start as real (standardised) training tokens (init_from), not tiny noise.
Reconstruction error is always measured in the standardised space (out["target"]).

  DenseMemory         cosine addressing + softmax                 (MemAE / MNAD style)
  TopKMemory          learned Q/K/V addressing + fixed top-k       (SCMB in SCVLM, TIFS 2026)
  LearnedSparseMemory learned Q/K/V addressing + sparsemax with a per-token temperature
                      tau predicted from how FAMILIAR the token is to the memory (ours, LSM)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparsemax import sparsemax


class _Base(nn.Module):
    def __init__(self, dim: int, n_items: int):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(n_items, dim) * 0.02)
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))

    def set_norm(self, mu, sd):
        self.mu.copy_(torch.as_tensor(mu, dtype=self.mu.dtype))
        self.sd.copy_(torch.as_tensor(sd, dtype=self.sd.dtype).clamp(min=1e-3))

    @torch.no_grad()
    def init_from(self, tokens):
        """tokens: (M, D) raw training tokens; memory <- a random subset, standardised."""
        idx = torch.randperm(tokens.size(0))[: self.memory.size(0)]
        self.memory.copy_(self.prep(tokens[idx].to(self.memory.device)))

    def prep(self, f):
        return (f - self.mu) / self.sd

    @staticmethod
    def _pack(recon, w, target):
        return {"recon": recon, "weights": w, "target": target, "eff_k": (w > 0).float().sum(-1)}


class DenseMemory(_Base):
    """Cosine similarity, dense softmax (Gong et al., ICCV 2019)."""

    def __init__(self, dim, n_items, temperature: float = 0.1):
        super().__init__(dim, n_items)
        self.t = temperature

    def forward(self, f):
        f = self.prep(f)
        s = F.normalize(f, dim=-1) @ F.normalize(self.memory, dim=-1).t()
        w = torch.softmax(s / self.t, dim=-1)
        return self._pack(w @ self.memory, w, f)


class _QKV(_Base):
    def __init__(self, dim, n_items, proj_dim: int = 256):
        super().__init__(dim, n_items)
        self.q = nn.Linear(dim, proj_dim)
        self.k = nn.Linear(dim, proj_dim)
        self.v = nn.Linear(dim, dim)
        with torch.no_grad():  # start V as identity so data-initialised items reconstruct from step 0
            self.v.weight.copy_(torch.eye(dim))
            self.v.bias.zero_()

    def scores(self, f):
        return F.normalize(self.q(f), dim=-1) @ F.normalize(self.k(self.memory), dim=-1).t()


class TopKMemory(_QKV):
    """SCMB re-implementation: Eq. (4)-(6) of Chen et al., TIFS 2026 (fixed k, L2-renormalised)."""

    def __init__(self, dim, n_items, k: int = 20, proj_dim: int = 256, temperature: float = 0.1):
        super().__init__(dim, n_items, proj_dim)
        self.topk, self.t = k, temperature

    def forward(self, f):
        f = self.prep(f)
        a = torch.softmax(self.scores(f) / self.t, dim=-1)
        vals, idx = a.topk(min(self.topk, a.size(-1)), dim=-1)
        w = torch.zeros_like(a).scatter(-1, idx, vals)
        w = w / (w.norm(dim=-1, keepdim=True) + 1e-8)  # renormalisation as written in Eq. (4)
        return self._pack(w @ self.v(self.memory), w, f)


def familiarity_stats(s):
    """s: (B, L, N) similarities -> (B, L, 5) signals of how familiar each token is."""
    top2 = s.topk(2, dim=-1).values
    p = torch.softmax(s / 0.1, dim=-1)
    ent = -(p * (p + 1e-9).log()).sum(-1, keepdim=True) / torch.log(torch.tensor(float(s.size(-1))))
    return torch.cat([top2[..., :1], top2[..., :1] - top2[..., 1:], s.mean(-1, keepdim=True),
                      s.std(-1, keepdim=True), ent], dim=-1)


class LearnedSparseMemory(_QKV):
    """LSM (ours). tau(x) is predicted from the token's familiarity signals (top-1 similarity,
    top-1/top-2 gap, mean/std of similarities, addressing entropy) and their clip average;
    sparsemax then decides how many items take part. The push-pull loss (losses.py) trains
    tau to shrink on unfamiliar tokens, so anomalies are rebuilt from few items -> larger error."""

    def __init__(self, dim, n_items, proj_dim: int = 256, tau_min: float = 0.01, tau_max: float = 2.0,
                 fixed_tau: float = None):
        super().__init__(dim, n_items, proj_dim)
        self.tau_min, self.tau_max, self.fixed_tau = tau_min, tau_max, fixed_tau
        self.tau_net = nn.Sequential(nn.Linear(10, 64), nn.GELU(), nn.Linear(64, 1))

    def tau(self, s):
        if self.fixed_tau is not None:  # ablation / baseline: sparsemax with one global temperature
            return torch.full(s.shape[:-1] + (1,), self.fixed_tau, device=s.device)
        st = familiarity_stats(s.detach())
        ctx = st.mean(dim=1, keepdim=True).expand_as(st)
        g = torch.sigmoid(self.tau_net(torch.cat([st, ctx], dim=-1)))
        return torch.exp(torch.log(torch.tensor(self.tau_min)) +
                         g * (torch.log(torch.tensor(self.tau_max)) - torch.log(torch.tensor(self.tau_min))))

    def forward(self, f):
        f = self.prep(f)
        s = self.scores(f)
        tau = self.tau(s)
        w = sparsemax(s / tau, dim=-1)
        out = self._pack(w @ self.v(self.memory), w, f)
        out["tau"] = tau.squeeze(-1)
        return out


def build_memory(name: str, dim: int, cfg: dict) -> nn.Module:
    n = cfg.get("n_items", 500)
    if name == "dense":
        return DenseMemory(dim, n, temperature=cfg.get("temperature", 0.1))
    if name == "topk":
        return TopKMemory(dim, n, k=cfg.get("k", 20), proj_dim=cfg.get("proj_dim", 256))
    if name == "sparsemax_fixed":
        return LearnedSparseMemory(dim, n, proj_dim=cfg.get("proj_dim", 256), fixed_tau=cfg.get("fixed_tau", 0.3))
    if name == "lsm":
        return LearnedSparseMemory(dim, n, proj_dim=cfg.get("proj_dim", 256),
                                   tau_min=cfg.get("tau_min", 0.01), tau_max=cfg.get("tau_max", 2.0))
    raise ValueError(name)
