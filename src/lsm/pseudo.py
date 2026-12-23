"""Feature-space pseudo-anomalies, built from normal data only.

They stand in for real anomalies in two places:
  1. the push term of the training loss (reconstruction level is learned, not hand-set);
  2. leak-free model selection: hyperparameters are chosen by AUC(normal-val vs pseudo-val),
     never by test-set AUC (the protocol gap shared by SCVLM, VCC, SCLBP and RVT).

f: (B, L, D) tokens. For patch features L = H*W of a frame; set grid=(H, W) for local types.
"""
import torch


def foreign_swap(f, frac=0.15, bank=None):
    """Replace a random block of tokens with tokens from other clips / scenes (novel appearance)."""
    B, L, D = f.shape
    out = f.clone()
    n = max(1, int(frac * L))
    src = bank if bank is not None else f[torch.randperm(B)]
    for b in range(B):
        idx = torch.randperm(L)[:n]
        j = torch.randint(0, src.size(0), (1,)).item()
        out[b, idx] = src[j, torch.randint(0, src.size(1), (n,))]
    return out


def local_distort(f, frac=0.15, strength=1.0):
    """Push a random subset of tokens off the normal manifold (an SRD-like regional distortion)."""
    B, L, D = f.shape
    out = f.clone()
    n = max(1, int(frac * L))
    scale = f.std(dim=(0, 1), keepdim=True).squeeze(0)
    for b in range(B):
        idx = torch.randperm(L)[:n]
        out[b, idx] = out[b, idx] + strength * scale * torch.randn(n, D, device=f.device)
    return out


def extrapolate(f, alpha=1.5):
    """Move tokens along the direction away from the batch mean (exaggerated, rarer variation)."""
    mu = f.mean(dim=(0, 1), keepdim=True)
    return mu + alpha * (f - mu)


def blend(f, frac=0.25):
    """Superimpose tokens of two different normal clips (a novel COMBINATION of normal parts,
    the case that dense / large-k memories reconstruct too well)."""
    B, L, D = f.shape
    out = f.clone()
    n = max(1, int(frac * L))
    other = f[torch.randperm(B)]
    for b in range(B):
        idx = torch.randperm(L)[:n]
        out[b, idx] = f[b, idx] + other[b, torch.randperm(L)[:n]]
    return out


def temporal_shuffle(seq):
    """For track-window / clip tokens ordered in time: break temporal order (motion anomalies)."""
    return seq[:, torch.randperm(seq.size(1))]


GENERATORS = {"swap": foreign_swap, "distort": local_distort, "extrap": extrapolate, "blend": blend}


def make_pseudo(f, kinds=("swap", "distort", "extrap", "blend")):
    k = kinds[torch.randint(0, len(kinds), (1,)).item()]
    return GENERATORS[k](f)
