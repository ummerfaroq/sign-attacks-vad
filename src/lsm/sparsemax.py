"""Sparsemax (Martins & Astudillo, 2016): a softmax alternative that returns exact zeros.

Dividing the logits by a temperature tau before sparsemax controls how many
memory items receive non-zero weight: small tau -> few items (sparse),
large tau -> many items (dense). LSM learns tau per sample, so the number of
prototypes used for reconstruction ("k") is no longer a fixed hyperparameter.
"""
import torch


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    z = z - z.max(dim=dim, keepdim=True).values  # numerical stability
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    n = z.size(dim)
    shape = [1] * z.dim()
    shape[dim] = n
    rng = torch.arange(1, n + 1, device=z.device, dtype=z.dtype).view(shape)
    cumsum = z_sorted.cumsum(dim)
    support = (1 + rng * z_sorted) > cumsum
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (torch.gather(cumsum, dim, k - 1) - 1) / k.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)
