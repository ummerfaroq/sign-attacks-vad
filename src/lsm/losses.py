"""Push-pull objective that learns the reconstruction level (v2).

pull : reconstruct normal tokens well                          L_rec = ||t - t_hat||^2
push : rebuild pseudo-anomalies at least `margin` worse          L_gap = relu(m*e_n + e_n - e_p)
tau  : the least familiar token of a pseudo-anomaly must get a   L_tau = relu(log tau_p - log tau_n + delta)
       smaller temperature (fewer items) than that of a normal clip  (LSM only)
reg  : keep weights from collapsing onto a few items (entropy of mean usage)

t is the standardised token (out["target"]).
"""
import torch


def token_error(out):
    return ((out["target"] - out["recon"]) ** 2).mean(-1)  # (B, L)


DEFAULT_REDUCE = "max"   # frame score from token errors: "max", "mean" or "topQ" (mean of the Q largest)


def sample_score(err, reduce=None):
    reduce = reduce or DEFAULT_REDUCE
    if reduce == "max":
        return err.max(-1).values
    if reduce.startswith("top"):
        q = min(int(reduce[3:]), err.size(-1))
        return err.topk(q, dim=-1).values.mean(-1)
    return err.mean(-1)


def push_pull_loss(mem, f, f_pseudo, margin=0.5, w_push=0.1, w_tau=0.1, tau_delta=0.5, w_ent=0.01,
                   reduce=None):
    out_n, out_p = mem(f), mem(f_pseudo)
    e_n, e_p = token_error(out_n), token_error(out_p)
    l_rec = e_n.mean()
    s_n, s_p = sample_score(e_n, reduce), sample_score(e_p, reduce)
    l_gap = torch.relu(margin * s_n.detach().mean() + s_n - s_p).mean()
    loss = l_rec + w_push * l_gap
    stats = {"rec": l_rec.item(), "gap": l_gap.item()}
    if "tau" in out_n and w_tau > 0:
        lt_n = out_n["tau"].log().min(-1).values
        lt_p = out_p["tau"].log().min(-1).values
        l_tau = torch.relu(lt_p - lt_n + tau_delta).mean()
        loss = loss + w_tau * l_tau
        stats["tau"] = l_tau.item()
    usage = out_n["weights"].mean(dim=(0, 1)) + 1e-8
    loss = loss + w_ent * (usage * usage.log()).sum()
    stats.update(eff_k_norm=out_n["eff_k"].mean().item(), eff_k_pseudo=out_p["eff_k"].mean().item())
    return loss, stats
