"""Train one memory variant on normal tokens and select it WITHOUT test labels (v2).

v2: inputs standardised with training statistics, memory initialised from training
tokens, all scoring on the GPU when available.

Model selection = pseudo-val AUC: mean over pseudo-anomaly types of
AUC(held-out normal frames vs pseudo-anomalous copies of them).

usage:
  python -m lsm.train --config configs/default.yaml --dataset avenue --variant lsm
"""
import argparse
import json
import os

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

from .memory import build_memory
from .pseudo import make_pseudo, GENERATORS
from .losses import push_pull_loss, token_error, sample_score
from . import data as D


def frames_from(feat_list, max_per_video=None, seed=0):
    rng = np.random.RandomState(seed)
    out = []
    for f in feat_list:
        idx = np.arange(len(f))
        if max_per_video and len(idx) > max_per_video:
            idx = np.sort(rng.choice(idx, max_per_video, replace=False))
        out.append(np.asarray(f[idx], dtype=np.float32))
    return torch.from_numpy(np.concatenate(out))  # (N_frames, L, D)


def _dev(mem):
    return next(mem.parameters()).device


@torch.no_grad()
def frame_scores(mem, x, batch=128, reduce=None):
    """x: (N, L, D) tensor or array (any float dtype); returns (N,) numpy scores."""
    mem.eval()
    dev, s = _dev(mem), []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(np.asarray(x[i:i + batch]) if not torch.is_tensor(x) else x[i:i + batch])
        s.append(sample_score(token_error(mem(xb.to(dev).float())), reduce).cpu())
    return torch.cat(s).numpy()


@torch.no_grad()
def pseudo_val_auc(mem, x_val, seed=0):
    """Mean over pseudo-anomaly types of AUC(normal-val vs that type)."""
    torch.manual_seed(seed)
    s_n, aucs = frame_scores(mem, x_val), []
    for gen in GENERATORS.values():
        xp = torch.cat([gen(x_val[i:i + 256]) for i in range(0, len(x_val), 256)])
        s_p = frame_scores(mem, xp)
        aucs.append(roc_auc_score(np.r_[np.zeros(len(s_n)), np.ones(len(s_p))], np.r_[s_n, s_p]))
    return float(np.mean(aucs))


def token_stats(x_tr, max_tokens=200000, seed=0):
    t = x_tr.reshape(-1, x_tr.size(-1))
    if len(t) > max_tokens:
        t = t[torch.randperm(len(t), generator=torch.Generator().manual_seed(seed))[:max_tokens]]
    return t.mean(0), t.std(0), t


def train_memory(x_tr, x_val, variant, cfg, device="cpu", log=print):
    torch.manual_seed(cfg.get("seed", 0))
    mem = build_memory(variant, x_tr.size(-1), cfg).to(device)
    mu, sd, sample_tokens = token_stats(x_tr, seed=cfg.get("seed", 0))
    mem.set_norm(mu.to(device), sd.to(device))
    mem.init_from(sample_tokens)
    opt = torch.optim.AdamW(mem.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
    use_push = cfg.get("push", variant == "lsm")
    best, best_state = -1, None
    for ep in range(cfg.get("epochs", 20)):
        mem.train()
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(perm), cfg.get("batch", 64)):
            f = x_tr[perm[i:i + cfg.get("batch", 64)]].to(device)
            if use_push:
                loss, st = push_pull_loss(mem, f, make_pseudo(f), margin=cfg.get("margin", 0.5),
                                          w_push=cfg.get("w_push", 0.1), w_tau=cfg.get("w_tau", 0.1))
            else:
                out = mem(f)
                loss = token_error(out).mean()
                st = {"rec": loss.item(), "eff_k_norm": out["eff_k"].mean().item()}
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = pseudo_val_auc(mem, x_val)
        log(json.dumps({"epoch": ep, "pseudo_val_auc": round(auc, 4), **{k: round(v, 4) for k, v in st.items()}}))
        if auc > best:
            best, best_state = auc, {k: v.detach().clone() for k, v in mem.state_dict().items()}
    mem.load_state_dict(best_state)
    return mem, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", default="lsm", choices=["dense", "topk", "sparsemax_fixed", "lsm"])
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    mcfg = {**cfg["memory"], **cfg["memory"].get(a.variant, {})}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scene_of = D.DATASETS[a.dataset]
    vids = D.videos(cfg["root"], a.dataset, "training")
    tr_v, val_v = D.split_normal_val(vids, cfg.get("val_frac", 0.1), cfg.get("seed", 0))
    load = lambda vs: [D.load_features(cfg["root"], a.dataset, cfg["backbone"], "training", v) for v in vs]
    x_tr = frames_from(load(tr_v), cfg.get("max_frames_per_video", 300))
    x_val = frames_from(load(val_v), cfg.get("max_frames_per_video", 300))
    mem, auc = train_memory(x_tr, x_val, a.variant, mcfg, dev)
    stats = {}
    for v in val_v + tr_v[: cfg.get("stats_videos", 50)]:
        stats.setdefault(scene_of(v), []).append(frame_scores(mem, frames_from(load([v]))))
    stats = {k: (float(np.concatenate(s).mean()), float(np.concatenate(s).std())) for k, s in stats.items()}
    od = os.path.join(a.out, a.dataset, a.variant)
    os.makedirs(od, exist_ok=True)
    torch.save({"state": mem.state_dict(), "cfg": mcfg, "dim": x_tr.size(-1)}, os.path.join(od, "mem.pt"))
    json.dump({"pseudo_val_auc": auc, "train_stats": stats}, open(os.path.join(od, "train.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
