"""Score test videos with a trained memory and report AUC under both protocols.

usage:
  python -m lsm.evaluate --config configs/default.yaml --dataset shanghaitech --variant lsm
"""
import argparse
import json
import os

import numpy as np
import torch
import yaml

from .memory import build_memory
from .train import frame_scores
from . import data as D
from . import metrics as M


def evaluate(mem, test_feats, labels, scene_of, train_stats, smooth_w=8):
    raw = {v: frame_scores(mem, f) for v, f in test_feats.items()}
    eff_k = {}
    dev = next(mem.parameters()).device
    with torch.no_grad():
        for v, f in list(test_feats.items())[:20]:
            eff_k[v] = float(mem(torch.as_tensor(np.asarray(f[:64], dtype=np.float32)).to(dev))["eff_k"].mean())
    smap = {v: scene_of(v) for v in raw}
    off = {v: M.smooth(s, 3) for v, s in M.normalise_offline(raw, smap).items()}
    onl = {v: M.causal_smooth(s, smooth_w) for v, s in M.normalise_online(raw, smap, train_stats).items()}
    return {
        "micro_auc_offline": M.micro_auc(off, labels), "macro_auc_offline": M.macro_auc(off, labels),
        "micro_auc_online": M.micro_auc(onl, labels), "macro_auc_online": M.macro_auc(onl, labels),
        "mean_eff_k": float(np.mean(list(eff_k.values()))),
    }, onl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", default="lsm")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    od = os.path.join(a.out, a.dataset, a.variant)
    ck = torch.load(os.path.join(od, "mem.pt"))
    mem = build_memory(a.variant, ck["dim"], ck["cfg"])
    mem.load_state_dict(ck["state"])
    tstats = json.load(open(os.path.join(od, "train.json")))["train_stats"]
    vids = D.videos(cfg["root"], a.dataset, "testing")
    feats = {v: D.load_features(cfg["root"], a.dataset, cfg["backbone"], "testing", v) for v in vids}
    labels = {v: D.load_labels(cfg["root"], a.dataset, v) for v in vids}
    res, scores = evaluate(mem, feats, labels, D.DATASETS[a.dataset], tstats, cfg.get("smooth_w", 8))
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(od, "test.json"), "w"), indent=1)
    np.savez(os.path.join(od, "scores.npz"), **scores)


if __name__ == "__main__":
    main()
