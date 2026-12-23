"""Extract frozen patch-token features for every frame and cache them as (T, L, D) float16.

A frozen, public backbone (CLIP ViT-B/16 by default) keeps the comparison fair:
every memory variant and the re-implemented baselines see identical inputs.
SCVLM used CogVLM-17B patch tokens; pass --backbone to try a larger VLM encoder,
but report the main table with one backbone for all methods.

usage:
  python -m lsm.features --root DATA --dataset shanghaitech --split training --pool 2
"""
import argparse
import os
import glob

import numpy as np
import torch
from PIL import Image


def load_backbone(name, device):
    from transformers import CLIPVisionModel, CLIPImageProcessor
    model = CLIPVisionModel.from_pretrained(name).to(device).eval().half()
    proc = CLIPImageProcessor.from_pretrained(name)
    return model, proc


@torch.no_grad()
def extract_video(frame_paths, model, proc, device, pool=2, batch=64):
    feats = []
    for i in range(0, len(frame_paths), batch):
        ims = [Image.open(p).convert("RGB") for p in frame_paths[i:i + batch]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(device).half()
        tok = model(pixel_values=x).last_hidden_state[:, 1:]  # drop CLS -> (B, HW, D)
        B, L, D = tok.shape
        h = int(L ** 0.5)
        if pool > 1:  # 14x14 -> 7x7 keeps memory training cheap
            tok = tok.transpose(1, 2).reshape(B, D, h, h)
            tok = torch.nn.functional.avg_pool2d(tok, pool).flatten(2).transpose(1, 2)
        feats.append(tok.float().cpu().numpy().astype(np.float16))
    return np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", choices=["training", "testing"], required=True)
    ap.add_argument("--backbone", default="openai/clip-vit-base-patch16")
    ap.add_argument("--pool", type=int, default=2)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, proc = load_backbone(a.backbone, dev)
    tag = a.backbone.split("/")[-1]
    out_dir = os.path.join(a.root, a.dataset, "features", tag, a.split)
    os.makedirs(out_dir, exist_ok=True)
    for vdir in sorted(glob.glob(os.path.join(a.root, a.dataset, a.split, "frames", "*"))):
        out = os.path.join(out_dir, os.path.basename(vdir) + ".npy")
        if os.path.exists(out):
            continue
        frames = sorted(glob.glob(os.path.join(vdir, "*.jpg")) + glob.glob(os.path.join(vdir, "*.png")))
        np.save(out, extract_video(frames, model, proc, dev, pool=a.pool))
        print("saved", out)


if __name__ == "__main__":
    main()
