"""Dataset layout, scene ids and cached features.

Expected layout (one folder per dataset, after running scripts/prepare_*.md steps):

  <root>/<dataset>/training/frames/<video>/000000.jpg ...
  <root>/<dataset>/testing/frames/<video>/000000.jpg ...
  <root>/<dataset>/testing/labels/<video>.npy     # 0/1 per frame (ShanghaiTech ships these as test_frame_mask)
  <root>/<dataset>/features/<backbone>/{training,testing}/<video>.npy   # (T, L, D), written by features.py

Scene ids matter because normalisation and memories are per scene in multi-scene data.
"""
import os
import glob
import numpy as np

DATASETS = {
    # name: function video_name -> scene id
    "ped2": lambda v: "ped2",
    "avenue": lambda v: "avenue",
    "shanghaitech": lambda v: v.split("_")[0],        # e.g. 01_0014 -> scene 01
    "ubnormal": lambda v: v.split("_")[0] if "_" in v else v,  # adapt to your UBnormal naming
    "nwpu": lambda v: v.split("_")[0] if "_" in v else v,      # NWPU Campus: D###_... -> scene
    "complexvad": lambda v: "complexvad",
    "streetscene": lambda v: "streetscene",
}


def videos(root, dataset, split):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, dataset, split, "frames", "*")))


def load_features(root, dataset, backbone, split, video):
    return np.load(os.path.join(root, dataset, "features", backbone, split, video + ".npy"), mmap_mode="r")


def load_labels(root, dataset, video):
    return np.load(os.path.join(root, dataset, "testing", "labels", video + ".npy")).astype(int)


def split_normal_val(video_list, frac=0.1, seed=0):
    """Hold out whole NORMAL training videos for leak-free model selection."""
    rng = np.random.RandomState(seed)
    v = list(video_list)
    rng.shuffle(v)
    n = max(1, int(round(frac * len(v))))
    return v[n:], v[:n]
