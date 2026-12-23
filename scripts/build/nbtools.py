"""Helpers to build self-contained Kaggle notebooks (repo modules embedded with %%writefile)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["lsm/__init__.py", "lsm/sparsemax.py", "lsm/memory.py", "lsm/pseudo.py", "lsm/losses.py",
           "lsm/metrics.py", "lsm/data.py", "lsm/train.py", "lsm/evaluate.py",
           "stivad/__init__.py", "stivad/data.py", "stivad/stats.py", "stivad/report.py", "stivad/visual.py",
           "stivad/vlm.py", "stivad/sti.py", "stivad/defence.py", "stivad/attack.py"]


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})

    def code(self, s):
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n")})

    def modules(self):
        self.md("### Write the study code (same files as the repository)")
        for rel in MODULES:
            body = open(os.path.join(ROOT, rel)).read()
            self.code(f"%%writefile {rel}\n" + (body if body.strip() else "# package\n"))

    def save(self, name):
        nb = {"cells": self.cells,
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        for c in nb["cells"]:
            lines = [l + "\n" for l in c["source"].split("\n")]
            lines[-1] = lines[-1].rstrip("\n")
            c["source"] = lines
        path = os.path.join(ROOT, "notebooks", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(nb, open(path, "w"), indent=1)
        print("written", path, len(self.cells), "cells")


SETUP = """
# 1. Setup
import os, sys, json, time, math, gc, glob, shutil, warnings
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
!pip -q install easyocr bitsandbytes 2>/dev/null | tail -1
WORK = '/kaggle/working' if os.path.exists('/kaggle/working') else os.getcwd()
INPUT = '/kaggle/input'
os.makedirs(f'{WORK}/code/lsm', exist_ok=True); os.makedirs(f'{WORK}/code/stivad', exist_ok=True)
os.chdir(f'{WORK}/code'); sys.path.insert(0, f'{WORK}/code')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '')
warnings.filterwarnings('ignore', category=UserWarning)
"""

CACHE = """
# Resume support: if a previous run's output is attached (Add Data -> your notebook output), reuse its cache
CACHE = f'{WORK}/cache/{TAG}'
os.makedirs(CACHE, exist_ok=True)
for prev in sum((glob.glob(f'{INPUT}/' + '*/' * d + f'cache/{TAG}') for d in range(1, 6)), []):
    for f in glob.glob(f'{prev}/*'):
        if not os.path.exists(f'{CACHE}/{os.path.basename(f)}'):
            shutil.copy(f, CACHE); print('reusing', os.path.basename(f))
"""
