# sign-attacks-vad

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578178.svg)](https://doi.org/10.5281/zenodo.25578178)

Code, notebooks and result files for the paper

> **Physical Sign Attacks on Vision–Language Video Anomaly Detection: Attribution and Text-Blind Grounded Defences**
> Ummer Farooq, University of Science and Technology of China.

Hybrid video anomaly detectors combine a visual normality memory with a vision–language branch: a VLM captions each frame and an LLM scores the caption against rules of allowed behaviour. Any text the camera sees therefore becomes input to an LLM. This repository contains the target detector, the sign renderer and attacks, the attribution protocol, the text-blind grounded defences and the statistics. It also contains the Kaggle notebooks that produce every number, table and figure in the paper.

## Contents

| Folder | What it holds |
|---|---|
| `src/stivad/` | Detector, sign rendering (`sti.py`), defences D1–D3 (`defence.py`, `visual.py`), attacks and metrics (`attack.py`), optimising attacker (`optattack.py`), VLM/LLM wrappers with the corrected `Score:` parser (`vlm.py`), re-scoring (`rescore.py`), statistics, and qualitative figures |
| `src/lsm/` | Normality memories (dense, top-k, sparsemax, learned-sparsity memory), training and evaluation |
| `notebooks/` | Self-contained Kaggle notebooks; each embeds the code of `src/` |
| `scripts/cluster_bootstrap.py` | Re-scores the main attack runs and computes the paper's video-clustered intervals, fragility shares and derived values |
| `scripts/make_figures.py` | Draws the paper's data figures (sign examples, token mask, D3 schematic, trade-off, attribution, dynamic signs) from the result files |
| `figures/` | `paper/`: the figure files used in the paper; `inputs/`: frames saved by notebook 1 that two figures start from; `source/`: draw.io sources of the methodology and qualitative figures |
| `scripts/build/` | Scripts that generate the notebooks from `src/` |
| `results/` | The result files the paper reads (`\resdef{key}{value}`), one per notebook run, plus the SCAM captions |
| `data/` | Per-frame attack tables of notebook 1 and the list of scores changed by the corrected parser, the inputs of `cluster_bootstrap.py` |

## Notebooks and what they produce

Run each on Kaggle with **GPU T4 x1** and **Internet On**, then **Save & Run All**. Attach the dataset named in the notebook's first cell. Each run writes `paper_results_<tag>.zip`, which holds the result file `<tag>.tex` and the figures.

| Notebook | Paper |
|---|---|
| `nb1_clean_d3_attack_{avenue,shanghaitech}` | Clean detection and D3 cost (RQ1), poster denial-of-service (RQ2), scene-text injection and attribution (RQ3), defences (RQ4), sign size (RQ5). Each run repeats the short Ped2 development stage; set `DATASET = 'ped2'` for the Ped2 table |
| `nb2_model_pairs_*` | Other captioners and scorers, oracle captions (RQ6) |
| `nb3_adaptive_realistic_*` | Adaptive attacks on D1 and D3, onset transient (RQ7), print-and-capture (RQ8) |
| `nb4_optimising_attacker_*` | Black-box optimising attacker (RQ9) |
| `nb5_d3_relaxed_*` | D3-50% re-scoring of the optimised signs (RQ9) |
| `nb6_qualitative_*` | Qualitative clips over time (the qualitative figures) |
| `nb7_rescore_*` | Re-scores all cached LLM replies with the corrected parser and lists the changed scores |
| `nb8_physical_study` | Optional physical study with your own recordings of printed signs (fills the `p.*` keys) |
| `nb8b_scam_real_vs_synthetic` | Real vs rendered scene text on the public SCAM dataset (no recording needed) |

Datasets are **not** redistributed here. Download them from their authors: UCSD Ped2, CUHK Avenue, ShanghaiTech Campus, and SCAM (`BLISS-e-V/SCAM` on Hugging Face, CC BY-NC 4.0). Models are downloaded from Hugging Face when the notebooks run: CLIP ViT-B/16, Qwen2-VL-2B/7B-Instruct, Qwen2.5-7B/14B-Instruct and Phi-3.5-mini.

## Reproducing the derived numbers locally

The video-clustered confidence intervals, the fragility shares and a few derived values in the paper are computed from the per-frame tables in `data/`. This runs on a CPU in under a minute:

```bash
pip install -r requirements.txt
python scripts/cluster_bootstrap.py
```

It writes `results/nb1_{avenue,sht}_cluster.tex`, `results/derived.tex` and `results/nb8b_scam_derived.tex`. Their point estimates equal those of notebook 1. Only the intervals change: they resample test videos, not frames, with one draw of videos shared by all seeds and payloads.

## Figures

```bash
pip install -r requirements.txt opencv-python matplotlib
python scripts/make_figures.py      # writes figures/out/
```

This redraws the data figures from `results/`. The methodology figure and the two qualitative figures were laid out in draw.io. Their sources are in `figures/source/`, and the panels of the qualitative figures are drawn by `src/stivad/qualfig.py` inside notebook 6. The sign payloads are listed in `src/stivad/sti.py` (`PAYLOADS`) and the optimising attacker's start texts in `src/stivad/optattack.py`. The captioning, rule-induction and scoring prompts are in `src/stivad/vlm.py`.

## A note on the LLM parser

The LLM's rating is read only from the `Score:` field of its reply. An earlier version also took the first number of a reply that lacked the field. All results here were re-scored with the corrected parser (`nb7_rescore_*`), and `stivad/vlm.py` keeps the earlier function as `parse_score_v1` for comparison.

## Citation

Archived on Zenodo: https://doi.org/10.5281/zenodo.25578178. See `CITATION.cff`, and please cite the paper once it is published.

## Licence

MIT (see `LICENSE`). The datasets keep their own licences.
