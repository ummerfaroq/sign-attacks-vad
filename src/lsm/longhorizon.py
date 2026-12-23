"""Long-horizon extension (direction A, reduced): memory over TRACK WINDOWS.

Short-clip methods (VCC: 5 frames, INTERACT: 16 frames, MLLM-EVAD: 1 s pairs,
SCVLM: single frames) cannot see loitering, objects left behind or slow
multi-step events. Here each object track is cut into windows of W seconds and
summarised as one token; the same LSM memory (memory.py) models normal windows.

Input per video: tracks = {track_id: {"frames": int array, "boxes": (n,4) xyxy, "feat": (n, D)}}
from any detector + tracker (e.g. YOLO + ByteTrack) and any per-box feature (e.g. pooled CLIP patches).
"""
import numpy as np


def window_tokens(tracks, fps, win_s=10.0, hop_s=2.0, still_px=2.0, img_diag=1.0):
    W, H = int(win_s * fps), int(hop_s * fps)
    tokens, spans = [], []
    for tid, tr in tracks.items():
        fr, bx, ft = np.asarray(tr["frames"]), np.asarray(tr["boxes"], float), np.asarray(tr["feat"], float)
        if len(fr) < 2:
            continue
        ctr = np.c_[(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2] / img_diag
        for start in range(fr[0], fr[-1] + 1, H):
            m = (fr >= start) & (fr < start + W)
            if m.sum() < 2:
                continue
            c, f = ctr[m], ft[m]
            step = np.linalg.norm(np.diff(c, axis=0), axis=1)
            geo = np.array([
                m.sum() / W,                                  # presence ratio inside the window
                np.linalg.norm(c[-1] - c[0]),                 # net displacement
                step.sum(),                                   # path length
                step.sum() / (np.linalg.norm(c[-1] - c[0]) + 1e-6),  # tortuosity (wandering/loitering)
                (step < still_px / img_diag).mean(),          # dwell ratio (stationary fraction)
                step.mean(), step.std(),                      # speed statistics
                ((bx[m, 2] - bx[m, 0]) * (bx[m, 3] - bx[m, 1])).mean() / img_diag ** 2,
            ])
            tokens.append(np.r_[f.mean(0), f.std(0), geo])
            spans.append((tid, start, start + W))
    return (np.stack(tokens) if tokens else np.zeros((0, 1))), spans


def frame_scores_from_windows(window_scores, spans, n_frames):
    """A frame's long-horizon score is the max over the windows that cover it."""
    s = np.zeros(n_frames)
    for sc, (_, a, b) in zip(window_scores, spans):
        s[a:min(b, n_frames)] = np.maximum(s[a:min(b, n_frames)], sc)
    return s
