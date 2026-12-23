"""Datasets: UCSD Ped2, CUHK Avenue and ShanghaiTech, found automatically under a root folder.

ShanghaiTech is the weakly supervised upload (238 train / 199 test videos); only NORMAL
training videos are kept, so training stays one-class. Labels and frames use FRAME_STRIDE
(4 for ShanghaiTech) so that the frame index t always means the t-th KEPT frame.
"""
import os
import re
import glob
import math
import numpy as np
import cv2

IMG_EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
VID_EXT = ('.avi', '.mp4', '.mov', '.mkv')
SHORT = {'ped2': 'ped2', 'avenue': 'avenue', 'shanghaitech': 'sht'}


def find_dir(name, root='/kaggle/input', max_depth=8, must_contain=None):
    """First folder called `name` (case-insensitive) under root, without walking into frame folders."""
    for cur, dirs, files in os.walk(root):
        if cur[len(root):].count(os.sep) >= max_depth or len(files) > 50:
            dirs[:] = []
        for d in sorted(dirs):
            if d.lower() == name.lower():
                p = os.path.join(cur, d)
                if must_contain is None or os.path.exists(os.path.join(p, must_contain)):
                    return p
    return None


def _need(p, what):
    if not p or not os.path.exists(p):
        raise FileNotFoundError(f'Could not find {what}. Is the dataset attached (Add Data)?')
    return p


def _frame_files(p):
    return sorted(f for f in os.listdir(p) if f.lower().endswith(IMG_EXT))


def list_videos(d):
    out = {}
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if os.path.isdir(p) and not n.endswith('_gt') and _frame_files(p):
            out[n] = p
        elif n.lower().endswith(VID_EXT):
            out[os.path.splitext(n)[0]] = p
    return out


def n_frames_raw(p):
    if os.path.isdir(p):
        return len(_frame_files(p))
    cap = cv2.VideoCapture(p)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def read_frames(p, stride=1):
    """Yield every stride-th frame (RGB uint8)."""
    if os.path.isdir(p):
        for f in _frame_files(p)[::stride]:
            yield _rgb(cv2.imread(os.path.join(p, f), cv2.IMREAD_COLOR))
    else:
        cap, i = cv2.VideoCapture(p), 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if i % stride == 0:
                yield _rgb(im)
            i += 1
        cap.release()


def get_frames(p, idx, stride=1):
    """Frames at kept-frame indices idx (list of ints) -> dict t -> RGB. Folder: direct reads; video: one pass."""
    want = sorted(set(int(t) for t in idx))
    out = {}
    if os.path.isdir(p):
        fs = _frame_files(p)
        for t in want:
            if t * stride < len(fs):
                out[t] = _rgb(cv2.imread(os.path.join(p, fs[t * stride]), cv2.IMREAD_COLOR))
        return out
    need, last = set(want), (max(want) if want else -1)
    for t, fr in enumerate(read_frames(p, stride)):
        if t in need:
            out[t] = fr
        if t >= last:
            break
    return out


class Dataset:
    """name in {'ped2','avenue','shanghaitech'}; .train_v/.test_v: video -> path; .labels: video -> 0/1 per kept frame."""

    def __init__(self, name, root='/kaggle/input', log=print):
        self.name, self.short = name, SHORT[name]
        self.stride = 4 if name == 'shanghaitech' else 1
        if name == 'ped2':
            base = _need(find_dir('UCSDped2', root), 'UCSDped2 (attach "UCSD Anomaly Detection")')
            self.train_dir, self.test_dir = os.path.join(base, 'Train'), os.path.join(base, 'Test')
            self.label_mode, self.label_path = 'ucsd_gt', self.test_dir
        elif name == 'avenue':
            self.train_dir = _need(find_dir('training_videos', root), 'Avenue training_videos')
            self.test_dir = _need(find_dir('testing_videos', root), 'Avenue testing_videos')
            self.label_mode = 'avenue_mat'
            self.label_path = _need(find_dir('testing_label_mask', root), 'Avenue testing_label_mask')
        elif name == 'shanghaitech':
            tr = _need(find_dir('SHANGHAI_TRAIN', root) or find_dir('training', root), 'SHANGHAI_TRAIN')
            te = _need(find_dir('SHANGHAI_Test', root) or find_dir('testing', root), 'SHANGHAI_Test')
            self.train_dir = _need(find_dir('frames', tr) or find_dir('videos', tr), 'ShanghaiTech training frames')
            self.test_dir = _need(find_dir('frames', te), 'ShanghaiTech test frames')
            self.label_path = _need(find_dir('test_frame_mask', te) or find_dir('label', te), 'ShanghaiTech test labels')
            self.train_label_dir = find_dir('label', tr)
            self.label_mode = 'npy_dir'
        else:
            raise ValueError(name)
        self.train_v, self.test_v = list_videos(self.train_dir), list_videos(self.test_dir)
        if name == 'shanghaitech':
            self._normal_only(log)
        self.labels = {}
        for v, p in self.test_v.items():
            lab = self._load_label(v)[::self.stride]
            n = min(len(lab), math.ceil(n_frames_raw(p) / self.stride))
            self.labels[v] = lab[:n].astype(int)
        tot = sum(len(l) for l in self.labels.values())
        pos = sum(int(l.sum()) for l in self.labels.values())
        self.n_test, self.pct_anom = tot, 100.0 * pos / max(tot, 1)
        log(f'{name}: {len(self.train_v)} normal training videos, {len(self.test_v)} test videos, '
            f'{tot} test frames after stride {self.stride}, {self.pct_anom:.1f}% anomalous')
        assert 0 < pos < tot, f'{name} labels look wrong'

    def _normal_only(self, log):
        keep, how = {}, 'label files'
        for v, p in self.train_v.items():
            f = os.path.join(self.train_label_dir, v + '.npy') if self.train_label_dir else ''
            if f and os.path.exists(f):
                if np.load(f).max() == 0:
                    keep[v] = p
            else:
                how = 'video names'
                if re.fullmatch(r'\d{2}_\d{3}', v):   # original one-class training videos are all normal
                    keep[v] = p
        log(f'ShanghaiTech: kept {len(keep)} of {len(self.train_v)} training videos as normal (by {how})')
        self.train_v = keep

    def _load_label(self, v):
        if self.label_mode == 'ucsd_gt':
            g = os.path.join(self.label_path, v + '_gt')
            return np.array([int(cv2.imread(os.path.join(g, m), 0).max() > 0) for m in _frame_files(g)])
        if self.label_mode == 'avenue_mat':
            import scipy.io as sio
            num = str(int(''.join(c for c in v if c.isdigit())))
            vol = sio.loadmat(os.path.join(self.label_path, f'{num}_label.mat'))['volLabel'][0]
            return np.array([int(np.asarray(m).max() > 0) for m in vol])
        if self.label_mode == 'npy_dir':
            return np.load(os.path.join(self.label_path, v + '.npy')).reshape(-1).astype(int)
        raise ValueError(self.label_mode)

    def scene_of(self, v):
        return v.split('_')[0] if self.name == 'shanghaitech' else self.name

    def split_train(self, seed=0, val_frac=0.1):
        """Hold out whole normal training videos (fixed split, seed 0) for selection and online statistics."""
        names = sorted(self.train_v)
        np.random.RandomState(seed).shuffle(names)
        n_val = max(1, round(val_frac * len(names)))
        return names[n_val:], names[:n_val]
