"""Results -> the paper. Every number in the paper is \\res{key}; this writes the keys.

Each notebook run writes, under OUT (default /kaggle/working/paper_results):
    <tag>.tex     lines like  \\resdef{a.avenue.alarm.lang.fa}{12.3}    (copy to paper/results/)
    <tag>.json    the same keys with unrounded values
    figures/fig_*.pdf (+ .png)                                         (copy to paper/figures/)
and zips them as paper_results_<tag>.zip for download.
"""
import json
import math
import os
import shutil


class Results:
    def __init__(self, tag, out='/kaggle/working/paper_results'):
        self.tag, self.out = tag, out
        self.vals, self.raw = {}, {}
        os.makedirs(os.path.join(out, 'figures'), exist_ok=True)

    def put(self, key, value, digits=1, scale=1.0):
        """Numbers are multiplied by scale (100 for rates and AUCs -> percent) and rounded."""
        self.raw[key] = value
        if isinstance(value, str):
            self.vals[key] = value
        elif value is None or (isinstance(value, float) and math.isnan(value)):
            self.vals[key] = 'n/a'
        elif isinstance(value, (int,)) and scale == 1.0:
            self.vals[key] = str(value)
        else:
            self.vals[key] = f'{value * scale:.{digits}f}'
        return value

    def pct(self, key, value, digits=1):
        return self.put(key, value, digits, 100.0)

    def p(self, key, value):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            self.vals[key] = 'n/a'
        elif value < 0.001:
            self.vals[key] = '< 0.001'
        else:
            self.vals[key] = f'= {value:.3f}'
        self.raw[key] = value

    def fig(self, fig, name, dpi=200):
        base = os.path.join(self.out, 'figures', f'fig_{name}')
        fig.savefig(base + '.pdf', bbox_inches='tight')
        fig.savefig(base + '.png', dpi=dpi, bbox_inches='tight')

    def save(self):
        esc = lambda s: s.replace('%', '\\%').replace('<', '$<$').replace('_', '\\_')
        with open(os.path.join(self.out, f'{self.tag}.tex'), 'w') as f:
            f.write(f'% written by the notebooks ({self.tag}); copy into paper/results/\n')
            for k in sorted(self.vals):
                f.write(f'\\resdef{{{k}}}{{{esc(self.vals[k])}}}\n')
        json.dump({k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in self.raw.items()},
                  open(os.path.join(self.out, f'{self.tag}.json'), 'w'), indent=1, default=str)
        z = shutil.make_archive(os.path.join(os.path.dirname(self.out), f'paper_results_{self.tag}'), 'zip', self.out)
        print(f'{len(self.vals)} result keys written to {self.out}/{self.tag}.tex; download {z}')
        return z
