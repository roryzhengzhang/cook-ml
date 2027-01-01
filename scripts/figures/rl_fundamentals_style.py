"""Shared look and helpers for the Reinforcement Learning Fundamentals figures."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ml_basics_style import (CYAN, CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, SLATE,  # noqa: F401
                             VIOLET, plt)

OUT = Path(__file__).resolve().parents[2] / 'public/images/rl-fundamentals'
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name, title):
    """Add the title, then write public/images/rl-fundamentals/<name>.png."""
    fig.suptitle(title, fontsize=13.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)


def _call(job):
    import torch
    torch.set_num_threads(1)
    fn, args = job
    return fn(*args)


def run_jobs(jobs, workers=8):
    """Run [(function, args), ...] in parallel and keep the order."""
    with Pool(workers) as pool:
        return pool.map(_call, jobs, chunksize=1)


def on_grid(curves, grid):
    """Interpolate [(steps, scores), ...] from several seeds onto one step grid."""
    return np.array([np.interp(grid, s, r) for s, r in curves])


def band(ax, grid, runs, color, label=None, **kw):
    """Mean over seeds with the lowest and highest seed shaded."""
    ax.fill_between(grid, runs.min(0), runs.max(0), color=color, alpha=.18, lw=0)
    ax.plot(grid, runs.mean(0), color=color, lw=2.2, label=label, **kw)


def box(ax, xy, w, h, text, color, fs=11):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=color, ec=INK, lw=1.1))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha='center', va='center', fontsize=fs, color=INK)


def arrow(ax, a, b, color=INK, rad=0., lw=1.6):
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', lw=lw, color=color, shrinkA=0, shrinkB=0,
                                          connectionstyle=f'arc3,rad={rad}'))
