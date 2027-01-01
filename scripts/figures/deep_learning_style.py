"""Shared look, data and helpers for the Deep Learning Fundamentals figures."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

from ml_basics_style import (CYAN, CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, SLATE,  # noqa: F401
                             VIOLET, plt)

OUT = Path(__file__).resolve().parents[2] / 'public/images/deep-learning-fundamentals'
OUT.mkdir(parents=True, exist_ok=True)
CE = nn.CrossEntropyLoss()
TINT = {'plum': '#f1e8f3', 'rose': '#fde9ec', 'sage': '#e3efe6', 'cyan': '#dff5fb', 'grey': '#eef0f2'}
# Ten soft class colors that stay clear of orange.
TEN = ['#8c5c98', '#48cae4', '#3e8250', '#eb959f', '#5b6b82', '#6e56cf', '#0077b6', '#9aa0a6', '#b4505e', '#7fb77e']
torch.set_num_threads(1)


def save(fig, name, title, rect=(0, 0, 1, 0.97)):
    """Add the title, then write public/images/deep-learning-fundamentals/<name>.png."""
    fig.suptitle(title, fontsize=13.5, y=0.98)
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)


def _call(job):
    torch.set_num_threads(1)
    fn, args = job
    return fn(*args)


def run_jobs(jobs, workers=6):
    """Run [(function, args), ...] in parallel and keep the order."""
    with Pool(workers) as pool:
        return pool.map(_call, jobs, chunksize=1)


def digits():
    """The bundled 8 by 8 digits as (images in [0, 1], labels), shuffled once with a fixed seed."""
    data = load_digits()
    order = np.random.default_rng(0).permutation(len(data.target))
    return torch.tensor(data.images[order] / 16, dtype=torch.float32), torch.tensor(data.target[order])


def accuracy(scores, y):
    return (scores.argmax(1) == y).float().mean().item()


def count(model):
    return sum(p.numel() for p in model.parameters())


def shift(x, dx, dy):
    """Move images by whole pixels and fill the gap with zeros."""
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        x[..., max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def box(ax, xy, w, h, text, color='#f1e8f3', fs=11, ec=INK, tc=INK):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle='round,pad=0.02,rounding_size=0.1', fc=color, ec=ec, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha='center', va='center', fontsize=fs, color=tc)


def arrow(ax, a, b, color=INK, rad=0., lw=1.5, ls='-'):
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', lw=lw, color=color, shrinkA=0, shrinkB=0, ls=ls,
                                          connectionstyle=f'arc3,rad={rad}'))


def canvas(w, h, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis('off')
    return fig, ax
