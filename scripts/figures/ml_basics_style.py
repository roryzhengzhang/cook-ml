"""Shared look for the Machine Learning Fundamentals figures: palette, fonts and saving."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / 'public/images/machine-learning-basics'

# Fills and lines. Main quantity, step or error, reference, third series, neutral.
PLUM, ROSE, SAGE, CYAN, SLATE, GREY = '#8c5c98', '#eb959f', '#3e8250', '#48cae4', '#5b6b82', '#9aa0a6'
# Darker shades of the same colors for text on white.
ROSE_T, SAGE_T, CYAN_T, INK, MUTED = '#b4505e', '#2f6b41', '#0077b6', '#333333', '#767676'
# Gradual change, light to dark. Darker means more.
VIOLET = ['#f3f0fc', '#c5b9f0', '#6e56cf', '#35237a']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def save(fig, name, title):
    """Add the title, then write public/images/machine-learning-basics/<name>.png."""
    fig.suptitle(title, fontsize=13.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
