# src/plot_style.py
"""
Global matplotlib style configuration.

Used by ALL plotting modules (benchmarking, training, augmentation, etc).
"""

import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Global defaults
# ------------------------------------------------------------

PRINT_DPI = 300
DEFAULT_FIGSIZE = (11, 7)   # A4 landscape

plt.rcParams.update({
    # Font sizes
    "font.size": 24,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,

    # Figure defaults
    # "figure.figsize": DEFAULT_FIGSIZE,

    # Rendering quality
    "figure.dpi": PRINT_DPI,
    "savefig.dpi": PRINT_DPI,
    "savefig.bbox": "tight",

    # Layout behavior
    "figure.autolayout": False,

    # Line / bar clarity
    "lines.linewidth": 2,
})
