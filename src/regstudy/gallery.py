"""Draw the 25 population-standardised regression signals."""

import argparse
from pathlib import Path

import numpy as np

from .functions import FUNCTIONS


_SHORT_NAMES = {
    "sine_low": "Low-frequency sine",
    "sine_high": "High-frequency sine",
    "bump_interior": "Interior Gaussian",
    "bump_boundary": "Boundary Gaussian",
    "blocks": "Blocks",
    "doppler": "Doppler",
    "heavisine": "HeaviSine",
    "bumps": "Bumps",
    "weierstrass_025": "Weierstrass α = 0.25",
    "weierstrass_050": "Weierstrass α = 0.50",
    "weierstrass_075": "Weierstrass α = 0.75",
    "trend_plus_rough": "Trend plus roughness",
}


def draw_gallery(figure, *, bounds=(0.095, 0.200, 0.915, 0.845)):
    """Place a 5 × 5 truth gallery within (left, bottom, right, top) figure bounds."""
    left, bottom, right, top = bounds
    grid = figure.add_gridspec(
        5, 5, left=left, bottom=bottom, right=right, top=top, hspace=0.56, wspace=0.25,
    )
    axes = grid.subplots()
    for index, (ax, function) in enumerate(zip(axes.flat, FUNCTIONS.values(), strict=True)):
        x = np.linspace(0.0, 1.0, function.plot_points)
        ax.axhline(0, color="#D8E3E9", linewidth=0.5, zorder=1)
        ax.plot(x, function(x), color="#2F5271", linewidth=0.7, rasterized=True, zorder=2)
        ax.set_title(_SHORT_NAMES.get(function.slug, function.name), fontsize=7, pad=3)
        ax.set_xlim(0.0, 1.0)
        ax.set_yticks([])
        ax.set_xticks([0, 1] if index >= 20 else [])
        ax.tick_params(axis="x", labelsize=6, length=2, pad=2, colors="#465969")
        for spine in ax.spines.values():
            spine.set_color("#CAD5DF")
            spine.set_linewidth(0.45)
    return axes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/function-gallery.pdf"))
    arguments = parser.parse_args()

    from matplotlib import pyplot as plt

    figure = plt.figure(figsize=(8.5, 11), facecolor="white")
    figure.text(0.095, 0.925, "Regression function gallery", fontsize=25, weight="bold", color="#14293A")
    figure.text(0.095, 0.886, "Population-standardised signals on [0, 1]. Vertical scales vary by function.",
                fontsize=10, color="#465969")
    draw_gallery(figure, bounds=(0.095, 0.115, 0.915, 0.835))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, dpi=165, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
