"""Render the visibility/blindspot sector figure used on the project page.

Plots the discrete awareness state of :func:`construction_nav.perception.visibility_state_array`
as angle (x) against range (y) for three reference profiles at the 60 m site scale:

* an unloaded worker,
* a worker carrying a load (front occluder),
* a site vehicle (bonnet occluder).

Green is the forward field of view (SEEN), red is the rear blind sector plus any
front occluder (BLIND), and grey is the peripheral region (NEUTRAL).

    python scripts/make_visibility_figure.py --out figures/visibility_sectors.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from construction_nav import config as C
from construction_nav.perception import BLIND, SEEN, default_profile, visibility_state_array

COLORS = {BLIND: "#C83E3E", 0: "#E5E7EB", SEEN: "#2E8B57"}
PANELS = (
    ("Human (unloaded)", "human", False),
    ("Human + Load", "human", True),
    ("Vehicle", "vehicle", False),
)


def render(out_path: Path, r_max_plot: float = 9.0, dpi: int = 220) -> None:
    layout = C.Layout.for_arena(60.0)
    theta_deg = np.linspace(-180.0, 180.0, 721)
    theta_rad = np.deg2rad(theta_deg)
    r_vals = np.linspace(0.0, r_max_plot, 361)
    th_grid, r_grid = np.meshgrid(theta_rad, r_vals)

    cmap = ListedColormap([COLORS[BLIND], COLORS[0], COLORS[SEEN]])
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75), sharey=True, sharex=True)

    for ax, (title, kind, carrying) in zip(axes, PANELS):
        profile = default_profile(kind, layout, carrying=carrying)
        state = visibility_state_array(profile, r_grid, th_grid)
        ax.imshow(
            (state + 1),  # -1 -> 0 (red), 0 -> 1 (grey), +1 -> 2 (green)
            origin="lower",
            aspect="auto",
            extent=[-180, 180, 0, r_max_plot],
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        ax.axvline(0.0, color="white", ls="--", lw=0.9, alpha=0.8, zorder=3)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["\u2212180\u00b0", "\u221290\u00b0", "0\u00b0", "90\u00b0", "180\u00b0"], fontsize=8)
        ax.tick_params(axis="y", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.9)
            spine.set_color("#333333")

        # Annotate the front occluder only where one exists, with an arrow that
        # stops at the band so the label never sits on top of the data it names.
        if profile.occluders:
            sector = max(profile.occluders, key=lambda s: s.r_max)
            r_mid = 0.5 * (sector.r_min + sector.r_max)
            ax.annotate(
                "front\noccluder",
                xy=(0.0, r_mid),
                xytext=(0.0, min(r_max_plot - 1.2, sector.r_max + 2.6)),
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1E293B",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#1E293B", lw=0.9, shrinkA=2, shrinkB=1),
                zorder=4,
            )

    axes[0].set_ylabel("Range r (m)", fontsize=9.5)
    fig.text(0.5, 0.145, "Relative Angle \u03b8 (0\u00b0 = straight ahead, \u00b1180\u00b0 = behind)", ha="center", fontsize=9.5)

    handles = [
        Patch(facecolor=COLORS[SEEN], label="Forward FOV (seen)"),
        Patch(facecolor=COLORS[0], edgecolor="#999999", label="Peripheral (neutral)"),
        Patch(facecolor=COLORS[BLIND], label="Blind sector (rear / occluder)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Visibility and blindspot sectors by agent type", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.17, 1, 0.93])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("figures/visibility_sectors.png"))
    ap.add_argument("--r-max", type=float, default=9.0, help="upper range shown on the y axis (m)")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()
    render(args.out, r_max_plot=args.r_max, dpi=args.dpi)


if __name__ == "__main__":
    main()
