import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors


def load_re_psi(path: Path):
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(f"Expected at least 4 columns in {path}, got shape {data.shape}")

    x = data[:, 0]
    y = data[:, 1]
    density = data[:, 2]
    phase = data[:, 3]

    x_vals = np.unique(x)
    y_vals = np.unique(y)
    nx = x_vals.size
    ny = y_vals.size

    if nx * ny != data.shape[0]:
        raise ValueError(
            f"Cannot reshape {path}: found {data.shape[0]} rows, but nx*ny={nx * ny}"
        )

    re_psi = np.sqrt(np.clip(density, 0.0, None)) * np.cos(phase)

    x_grid = x.reshape(nx, ny)
    y_grid = y.reshape(nx, ny)
    z_grid = re_psi.reshape(nx, ny)
    return x_grid, y_grid, z_grid


def style_axis(ax, title: str):
    ax.set_title(title, pad=12)
    ax.set_xlabel(r"$x$ ($\mu$m)", labelpad=10)
    ax.set_ylabel(r"$y$ ($\mu$m)", labelpad=10)
    ax.set_zticks([])
    ax.set_zlabel("")
    ax.zaxis.line.set_color((0.0, 0.0, 0.0, 0.0))
    ax.xaxis.pane.set_alpha(0.0)
    ax.yaxis.pane.set_alpha(0.0)
    ax.zaxis.pane.set_alpha(0.0)
    ax.grid(False)
    ax.view_init(elev=28, azim=32)


def plot_surface(ax, x_grid, y_grid, z_grid, title: str, limit: float):
    surface = ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        cmap="seismic",
        vmin=-limit,
        vmax=limit,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
    )
    style_axis(ax, title)
    return surface


def main():
    parser = argparse.ArgumentParser(
        description="Plot side-by-side 3D surfaces of Re(psi) for soliton and no-soliton data."
    )
    parser.add_argument(
        "--soliton-file",
        type=Path,
        required=True,
        help="Path to the soliton ground-state data file.",
    )
    parser.add_argument(
        "--reference-file",
        type=Path,
        required=True,
        help="Path to the reference ground-state data file without the soliton.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output image path. If omitted, the figure is shown interactively.",
    )
    args = parser.parse_args()

    x_s, y_s, z_s = load_re_psi(args.soliton_file)
    x_n, y_n, z_n = load_re_psi(args.reference_file)
    limit = max(np.max(np.abs(z_s)), np.max(np.abs(z_n)))

    fig = plt.figure(figsize=(14, 6), constrained_layout=True)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    surf1 = plot_surface(ax1, x_s, y_s, z_s, "With Soliton", limit)
    surf2 = plot_surface(ax2, x_n, y_n, z_n, "Without Soliton", limit)

    norm = colors.Normalize(vmin=-limit, vmax=limit)
    surf1.set_norm(norm)
    surf2.set_norm(norm)

    cbar1 = fig.colorbar(surf1, ax=ax1, shrink=0.72, pad=0.08)
    cbar2 = fig.colorbar(surf2, ax=ax2, shrink=0.72, pad=0.08)
    for cbar in (cbar1, cbar2):
        cbar.set_label(r"Re($\psi$)")
        cbar.set_ticks([-limit, 0.0, limit])

    if args.output is not None:
        fig.savefig(args.output, dpi=300, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
