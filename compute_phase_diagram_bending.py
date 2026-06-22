#!/usr/bin/env python3
"""Compute bending F(k) across angle/kappa phase-diagram folders."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys

import numpy as np

from compute_bending_Fk import (
    compute_density_integrals,
    compute_fk,
    configure_plot_style,
    fit_bending_stiffness,
    healing_lengths_from_mu,
    indexed_files,
    infer_lx,
    load_line_density,
    parse_derived,
    parse_energy,
    safe_float_label,
    write_fk_data,
)


DEFAULT_PHASE_DIR = Path(".")
DEFAULT_DATA_DIRNAME = "Bending_Fk_data_by_kappa"
DEFAULT_IMAGE_DIRNAME = "Bending_Fk_images_by_kappa"
DEFAULT_ROOT_DATA_DIRNAME = "Bending_phase_diagram_data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Loop through angle_<l>/kappa_<j> folders and compute the static "
            "dark-soliton bending energy F(k). Per-angle outputs are written "
            "inside each angle_<l> folder and summarized as functions of kappa."
        )
    )
    parser.add_argument(
        "--phase-dir",
        type=Path,
        default=DEFAULT_PHASE_DIR,
        help=f"Phase-diagram result folder. Default: {DEFAULT_PHASE_DIR}",
    )
    parser.add_argument(
        "--angles",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of angle directory indices to process.",
    )
    parser.add_argument(
        "--kappa-indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of kappa directory indices to process.",
    )
    parser.add_argument("--k-min", type=float, default=0.0, help="Minimum k. Default: 0")
    parser.add_argument("--k-max", type=float, default=3.0, help="Maximum k. Default: 3")
    parser.add_argument("--num-k", type=int, default=301, help="Number of k points. Default: 301")
    parser.add_argument(
        "--stiffness-fit-kmax",
        type=float,
        default=0.3,
        help="Fit F(k)-F(0)=C2*k^2+C4*k^4 over 0 < k <= this k. Default: 0.3.",
    )
    parser.add_argument(
        "--lx",
        type=float,
        default=None,
        help="Override L_x for all profiles. Default: use groundState moment.",
    )
    parser.add_argument(
        "--normalized-lx",
        action="store_true",
        help="Use sqrt(int x^2 n dxdy / int n dxdy) for L_x.",
    )
    parser.add_argument(
        "--data-dirname",
        default=DEFAULT_DATA_DIRNAME,
        help=f"Per-angle data folder name. Default: {DEFAULT_DATA_DIRNAME}",
    )
    parser.add_argument(
        "--image-dirname",
        default=DEFAULT_IMAGE_DIRNAME,
        help=f"Per-angle image folder name. Default: {DEFAULT_IMAGE_DIRNAME}",
    )
    parser.add_argument(
        "--root-data-dirname",
        default=DEFAULT_ROOT_DATA_DIRNAME,
        help=f"Top-level aggregate data folder name. Default: {DEFAULT_ROOT_DATA_DIRNAME}",
    )
    parser.add_argument(
        "--no-per-kappa-plots",
        action="store_true",
        help="Skip individual F(k) PNGs for each kappa folder.",
    )
    parser.add_argument(
        "--no-overview-plots",
        action="store_true",
        help="Skip per-angle overview and summary PNGs.",
    )
    return parser.parse_args()


def numeric_suffix(path: Path, prefix: str) -> int | None:
    match = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", path.name)
    if not match:
        return None
    return int(match.group(1))


def angle_dirs(phase_dir: Path, wanted: set[int] | None) -> list[tuple[int, Path]]:
    dirs: list[tuple[int, Path]] = []
    for path in phase_dir.iterdir():
        if not path.is_dir():
            continue
        value = numeric_suffix(path, "angle")
        if value is None:
            continue
        if wanted is not None and value not in wanted:
            continue
        dirs.append((value, path))
    return sorted(dirs)


def kappa_dirs(angle_dir: Path, wanted: set[int] | None) -> list[tuple[int, Path]]:
    dirs: list[tuple[int, Path]] = []
    for path in angle_dir.iterdir():
        if not path.is_dir():
            continue
        value = numeric_suffix(path, "kappa")
        if value is None:
            continue
        if wanted is not None and value not in wanted:
            continue
        dirs.append((value, path))
    return sorted(dirs)


def first_profile_index(folder: Path) -> int | None:
    integrated = indexed_files(folder, r"Integrated_Ground_(\d+)\.dat")
    derived = indexed_files(folder, r"derived_quantities_(\d+)\.txt")
    indices = sorted(set(integrated) & set(derived))
    return indices[0] if indices else None


def plot_fk_for_kappa(
    path: Path,
    k_values: np.ndarray,
    fk: np.ndarray,
    angle_deg: float,
    kappa: float,
    lx: float,
    xi_healing: float,
    length_scale_um: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    k_um_inv = k_values / length_scale_um
    lx_um = lx * length_scale_um
    xi_um = xi_healing * length_scale_um

    fig, axes = plt.subplots(2, 1, figsize=(4.0, 5.1), sharex=True, constrained_layout=True)
    axes[0].plot(k_um_inv, fk, lw=1.7, color="tab:blue")
    axes[0].set_ylabel(r"$F(k)$")
    axes[0].set_title(
        rf"$\alpha={angle_deg:.2f}^\circ,\quad \kappa={kappa:.3f}$"
        + "\n"
        + rf"$L_x={lx_um:.3f}\,\mu{{\rm m}},\quad \xi={xi_um:.3f}\,\mu{{\rm m}}$",
        pad=7,
    )

    axes[1].plot(k_um_inv, fk - fk[0], lw=1.7, color="tab:orange")
    axes[1].axhline(0.0, color="0.25", lw=0.8)
    axes[1].set_xlabel(r"$k\;(\mu{\rm m}^{-1})$")
    axes[1].set_ylabel(r"$F(k)-F(0)$")
    for ax in axes:
        ax.grid(True, alpha=0.22, lw=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_kappa_overview(
    path: Path,
    curves: list[tuple[float, np.ndarray, np.ndarray, float]],
    subtract_f0: bool,
    angle_deg: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    if not curves:
        return

    kappas = np.array([row[0] for row in curves], dtype=float)
    norm = plt.Normalize(vmin=float(np.min(kappas)), vmax=float(np.max(kappas)))
    cmap = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(4.3, 3.3), constrained_layout=True)
    for kappa, k_values, fk, length_scale_um in curves:
        y_values = fk - fk[0] if subtract_f0 else fk
        ax.plot(
            k_values / length_scale_um,
            y_values,
            lw=1.1,
            alpha=0.85,
            color=cmap(norm(kappa)),
        )

    ax.set_xlabel(r"$k\;(\mu{\rm m}^{-1})$")
    ax.set_ylabel(r"$F(k)-F(0)$" if subtract_f0 else r"$F(k)$")
    title = r"$F(k)-F(0)$" if subtract_f0 else r"$F(k)$"
    ax.set_title(rf"{title}, $\alpha={angle_deg:.2f}^\circ$")
    ax.grid(True, alpha=0.22, lw=0.6)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label(r"$\kappa$")
    fig.savefig(path)
    plt.close(fig)


def plot_density_integrals(path: Path, summary: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    x = summary[:, 3]
    names = [
        r"$\int dy\,(\partial_y^2\sqrt{n_0})^2$",
        r"$\int dy\,(\partial_y n_0)^2$",
        r"$\int dy\,\sqrt{n_0}(\partial_y n_0)^2$",
        r"$\int dy\,(\partial_y\sqrt{n_0})^2$",
        r"$\int dk_y/(2\pi)\,k_y^2|\tilde n_0|^2$",
    ]
    cols = [13, 14, 15, 16, 17]

    fig, axes = plt.subplots(len(cols), 1, figsize=(4.5, 7.6), sharex=True, constrained_layout=True)
    for ax, col, name in zip(axes, cols, names):
        ax.plot(x, summary[:, col], marker="o", ms=2.8, lw=1.15)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.22, lw=0.6)
    axes[-1].set_xlabel(r"$\kappa$")
    fig.savefig(path)
    plt.close(fig)


def plot_healing_vs_kappa(path: Path, summary: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    x = summary[:, 3]
    fig, ax = plt.subplots(figsize=(3.8, 3.1), constrained_layout=True)
    ax.plot(x, summary[:, 31], marker="o", ms=2.8, lw=1.2, label=r"$\xi$")
    ax.plot(
        x,
        summary[:, 20] * summary[:, 29],
        marker="s",
        ms=2.8,
        lw=1.2,
        label=r"$\sqrt{2}\xi$",
    )
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"length $(\mu{\rm m})$")
    ax.grid(True, alpha=0.22, lw=0.6)
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_stiffness_vs_kappa(path: Path, stiffness: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.8, 3.1), constrained_layout=True)
    ax.plot(stiffness[:, 3], stiffness[:, 14], marker="o", ms=2.8, lw=1.3, color="tab:blue")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$[F(k)-F(0)]/k^2\;(\mu{\rm m}^2)$")
    ax.grid(True, alpha=0.22, lw=0.6)
    fig.savefig(path)
    plt.close(fig)


def write_angle_outputs(
    data_dir: Path,
    image_dir: Path,
    angle_index: int,
    summary: np.ndarray,
    stiffness: np.ndarray,
    curves: list[tuple[float, np.ndarray, np.ndarray, float]],
    make_overview_plots: bool,
) -> None:
    summary = summary[np.argsort(summary[:, 3])]
    stiffness = stiffness[np.argsort(stiffness[:, 3])]
    angle_deg = float(summary[0, 1])

    np.savetxt(
        data_dir / "kappa_vs_Lx.dat",
        summary[:, [0, 1, 2, 3, 7, 30]],
        fmt=["%d", "%.12e", "%d", "%.12e", "%.12e", "%.12e"],
        header="columns: angle_index angle_deg kappa_index kappa L_x[ell0] L_x[um]",
    )
    np.savetxt(
        data_dir / "kappa_vs_Lx_details.dat",
        summary,
        fmt=["%d", "%.12e", "%d", "%.12e", "%d", *["%.12e"] * (summary.shape[1] - 5)],
        header=(
            "columns: angle_index angle_deg kappa_index kappa profile_index a_s a_dd "
            "L_x norm_or_line_norm g g_dd g_LHY lambda I_d2sqrt_sq I_dn_sq "
            "I_sqrt_n_dn_sq I_dsqrt_sq I_spectral_raw mu xi_healing "
            "xi_soliton_width kmax_xi_healing k_at_kxi_equal_1 stiffness_k "
            "stiffness_kxi quartic_k stiffness_fit_rms stiffness_fit_kmax "
            "stiffness_fit_points lengthScale_um L_x_um xi_healing_um "
            "stiffness_um2 quartic_um4 stiffness_fit_kmax_um_inv"
        ),
    )
    np.savetxt(
        data_dir / "density_integrals_vs_kappa.dat",
        summary[:, [0, 1, 2, 3, 13, 14, 15, 16, 17]],
        fmt=["%d", "%.12e", "%d", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e"],
        header=(
            "columns: angle_index angle_deg kappa_index kappa "
            "I_d2sqrt_sq=int dy (d2_y sqrt(n0))^2 "
            "I_dn_sq=int dy (d_y n0)^2 "
            "I_sqrt_n_dn_sq=int dy sqrt(n0)*(d_y n0)^2 "
            "I_dsqrt_sq=int dy (d_y sqrt(n0))^2 "
            "I_spectral_raw=int dk_y/(2*pi) k_y^2 |n0_tilde(k_y)|^2"
        ),
    )
    np.savetxt(
        data_dir / "healing_length_vs_kappa.dat",
        np.column_stack(
            (
                summary[:, 0],
                summary[:, 1],
                summary[:, 2],
                summary[:, 3],
                summary[:, 18],
                summary[:, 19],
                summary[:, 31],
                summary[:, 20],
                summary[:, 20] * summary[:, 29],
                summary[:, 21],
                summary[:, 22],
            )
        ),
        fmt=["%d", "%.12e", "%d", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e"],
        header=(
            "columns: angle_index angle_deg kappa_index kappa mu xi_healing[ell0] "
            "xi_healing[um] xi_soliton_width[ell0] xi_soliton_width[um] "
            "kmax_xi_healing k_at_kxi_equal_1"
        ),
    )
    np.savetxt(
        data_dir / "stiffness_vs_kappa.dat",
        stiffness,
        fmt=["%d", "%.12e", "%d", "%.12e", "%d", *["%.12e"] * (stiffness.shape[1] - 5)],
        header=(
            "columns: angle_index angle_deg kappa_index kappa profile_index a_s "
            "stiffness_k stiffness_kxi quartic_k fit_rms fit_kmax fit_points "
            "xi_healing lengthScale_um stiffness_um2 quartic_um4 fit_kmax_um_inv. "
            "stiffness_k is C2 from F(k)-F(0)=C2*k^2+C4*k^4 with k in 1/ell0; "
            "stiffness_um2 is the coefficient for k in 1/um."
        ),
    )

    if make_overview_plots:
        plot_kappa_overview(
            image_dir / "Fk_overview_all_kappa.png",
            curves,
            subtract_f0=False,
            angle_deg=angle_deg,
        )
        plot_kappa_overview(
            image_dir / "Fk_minus_F0_overview_all_kappa.png",
            curves,
            subtract_f0=True,
            angle_deg=angle_deg,
        )
        plot_density_integrals(image_dir / "density_integrals_vs_kappa.png", summary)
        plot_healing_vs_kappa(image_dir / "healing_length_vs_kappa.png", summary)
        plot_stiffness_vs_kappa(image_dir / "stiffness_vs_kappa.png", stiffness)


def main() -> None:
    args = parse_args()
    phase_dir = args.phase_dir.expanduser().resolve()
    if not phase_dir.is_dir():
        raise SystemExit(f"Phase-diagram folder not found: {phase_dir}")
    if args.num_k < 2:
        raise SystemExit("--num-k must be at least 2")
    if args.k_max <= args.k_min:
        raise SystemExit("--k-max must be larger than --k-min")
    if args.stiffness_fit_kmax <= 0.0:
        raise SystemExit("--stiffness-fit-kmax must be positive")

    wanted_angles = set(args.angles) if args.angles is not None else None
    wanted_kappas = set(args.kappa_indices) if args.kappa_indices is not None else None
    angle_list = angle_dirs(phase_dir, wanted_angles)
    if not angle_list:
        raise SystemExit("No angle_<index> folders found")

    root_data_dir = phase_dir / args.root_data_dirname
    root_data_dir.mkdir(parents=True, exist_ok=True)

    k_values = np.linspace(args.k_min, args.k_max, args.num_k)
    all_summary_rows: list[list[float]] = []
    warnings: list[str] = []
    processed = 0

    for angle_index, angle_dir in angle_list:
        data_dir = angle_dir / args.data_dirname
        image_dir = angle_dir / args.image_dirname
        data_dir.mkdir(parents=True, exist_ok=True)
        if not args.no_per_kappa_plots or not args.no_overview_plots:
            image_dir.mkdir(parents=True, exist_ok=True)

        summary_rows: list[list[float]] = []
        stiffness_rows: list[list[float]] = []
        curves: list[tuple[float, np.ndarray, np.ndarray, float]] = []

        for kappa_index, run_dir in kappa_dirs(angle_dir, wanted_kappas):
            profile_index = first_profile_index(run_dir)
            if profile_index is None:
                warnings.append(f"{run_dir}: missing matching Integrated_Ground and derived_quantities files")
                continue

            integrated = run_dir / f"Integrated_Ground_{profile_index}.dat"
            derived = run_dir / f"derived_quantities_{profile_index}.txt"
            energy_path = run_dir / f"EnergyChemPot_{profile_index}.dat"

            try:
                params = parse_derived(derived)
                kappa = params.get("kappa", float(kappa_index))
                angle_deg = params.get("dipole_angle_degree", float(angle_index))
                y, n0 = load_line_density(integrated)
                energy = parse_energy(energy_path) if energy_path.is_file() else None
                lx, lx_method, norm = infer_lx(
                    profile_index,
                    run_dir,
                    y,
                    n0,
                    energy,
                    kappa,
                    args.lx,
                    args.normalized_lx,
                )
                if not np.isfinite(lx):
                    warnings.append(f"{run_dir}: L_x unavailable")
                    continue

                mu = energy["mu"] if energy is not None else float("nan")
                xi_healing, xi_soliton = healing_lengths_from_mu(mu)
                integrals = compute_density_integrals(y, n0)
                fk = compute_fk(y, n0, params, k_values, lx, angle_deg, integrals)
                stiffness = fit_bending_stiffness(k_values, fk, args.stiffness_fit_kmax, xi_healing)
            except Exception as exc:
                warnings.append(f"{run_dir}: {exc}")
                continue

            length_scale_um = params["lengthScale_um"]
            stiffness_um2 = stiffness["stiffness_k"] * length_scale_um * length_scale_um
            quartic_um4 = stiffness["quartic_k"] * length_scale_um**4
            k_label = safe_float_label(kappa)
            stem = f"Fk_angle_{angle_index:03d}_kappaIdx_{kappa_index:03d}_kappa_{k_label}"
            write_fk_data(
                data_dir / f"{stem}.dat",
                k_values,
                fk,
                profile_index,
                params,
                lx,
                lx_method,
                xi_healing,
                xi_soliton,
            )

            if not args.no_per_kappa_plots:
                plot_fk_for_kappa(
                    image_dir / f"{stem}.png",
                    k_values,
                    fk,
                    angle_deg=angle_deg,
                    kappa=kappa,
                    lx=lx,
                    xi_healing=xi_healing,
                    length_scale_um=length_scale_um,
                )

            summary_row = [
                angle_index,
                angle_deg,
                kappa_index,
                kappa,
                profile_index,
                params["a_s"],
                params["a_dd"],
                lx,
                norm,
                params["g"],
                params["g_dd"],
                params["g_LHY"],
                params["lambda"],
                float(integrals["i_d2sqrt_sq"]),
                float(integrals["i_dn_sq"]),
                float(integrals["i_sqrt_n_dn_sq"]),
                float(integrals["i_dsqrt_sq"]),
                float(integrals["i_spectral_raw"]),
                mu,
                xi_healing,
                xi_soliton,
                k_values[-1] * xi_healing,
                1.0 / xi_healing if xi_healing > 0.0 else float("nan"),
                stiffness["stiffness_k"],
                stiffness["stiffness_kxi"],
                stiffness["quartic_k"],
                stiffness["fit_rms"],
                stiffness["fit_kmax"],
                stiffness["fit_points"],
                length_scale_um,
                lx * length_scale_um,
                xi_healing * length_scale_um,
                stiffness_um2,
                quartic_um4,
                stiffness["fit_kmax"] / length_scale_um,
            ]
            summary_rows.append(summary_row)
            stiffness_rows.append(
                [
                    angle_index,
                    angle_deg,
                    kappa_index,
                    kappa,
                    profile_index,
                    params["a_s"],
                    stiffness["stiffness_k"],
                    stiffness["stiffness_kxi"],
                    stiffness["quartic_k"],
                    stiffness["fit_rms"],
                    stiffness["fit_kmax"],
                    stiffness["fit_points"],
                    xi_healing,
                    length_scale_um,
                    stiffness_um2,
                    quartic_um4,
                    stiffness["fit_kmax"] / length_scale_um,
                ]
            )
            curves.append((kappa, k_values, fk, length_scale_um))
            all_summary_rows.append(summary_row)
            processed += 1

        if summary_rows:
            write_angle_outputs(
                data_dir,
                image_dir,
                angle_index,
                np.array(summary_rows, dtype=float),
                np.array(stiffness_rows, dtype=float),
                curves,
                make_overview_plots=not args.no_overview_plots,
            )
            print(f"angle_{angle_index}: processed {len(summary_rows)} kappa folders")
        else:
            warnings.append(f"{angle_dir}: no usable kappa folders")

    if not all_summary_rows:
        raise SystemExit("No bending data were generated")

    all_summary = np.array(all_summary_rows, dtype=float)
    order = np.lexsort((all_summary[:, 3], all_summary[:, 0]))
    all_summary = all_summary[order]
    np.savetxt(
        root_data_dir / "phase_diagram_bending_summary.dat",
        all_summary,
        fmt=["%d", "%.12e", "%d", "%.12e", "%d", *["%.12e"] * (all_summary.shape[1] - 5)],
        header=(
            "columns: angle_index angle_deg kappa_index kappa profile_index a_s a_dd "
            "L_x norm_or_line_norm g g_dd g_LHY lambda I_d2sqrt_sq I_dn_sq "
            "I_sqrt_n_dn_sq I_dsqrt_sq I_spectral_raw mu xi_healing "
            "xi_soliton_width kmax_xi_healing k_at_kxi_equal_1 stiffness_k "
            "stiffness_kxi quartic_k stiffness_fit_rms stiffness_fit_kmax "
            "stiffness_fit_points lengthScale_um L_x_um xi_healing_um "
            "stiffness_um2 quartic_um4 stiffness_fit_kmax_um_inv"
        ),
    )

    print(f"Processed {processed} phase-diagram profiles")
    print(f"Per-angle data folder name: {args.data_dirname}")
    print(f"Per-angle image folder name: {args.image_dirname}")
    print(f"Aggregate summary: {root_data_dir / 'phase_diagram_bending_summary.dat'}")
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
