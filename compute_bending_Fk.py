#!/usr/bin/env python3
"""Compute particle-number-scaled bending energy N F(k).

The script first computes Gamma(k)=Delta E/(A^2 L_x), with A=1,
using the line density n0(y) stored as Integrated_Ground_<index>.dat.
It then converts to physical N*Gamma(k) in Hz/um^3 using the
A^2 L_x length factor and saves/fits that quantity.  The fitted sigma_2
for k in 1/um has units Hz/um.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
from typing import Iterable

import numpy as np


DEFAULT_RESULT_DIR = Path(".")
DEFAULT_DATA_DIRNAME = "Bending_Fk_data"
DEFAULT_IMAGE_DIRNAME = "Bending_Fk_images"
DEFAULT_DIPOLAR_KX_POINTS = 2049
DEFAULT_DIPOLAR_KX_CUTOFF_FACTOR = 48.0


def configure_plot_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 10,
            "axes.linewidth": 1.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate N*F(k)=N*Delta E/(A^2 L_x) for each available "
            "Integrated_Ground_<index>.dat profile."
        )
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help=f"Folder containing Integrated_Ground_<index>.dat. Default: {DEFAULT_RESULT_DIR}",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Output folder for N*F(k) data. Default: "
            "<result-dir>/Bending_Fk_data."
        ),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help=(
            "Output folder for PNG plots. Default: "
            "<result-dir>/Bending_Fk_images."
        ),
    )
    parser.add_argument(
        "--indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of integer profile indices to process.",
    )
    parser.add_argument("--k-min", type=float, default=0.0, help="Minimum k. Default: 0")
    parser.add_argument("--k-max", type=float, default=3.0, help="Maximum k. Default: 3")
    parser.add_argument("--num-k", type=int, default=301, help="Number of k points. Default: 301")
    parser.add_argument(
        "--stiffness-fit-kmax",
        type=float,
        default=0.3,
        help=(
            "Fit F(k)-F(0) = C2*k^2 + C4*k^4 over 0 < k <= this value. "
            "Default: 0.3."
        ),
    )
    parser.add_argument(
        "--alpha-deg",
        type=float,
        default=None,
        help=(
            "Dipole polarization angle alpha in degrees. If omitted, "
            "dipole_angle_degree is read from derived_quantities when present; "
            "otherwise 90 is used."
        ),
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=None,
        help=(
            "Trap kappa used in V=0.5*(kappa^2*x^2+y^2). If omitted, kappa "
            "is read from derived_quantities when present; otherwise 5 is used."
        ),
    )
    parser.add_argument(
        "--lx",
        type=float,
        default=None,
        help=(
            "Override L_x for all profiles. If omitted, groundState_<index>.dat "
            "is used when present; otherwise L_x is inferred from E_potential."
        ),
    )
    parser.add_argument(
        "--normalized-lx",
        action="store_true",
        help=(
            "Use sqrt(int x^2 n dxdy / int n dxdy) when groundState data are "
            "available. Default follows the requested sqrt(int x^2 n dxdy)."
        ),
    )
    parser.add_argument(
        "--dipolar-long-lx-approx",
        action="store_true",
        help=(
            "Use the old long-L_x approximation for the dipolar term, replacing "
            "|u_tilde(k_x)|^2 by delta peaks at +/-k. Default uses the explicit "
            "finite-window u_tilde(k_x) quadrature."
        ),
    )
    parser.add_argument(
        "--dipolar-kx-points",
        type=int,
        default=DEFAULT_DIPOLAR_KX_POINTS,
        help=(
            "Number of k_x quadrature points for the explicit dipolar term. "
            f"Default: {DEFAULT_DIPOLAR_KX_POINTS}."
        ),
    )
    parser.add_argument(
        "--dipolar-kx-cutoff-factor",
        type=float,
        default=DEFAULT_DIPOLAR_KX_CUTOFF_FACTOR,
        help=(
            "Integrate k_x over |k_x| <= max(|k|) + factor*2*pi/L_x for the "
            "explicit dipolar term. Default: "
            f"{DEFAULT_DIPOLAR_KX_CUTOFF_FACTOR:g}."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Only write data files; skip PNG generation.",
    )
    return parser.parse_args()


def indexed_files(folder: Path, pattern: str) -> dict[int, Path]:
    files: dict[int, Path] = {}
    regex = re.compile(pattern)
    for path in folder.iterdir():
        match = regex.fullmatch(path.name)
        if match:
            files[int(match.group(1))] = path
    return files


def parse_scalar_line(text: str, key: str) -> float:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*([-+0-9.eE]+)", re.MULTILINE)
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Missing '{key}'")
    return float(match.group(1))


def parse_derived(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    values = {
        "lengthScale": parse_scalar_line(text, "lengthScale"),
        "frequencyScale": parse_scalar_line(text, "frequencyScale"),
        "g": parse_scalar_line(text, "g"),
        "g_dd": parse_scalar_line(text, "g_dd"),
        "g_LHY": parse_scalar_line(text, "g_LHY"),
        "lambda": parse_scalar_line(text, "lambda"),
        "atomNumber": parse_scalar_line(text, "atomNumber"),
    }
    values["lengthScale_um"] = values["lengthScale"] * 1.0e6

    match = re.search(
        r"^as,\s*add\s*=\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)",
        text,
        re.MULTILINE,
    )
    if not match:
        raise ValueError(f"Missing 'as, add' in {path}")
    values["a_s"] = float(match.group(1))
    values["a_dd"] = float(match.group(2))

    optional_scalars = {
        "kappa": "kappa",
        "dipole_angle_degree": "dipole_angle_degree",
    }
    for output_key, input_key in optional_scalars.items():
        try:
            values[output_key] = parse_scalar_line(text, input_key)
        except ValueError:
            pass
    return values


def parse_energy(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    return {
        "E_potential": parse_scalar_line(text, "E_potential"),
        "mu": parse_scalar_line(text, "mu"),
    }


def healing_lengths_from_mu(mu: float) -> tuple[float, float]:
    """Return healing length and black-soliton tanh width in code units."""
    if mu <= 0.0:
        return float("nan"), float("nan")
    xi = 1.0 / math.sqrt(2.0 * mu)
    return xi, math.sqrt(2.0) * xi


def load_line_density(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Expected at least two columns in {path}")
    y = np.asarray(data[:, 0], dtype=float)
    n0 = np.asarray(data[:, 1], dtype=float)
    order = np.argsort(y)
    y = y[order]
    n0 = n0[order]
    n0 = np.maximum(n0, 0.0)
    return y, n0


def load_ground_state_moment_x2(path: Path, normalized: bool) -> tuple[float, float]:
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"Expected columns x y density phase in {path}")
    x = data[:, 0]
    y = data[:, 1]
    density = np.maximum(data[:, 2], 0.0)
    ux = np.unique(x)
    uy = np.unique(y)
    if ux.size < 2 or uy.size < 2:
        raise ValueError(f"Cannot infer dx/dy from {path}")
    dx = float(np.median(np.diff(ux)))
    dy = float(np.median(np.diff(uy)))
    norm = float(np.sum(density) * dx * dy)
    moment_x2 = float(np.sum(x * x * density) * dx * dy)
    if normalized and norm > 0.0:
        moment_x2 /= norm
    return moment_x2, norm


def infer_lx(
    index: int,
    result_dir: Path,
    y: np.ndarray,
    n0: np.ndarray,
    energy: dict[str, float] | None,
    kappa: float,
    lx_override: float | None,
    normalized_lx: bool,
) -> tuple[float, str, float]:
    if lx_override is not None:
        return lx_override, "override", float("nan")

    ground_state_path = result_dir / f"groundState_{index}.dat"
    if ground_state_path.is_file():
        moment_x2, norm = load_ground_state_moment_x2(ground_state_path, normalized_lx)
        if moment_x2 > 0.0:
            return math.sqrt(moment_x2), "groundState", norm

    if energy is not None:
        y2 = trapz(y * y * n0, y)
        moment_x2 = (2.0 * energy["E_potential"] - y2) / (kappa * kappa)
        norm = trapz(n0, y)
        if normalized_lx and norm > 0.0:
            moment_x2 /= norm
        if moment_x2 > 0.0:
            return math.sqrt(moment_x2), "E_potential", norm

    return float("nan"), "unavailable", trapz(n0, y)


def exp_q2_erfc(q: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erfcx  # type: ignore

        return np.asarray(erfcx(q), dtype=float)
    except Exception:
        out = np.empty_like(q, dtype=float)
        flat_q = q.ravel()
        flat_out = out.ravel()
        sqrt_pi = math.sqrt(math.pi)
        for i, val in enumerate(flat_q):
            if val < 26.0:
                flat_out[i] = math.exp(val * val) * math.erfc(val)
            elif val > 0.0:
                inv = 1.0 / val
                inv2 = inv * inv
                flat_out[i] = inv / sqrt_pi * (1.0 - 0.5 * inv2 + 0.75 * inv2 * inv2)
            else:
                flat_out[i] = 1.0
        return out


def sinc_unscaled(x: np.ndarray) -> np.ndarray:
    out = np.ones_like(x, dtype=float)
    mask = np.abs(x) > 1.0e-12
    out[mask] = np.sin(x[mask]) / x[mask]
    return out


def dipolar_kernel(
    kx: float | np.ndarray,
    ky: np.ndarray,
    lambda_param: float,
    alpha_rad: float,
) -> np.ndarray:
    kx_arr = np.asarray(kx, dtype=float)
    ky_arr = np.asarray(ky, dtype=float)
    k2 = kx_arr * kx_arr + ky_arr * ky_arr
    q = np.sqrt(k2 / (2.0 * lambda_param))
    erfc_part = exp_q2_erfc(q)

    h_perp = 2.0 - 3.0 * math.sqrt(math.pi) * q * erfc_part

    denom = math.sqrt(2.0 * lambda_param) * np.sqrt(k2)
    ratio = np.divide(
        kx_arr * kx_arr,
        denom,
        out=np.zeros_like(k2, dtype=float),
        where=denom > 0.0,
    )
    h_parallel = -1.0 + 3.0 * math.sqrt(math.pi) * ratio * erfc_part

    c2 = math.cos(alpha_rad) ** 2
    s2 = math.sin(alpha_rad) ** 2
    return c2 * h_perp + s2 * h_parallel


def explicit_u_weight(kx_grid: np.ndarray, bend_k: float, lx: float) -> np.ndarray:
    arg_minus = 0.5 * (kx_grid - bend_k) * lx
    arg_plus = 0.5 * (kx_grid + bend_k) * lx
    diff = sinc_unscaled(arg_minus) - sinc_unscaled(arg_plus)
    return 0.25 * lx * diff * diff


def explicit_dipolar_effective_kernel(
    k_values: np.ndarray,
    ky: np.ndarray,
    lx: float,
    lambda_param: float,
    alpha_rad: float,
    kx_points: int,
    kx_cutoff_factor: float,
) -> np.ndarray:
    if kx_points < 3:
        raise ValueError("--dipolar-kx-points must be at least 3")
    if kx_cutoff_factor <= 0.0:
        raise ValueError("--dipolar-kx-cutoff-factor must be positive")
    if lx <= 0.0:
        raise ValueError("L_x must be positive for explicit dipolar quadrature")

    if kx_points % 2 == 0:
        kx_points += 1
    k_abs_max = float(np.max(np.abs(k_values))) if k_values.size else 0.0
    kx_max = k_abs_max + kx_cutoff_factor * 2.0 * math.pi / lx
    kx_grid = np.linspace(-kx_max, kx_max, kx_points)
    dkx = float(kx_grid[1] - kx_grid[0])

    kernel = dipolar_kernel(
        kx_grid[:, None],
        ky[None, :],
        lambda_param,
        alpha_rad,
    )
    weights = np.vstack([explicit_u_weight(kx_grid, k, lx) for k in k_values])
    return (weights @ kernel) * (dkx / (2.0 * math.pi))


def compute_density_integrals(y: np.ndarray, n0: np.ndarray) -> dict[str, float | np.ndarray]:
    dy_values = np.diff(y)
    dy = float(np.median(dy_values))
    if not np.allclose(dy_values, dy, rtol=1.0e-5, atol=1.0e-10):
        raise ValueError("Integrated density grid is not uniformly spaced in y")

    sqrt_n0 = np.sqrt(np.maximum(n0, 0.0))
    dn = np.gradient(n0, y, edge_order=2)
    dsqrt = np.gradient(sqrt_n0, y, edge_order=2)
    d2sqrt = np.gradient(dsqrt, y, edge_order=2)

    n_points = n0.size
    length_y = n_points * dy
    ky = 2.0 * math.pi * np.fft.fftfreq(n_points, d=dy)
    n0_tilde = dy * np.fft.fft(n0)
    spectral_weight = ky * ky * np.abs(n0_tilde) ** 2
    spectral_raw = float(np.sum(spectral_weight) / length_y)

    return {
        "i_d2sqrt_sq": trapz(d2sqrt * d2sqrt, y),
        "i_dn_sq": trapz(dn * dn, y),
        "i_sqrt_n_dn_sq": trapz(sqrt_n0 * dn * dn, y),
        "i_dsqrt_sq": trapz(dsqrt * dsqrt, y),
        "i_spectral_raw": spectral_raw,
        "dy": dy,
        "length_y": length_y,
        "ky": ky,
        "spectral_weight": spectral_weight,
    }


def compute_fk(
    y: np.ndarray,
    n0: np.ndarray,
    params: dict[str, float],
    k_values: np.ndarray,
    lx: float,
    alpha_deg: float,
    use_explicit_dipolar_u: bool,
    dipolar_kx_points: int,
    dipolar_kx_cutoff_factor: float,
    integrals: dict[str, float | np.ndarray] | None = None,
) -> np.ndarray:
    if integrals is None:
        integrals = compute_density_integrals(y, n0)

    i_d2sqrt = float(integrals["i_d2sqrt_sq"])
    i_dn = float(integrals["i_dn_sq"])
    i_lhy = float(integrals["i_sqrt_n_dn_sq"])
    i_dsqrt = float(integrals["i_dsqrt_sq"])

    local_bend = (
        0.25 * i_d2sqrt
        + 0.25 * params["g"] * i_dn
        + 0.375 * params["g_LHY"] * i_lhy
    )
    gradient_bend = 0.25 * i_dsqrt

    length_y = float(integrals["length_y"])
    ky = np.asarray(integrals["ky"], dtype=float)
    spectral_weight = np.asarray(integrals["spectral_weight"], dtype=float)

    alpha_rad = math.radians(alpha_deg)
    fk = np.empty_like(k_values, dtype=float)
    phase = k_values * lx
    sinc_term = sinc_unscaled(phase)

    if use_explicit_dipolar_u:
        dipolar_effective = explicit_dipolar_effective_kernel(
            k_values,
            ky,
            lx,
            params["lambda"],
            alpha_rad,
            dipolar_kx_points,
            dipolar_kx_cutoff_factor,
        )
    else:
        dipolar_effective = None

    for idx, k in enumerate(k_values):
        if dipolar_effective is None:
            kernel = dipolar_kernel(k, ky, params["lambda"], alpha_rad)
            dip_int = float(np.sum(spectral_weight * kernel) / length_y)
            dipolar_bend = 0.25 * params["g_dd"] * dip_int
        else:
            dip_int = float(np.sum(spectral_weight * dipolar_effective[idx]) / length_y)
            dipolar_bend = 0.5 * params["g_dd"] * dip_int

        fk[idx] = (
            (1.0 - sinc_term[idx]) * local_bend
            + k * k * (1.0 + sinc_term[idx]) * gradient_bend
            + dipolar_bend
        )

    return fk


def safe_float_label(value: float) -> str:
    return f"{value:.4f}".replace("-", "m").replace(".", "p")


def write_fk_data(
    path: Path,
    k_values: np.ndarray,
    fk: np.ndarray,
    index: int,
    params: dict[str, float],
    lx: float,
    lx_method: str,
    xi_healing: float,
    xi_soliton: float,
    dipolar_method: str,
    dipolar_kx_points: int,
    dipolar_kx_cutoff_factor: float,
) -> None:
    length_scale_um = params["lengthScale_um"]
    header = "\n".join(
        [
            "columns: k[1/ell0] N_Gamma(k)[Hz/um^3] N_Gamma(k)-N_Gamma(0)[Hz/um^3] k*xi_healing k*xi_soliton_width",
            f"index = {index}",
            f"a_s = {params['a_s']:.12e}  # a0",
            f"a_dd = {params['a_dd']:.12e}  # a0",
            f"atomNumber = {params['atomNumber']:.12e}",
            "N_Gamma(k) = atomNumber * frequencyScale_Hz / lengthScale_um^3 * DeltaE_code/(A_code^2 Lx_code)",
            "A^2 L_x conversion factor = lengthScale_um^3",
            f"frequencyScale = {params['frequencyScale']:.12e}  # Hz",
            f"lengthScale = {length_scale_um:.12e}  # um",
            f"g = {params['g']:.12e}",
            f"g_dd = {params['g_dd']:.12e}",
            f"g_LHY = {params['g_LHY']:.12e}",
            f"lambda = {params['lambda']:.12e}",
            f"kappa = {params.get('kappa', float('nan')):.12e}",
            f"dipole_angle_degree = {params.get('dipole_angle_degree', float('nan')):.12e}",
            f"L_x = {lx:.12e}  # ell0",
            f"L_x_um = {lx * length_scale_um:.12e}  # um",
            f"L_x_method = {lx_method}",
            f"xi_healing = {xi_healing:.12e}  # ell0",
            f"xi_healing_um = {xi_healing * length_scale_um:.12e}  # um",
            f"xi_soliton_width = {xi_soliton:.12e}  # ell0",
            f"xi_soliton_width_um = {xi_soliton * length_scale_um:.12e}  # um",
            f"k_at_kxi_equal_1 = {1.0 / xi_healing if xi_healing > 0.0 else float('nan'):.12e}  # 1/ell0",
            f"dipolar_method = {dipolar_method}",
            f"dipolar_kx_points = {dipolar_kx_points}",
            f"dipolar_kx_cutoff_factor = {dipolar_kx_cutoff_factor:.12e}",
            "A = 1",
        ]
    )
    fk_rel = fk - fk[0]
    np.savetxt(
        path,
        np.column_stack((k_values, fk, fk_rel, k_values * xi_healing, k_values * xi_soliton)),
        fmt="%.12e",
        header=header,
    )


def fit_bending_stiffness(
    k_values: np.ndarray,
    fk: np.ndarray,
    fit_kmax: float,
    xi_healing: float,
) -> dict[str, float]:
    fk_rel = fk - fk[0]
    mask = (k_values > 0.0) & (k_values <= fit_kmax)
    if np.count_nonzero(mask) < 2:
        raise ValueError(
            f"Need at least two k points in 0 < k <= {fit_kmax} for stiffness fit"
        )

    k_fit = k_values[mask]
    y_fit = fk_rel[mask]
    matrix = np.column_stack((k_fit * k_fit, k_fit**4))
    c2, c4 = np.linalg.lstsq(matrix, y_fit, rcond=None)[0]
    residual = y_fit - matrix @ np.array([c2, c4])
    rms = float(np.sqrt(np.mean(residual * residual)))
    c2_kxi = c2 / (xi_healing * xi_healing) if xi_healing > 0.0 else float("nan")
    return {
        "stiffness_k": float(c2),
        "stiffness_kxi": float(c2_kxi),
        "quartic_k": float(c4),
        "fit_rms": rms,
        "fit_kmax": fit_kmax,
        "fit_points": float(np.count_nonzero(mask)),
    }


def plot_profile(
    path: Path,
    k_values: np.ndarray,
    fk: np.ndarray,
    a_s: float,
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
    axes[0].set_ylabel(r"$N\Gamma(k)\;[\mathrm{Hz}/\mu\mathrm{m}^3]$")
    axes[0].set_title(
        rf"$a_s={a_s:.2f}\,a_0$" + "\n" +
        rf"$L_x={lx_um:.3f}\,\mu{{\rm m}},\quad \xi={xi_um:.3f}\,\mu{{\rm m}}$",
        pad=7,
    )

    axes[1].plot(k_um_inv, fk - fk[0], lw=1.7, color="tab:orange")
    axes[1].axhline(0.0, color="0.25", lw=0.8)
    axes[1].set_xlabel(r"$k\;(\mu{\rm m}^{-1})$")
    axes[1].set_ylabel(r"$N[\Gamma(k)-\Gamma(0)]\;[\mathrm{Hz}/\mu\mathrm{m}^3]$")
    for ax in axes:
        ax.grid(True, alpha=0.22, lw=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_overview(
    path: Path,
    curves: Iterable[tuple[float, np.ndarray, np.ndarray, float]],
    subtract_f0: bool = False,
    use_kxi: bool = False,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    curves = list(curves)
    fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    for a_s, k_values, fk, xi_healing in curves:
        y_values = fk - fk[0] if subtract_f0 else fk
        x_values = k_values * xi_healing if use_kxi else k_values
        ax.plot(x_values, y_values, lw=1.1, alpha=0.85, label=f"{a_s:.2f}")
    if use_kxi:
        ax.axvline(1.0, color="tab:red", ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel(r"$k\xi$" if use_kxi else r"$k\;(\ell_0^{-1})$")
    ax.set_ylabel(r"$N[\Gamma(k)-\Gamma(0)]\;[\mathrm{Hz}/\mu\mathrm{m}^3]$" if subtract_f0 else r"$N\Gamma(k)\;[\mathrm{Hz}/\mu\mathrm{m}^3]$")
    ax.set_title(
        "Referenced particle-number-scaled bending energy cost vs k xi"
        if use_kxi and subtract_f0
        else "Referenced particle-number-scaled bending energy cost"
        if subtract_f0
        else "Particle-number-scaled bending energy cost"
    )
    ax.grid(True, alpha=0.3)
    if len(curves) <= 12:
        ax.legend(title=r"$a_s/a_0$", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_integral_summary(path: Path, summary: np.ndarray, x_column: int, x_label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    x = summary[:, x_column]
    names = [
        r"$\int dy\,(\partial_y^2\sqrt{n_0})^2$",
        r"$\int dy\,(\partial_y n_0)^2$",
        r"$\int dy\,\sqrt{n_0}(\partial_y n_0)^2$",
        r"$\int dy\,(\partial_y\sqrt{n_0})^2$",
        r"$\int dk_y/(2\pi)\,k_y^2|\tilde n_0|^2$",
    ]
    cols = [8, 9, 10, 11, 12]

    fig, axes = plt.subplots(len(cols), 1, figsize=(7.2, 9.5), sharex=True, constrained_layout=True)
    for ax, col, name in zip(axes, cols, names):
        ax.plot(x, summary[:, col], marker="o", ms=3.0, lw=1.2)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel(x_label)
    fig.savefig(path)
    plt.close(fig)


def plot_healing_summary(path: Path, summary: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    a_s = summary[:, 1]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2), sharex=True, constrained_layout=True)

    axes[0].plot(a_s, summary[:, 26], marker="o", ms=3.0, lw=1.2, label=r"$\xi=1/\sqrt{2\mu}$")
    axes[0].plot(
        a_s,
        summary[:, 15] * summary[:, 24],
        marker="s",
        ms=3.0,
        lw=1.2,
        label=r"$\sqrt{2}\xi$",
    )
    axes[0].set_ylabel(r"length $(\mu{\rm m})$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(a_s, summary[:, 16], marker="o", ms=3.0, lw=1.2)
    axes[1].axhline(1.0, color="tab:red", ls="--", lw=1.0, alpha=0.8)
    axes[1].set_xlabel(r"$a_s\;(a_0)$")
    axes[1].set_ylabel(r"$k_{\max}\xi$")
    axes[1].grid(True, alpha=0.3)

    fig.savefig(path)
    plt.close(fig)


def plot_stiffness_summary(path: Path, stiffness: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_plot_style()
    import matplotlib.pyplot as plt

    a_s = stiffness[:, 1]
    fig, ax_left = plt.subplots(figsize=(4.3, 3.3), constrained_layout=True)
    ax_right = ax_left.twinx()

    left_color = "tab:blue"
    right_color = "tab:red"
    ax_left.plot(
        a_s,
        stiffness[:, 10],
        marker="o",
        ms=2.8,
        lw=1.3,
        color=left_color,
        label=r"$\sigma_2$",
    )
    ax_right.plot(
        a_s,
        stiffness[:, 13],
        marker="s",
        ms=2.4,
        lw=1.2,
        color=right_color,
        label=r"$\sigma_2\xi/(N\mu)$",
    )

    ax_left.set_xlabel(r"$a_s\;(a_0)$")
    ax_left.set_ylabel(r"$\sigma_2\;[\mathrm{Hz}/\mu\mathrm{m}]$", color=left_color)
    ax_right.set_ylabel(r"$\sigma_2\xi/(N\mu)$", color=right_color)
    ax_left.set_yscale("log")
    ax_left.tick_params(axis="y", colors=left_color)
    ax_right.tick_params(axis="y", colors=right_color)
    ax_left.grid(True, which="both", alpha=0.22, lw=0.6)

    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.expanduser().resolve()
    data_dir = (
        args.data_dir.expanduser().resolve()
        if args.data_dir is not None
        else result_dir / DEFAULT_DATA_DIRNAME
    )
    image_dir = (
        args.image_dir.expanduser().resolve()
        if args.image_dir is not None
        else result_dir / DEFAULT_IMAGE_DIRNAME
    )

    if args.num_k < 2:
        raise SystemExit("--num-k must be at least 2")
    if args.k_max <= args.k_min:
        raise SystemExit("--k-max must be larger than --k-min")
    if args.stiffness_fit_kmax <= 0.0:
        raise SystemExit("--stiffness-fit-kmax must be positive")
    if args.dipolar_kx_points < 3:
        raise SystemExit("--dipolar-kx-points must be at least 3")
    if args.dipolar_kx_cutoff_factor <= 0.0:
        raise SystemExit("--dipolar-kx-cutoff-factor must be positive")
    if not result_dir.is_dir():
        raise SystemExit(f"Result directory not found: {result_dir}")

    integrated = indexed_files(result_dir, r"Integrated_Ground_(\d+)\.dat")
    derived = indexed_files(result_dir, r"derived_quantities_(\d+)\.txt")
    energies = indexed_files(result_dir, r"EnergyChemPot_(\d+)\.dat")

    indices = sorted(set(integrated) & set(derived))
    if args.indices is not None:
        wanted = set(args.indices)
        indices = [idx for idx in indices if idx in wanted]
    if not indices:
        raise SystemExit("No matching Integrated_Ground_<index>.dat and derived_quantities_<index>.txt files found")

    data_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_plots:
        image_dir.mkdir(parents=True, exist_ok=True)

    k_values = np.linspace(args.k_min, args.k_max, args.num_k)
    summary_rows = []
    stiffness_rows = []
    overview_curves: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    warnings: list[str] = []

    for index in indices:
        params = parse_derived(derived[index])
        kappa = args.kappa if args.kappa is not None else params.get("kappa", 5.0)
        alpha_deg = (
            args.alpha_deg
            if args.alpha_deg is not None
            else params.get("dipole_angle_degree", 90.0)
        )
        y, n0 = load_line_density(integrated[index])
        energy = parse_energy(energies[index]) if index in energies else None
        lx, lx_method, norm = infer_lx(
            index,
            result_dir,
            y,
            n0,
            energy,
            kappa,
            args.lx,
            args.normalized_lx,
        )
        if not np.isfinite(lx):
            warnings.append(f"index {index}: L_x unavailable; skipped")
            continue
        if energy is not None:
            mu = energy["mu"]
            xi_healing, xi_soliton = healing_lengths_from_mu(mu)
        else:
            mu = float("nan")
            xi_healing = float("nan")
            xi_soliton = float("nan")
        length_scale_um = params["lengthScale_um"]

        integrals = compute_density_integrals(y, n0)
        gamma_code = compute_fk(
            y,
            n0,
            params,
            k_values,
            lx,
            alpha_deg,
            not args.dipolar_long_lx_approx,
            args.dipolar_kx_points,
            args.dipolar_kx_cutoff_factor,
            integrals,
        )
        gamma_scale = params["atomNumber"] * params["frequencyScale"] / (length_scale_um**3)
        fk = gamma_scale * gamma_code
        stiffness = fit_bending_stiffness(k_values, fk, args.stiffness_fit_kmax, xi_healing)
        stiffness_hz_per_um = stiffness["stiffness_k"] * length_scale_um * length_scale_um
        quartic_hz_um = stiffness["quartic_k"] * length_scale_um**4
        mu_hz = mu * params["frequencyScale"] if np.isfinite(mu) else float("nan")
        xi_healing_um = xi_healing * length_scale_um if np.isfinite(xi_healing) else float("nan")
        denom = params["atomNumber"] * mu_hz
        stiffness_xi_over_n_mu = (
            stiffness_hz_per_um * xi_healing_um / denom
            if np.isfinite(stiffness_hz_per_um)
            and np.isfinite(xi_healing_um)
            and np.isfinite(denom)
            and denom != 0.0
            else float("nan")
        )
        a_label = safe_float_label(params["a_s"])
        stem = f"Fk_idx_{index:03d}_as_{a_label}"
        write_fk_data(
            data_dir / f"{stem}.dat",
            k_values,
            fk,
            index,
            params,
            lx,
            lx_method,
            xi_healing,
            xi_soliton,
            "long_Lx_delta_approx" if args.dipolar_long_lx_approx else "explicit_finite_window_u_tilde",
            args.dipolar_kx_points,
            args.dipolar_kx_cutoff_factor,
        )

        if not args.no_plots:
            plot_profile(
                image_dir / f"{stem}.png",
                k_values,
                fk,
                a_s=params["a_s"],
                lx=lx,
                xi_healing=xi_healing,
                length_scale_um=length_scale_um,
            )

        summary_rows.append(
            [
                index,
                params["a_s"],
                lx,
                norm,
                params["g"],
                params["g_dd"],
                params["g_LHY"],
                params["lambda"],
                integrals["i_d2sqrt_sq"],
                integrals["i_dn_sq"],
                integrals["i_sqrt_n_dn_sq"],
                integrals["i_dsqrt_sq"],
                integrals["i_spectral_raw"],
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
                stiffness_hz_per_um,
                quartic_hz_um,
                stiffness["fit_kmax"] / length_scale_um,
                stiffness_xi_over_n_mu,
            ]
        )
        stiffness_rows.append(
            [
                index,
                params["a_s"],
                stiffness["stiffness_k"],
                stiffness["stiffness_kxi"],
                stiffness["quartic_k"],
                stiffness["fit_rms"],
                stiffness["fit_kmax"],
                stiffness["fit_points"],
                xi_healing,
                length_scale_um,
                stiffness_hz_per_um,
                quartic_hz_um,
                stiffness["fit_kmax"] / length_scale_um,
                stiffness_xi_over_n_mu,
            ]
        )
        overview_curves.append((params["a_s"], k_values, fk, xi_healing))

    if not summary_rows:
        raise SystemExit("No F(k) files were written; all profiles were skipped")

    summary = np.array(summary_rows, dtype=float)
    np.savetxt(
        data_dir / "as_vs_Lx.dat",
        summary[:, [0, 1, 2, 25]],
        fmt=["%d", "%.12e", "%.12e", "%.12e"],
        header="columns: index a_s[a0] L_x[ell0] L_x[um]",
    )
    np.savetxt(
        data_dir / "as_vs_Lx_details.dat",
        summary,
        fmt=["%d", *["%.12e"] * (summary.shape[1] - 1)],
        header=(
            "columns: index a_s L_x norm_or_line_norm g g_dd g_LHY lambda "
            "I_d2sqrt_sq I_dn_sq I_sqrt_n_dn_sq I_dsqrt_sq I_spectral_raw "
            "mu xi_healing xi_soliton_width kmax_xi_healing k_at_kxi_equal_1 "
            "stiffness_k stiffness_kxi quartic_k stiffness_fit_rms "
            "stiffness_fit_kmax stiffness_fit_points lengthScale_um L_x_um "
            "xi_healing_um stiffness_Hz_per_um quartic_Hz_um stiffness_fit_kmax_um_inv "
            "stiffness_xi_over_N_mu"
        ),
    )
    np.savetxt(
        data_dir / "density_integrals_vs_as.dat",
        summary[:, [0, 1, 8, 9, 10, 11, 12]],
        fmt=["%d", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e"],
        header=(
            "columns: index a_s "
            "I_d2sqrt_sq=int dy (d2_y sqrt(n0))^2 "
            "I_dn_sq=int dy (d_y n0)^2 "
            "I_sqrt_n_dn_sq=int dy sqrt(n0)*(d_y n0)^2 "
            "I_dsqrt_sq=int dy (d_y sqrt(n0))^2 "
            "I_spectral_raw=int dk_y/(2*pi) k_y^2 |n0_tilde(k_y)|^2"
        ),
    )
    np.savetxt(
        data_dir / "as_vs_healing_length.dat",
        np.column_stack(
            (
                summary[:, 0],
                summary[:, 1],
                summary[:, 13],
                summary[:, 14],
                summary[:, 26],
                summary[:, 15],
                summary[:, 15] * summary[:, 24],
                summary[:, 16],
                summary[:, 17],
            )
        ),
        fmt=["%d", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e", "%.12e"],
        header=(
            "columns: index a_s[a0] mu xi_healing[ell0] xi_healing[um] "
            "xi_soliton_width[ell0] xi_soliton_width[um] "
            "kmax_xi_healing k_at_kxi_equal_1"
        ),
    )
    stiffness_array = np.array(stiffness_rows, dtype=float)
    np.savetxt(
        data_dir / "stiffness_vs_as.dat",
        stiffness_array,
        fmt=["%d", *["%.12e"] * (stiffness_array.shape[1] - 1)],
        header=(
            "columns: index a_s stiffness_k stiffness_kxi quartic_k fit_rms "
            "fit_kmax fit_points xi_healing lengthScale_um stiffness_Hz_per_um "
            "quartic_Hz_um fit_kmax_um_inv stiffness_xi_over_N_mu. stiffness_k is C2 from "
            "N*Gamma(k)-N*Gamma(0)=C2*k^2+C4*k^4 with k in 1/ell0; stiffness_Hz_per_um "
            "is sigma_2 for k in 1/um, with units Hz/um; stiffness_xi_over_N_mu "
            "= sigma_2*xi_healing_um/(atomNumber*mu_Hz)."
        ),
    )

    # Also write compact files for manuscript plotting.
    try:
        a_s_col = stiffness_array[:, 1]
        stiffness_hz_per_um_col = stiffness_array[:, 10]
        stiffness_xi_over_n_mu_col = stiffness_array[:, 13]
        two_col = np.column_stack((a_s_col, stiffness_hz_per_um_col))
        three_col = np.column_stack(
            (a_s_col, stiffness_hz_per_um_col, stiffness_xi_over_n_mu_col)
        )
        np.savetxt(
            data_dir / "stiffness_two_col.dat",
            two_col,
            fmt=["%.12e", "%.12e"],
            header="columns: a_s stiffness_Hz_per_um",
        )
        np.savetxt(
            data_dir / "stiffness_three_col.dat",
            three_col,
            fmt=["%.12e", "%.12e", "%.12e"],
            delimiter="    ",
            header=(
                "columns: a_s[a0]    stiffness_Hz_per_um    "
                "stiffness_xi_over_N_mu=sigma_2*xi_healing_um/(atomNumber*mu_Hz)"
            ),
        )
        np.savetxt(
            data_dir / "stiffness_vs_as_Hz_per_um.dat",
            three_col,
            fmt=["%.12e", "%.12e", "%.12e"],
            delimiter="    ",
            header=(
                "columns: a_s[a0]    stiffness[Hz/um]    "
                "sigma_2_xi_over_N_mu"
            ),
        )
    except Exception:
        # If array shape is unexpected, skip writing the compact files.
        pass

    if not args.no_plots and overview_curves:
        plot_overview(image_dir / "Fk_overview_all_as.png", overview_curves)
        plot_overview(
            image_dir / "Fk_minus_F0_overview_all_as.png",
            overview_curves,
            subtract_f0=True,
        )
        plot_overview(
            image_dir / "Fk_minus_F0_vs_kxi_overview_all_as.png",
            overview_curves,
            subtract_f0=True,
            use_kxi=True,
        )
        plot_integral_summary(image_dir / "density_integrals_vs_as.png", summary, 1, r"$a_s\;(a_0)$")
        plot_integral_summary(image_dir / "density_integrals_vs_index.png", summary, 0, "profile index l")
        plot_healing_summary(image_dir / "healing_length_vs_as.png", summary)
        plot_stiffness_summary(image_dir / "stiffness_vs_as.png", stiffness_array)

    print(f"Processed {len(summary_rows)} profiles")
    print(f"F(k) data written to: {data_dir}")
    if not args.no_plots:
        print(f"Plots written to: {image_dir}")
    print(f"a_s vs L_x written to: {data_dir / 'as_vs_Lx.dat'}")
    print(f"density integrals written to: {data_dir / 'density_integrals_vs_as.dat'}")
    print(f"healing lengths written to: {data_dir / 'as_vs_healing_length.dat'}")
    print(f"stiffness written to: {data_dir / 'stiffness_vs_as.dat'}")
    for warning in warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
