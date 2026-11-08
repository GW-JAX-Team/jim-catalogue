#!/usr/bin/env python3
"""Shared colours, dimensions, and typography for the paper figures."""

from seaborn import color_palette

# Plot style

# Single-column width of the revtex4-2 twocolumn draft, in inches (the standard APS/PRD column
# width, 246pt).
COLUMN_WIDTH_IN = 3.4

# Scale physical sizes and all drawing sizes together before inclusion in LaTeX.
FIGSIZE_SCALE = 2.0

# Shared figure size (in inches, before FIGSIZE_SCALE) for the paper's single-\linewidth figures —
# same dimensions for every script, so their final on-page size (width *and* height) matches
# exactly.
FIGSIZE = (COLUMN_WIDTH_IN * FIGSIZE_SCALE, COLUMN_WIDTH_IN * FIGSIZE_SCALE * 5 / 6)

# Sizes in points at the final single-column width.
_BASE_FONT_SIZE = 10
_BASE_TICK_LABEL_SIZE = 9
_BASE_LEGEND_SIZE = 6
_BASE_AXES_LINEWIDTH = 0.6
_BASE_TICK_MINOR_WIDTH = 0.4
_BASE_LINE_LINEWIDTH = 0.9
_BASE_MARKEREDGEWIDTH = 0.4


def apply_prd_style() -> None:
    """Apply Computer Modern typography and the shared figure dimensions."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": _BASE_FONT_SIZE * FIGSIZE_SCALE,
            "axes.labelsize": _BASE_FONT_SIZE * FIGSIZE_SCALE,
            "axes.titlesize": _BASE_FONT_SIZE * FIGSIZE_SCALE,
            "xtick.labelsize": _BASE_TICK_LABEL_SIZE * FIGSIZE_SCALE,
            "ytick.labelsize": _BASE_TICK_LABEL_SIZE * FIGSIZE_SCALE,
            "legend.fontsize": _BASE_LEGEND_SIZE * FIGSIZE_SCALE,
            "axes.linewidth": _BASE_AXES_LINEWIDTH * FIGSIZE_SCALE,
            "xtick.major.width": _BASE_AXES_LINEWIDTH * FIGSIZE_SCALE,
            "ytick.major.width": _BASE_AXES_LINEWIDTH * FIGSIZE_SCALE,
            "xtick.minor.width": _BASE_TICK_MINOR_WIDTH * FIGSIZE_SCALE,
            "ytick.minor.width": _BASE_TICK_MINOR_WIDTH * FIGSIZE_SCALE,
            "lines.linewidth": _BASE_LINE_LINEWIDTH * FIGSIZE_SCALE,
            "lines.markeredgewidth": _BASE_MARKEREDGEWIDTH * FIGSIZE_SCALE,
        }
    )


DPI = 150

_palette = color_palette("colorblind")
COLORS = {
    "flowmc": _palette[0],
    "blackjax-ns-aw": _palette[2],
    "blackjax-smc": _palette[1],
    "blackjax-nss": _palette[4],
    "bilby": _palette[7],
}

SAMPLER_NAMES = {
    "flowmc": r"\textsc{flowMC}",
    "blackjax-ns-aw": r"NS AW",
    "blackjax-smc": r"SMC",
    "blackjax-nss": r"NSS",
    "bilby": r"\textsc{dynesty}",
}

MARKERS = {
    1: "o",
    2: "^",
    3: "s",
}

PARAM_LABELS = {
    "chirp_mass": r"$\mathcal{M}$",
    "mass_ratio": r"$q$",
    "a_1": r"$a_1$",
    "a_2": r"$a_2$",
    "tilt_1": r"$\theta_1$",
    "tilt_2": r"$\theta_2$",
    "phi_jl": r"$\phi_{JL}$",
    "phi_12": r"$\phi_{12}$",
    "theta_jn": r"$\theta_{JN}$",
    "luminosity_distance": r"$d_L$",
    "ra_or_azimuth": r"$\alpha / \epsilon$",
    "dec_or_zenith": r"$\delta / \kappa$",
    "time": r"$t_c/t_\mathrm{IFO}$",
    "phase": r"$\phi$",
    "psi": r"$\psi$",
    "logL": r"$\log\mathcal{L}$",
}

WF_LABELS = {
    "IMRPhenomXAS": "XAS",
    "IMRPhenomPv2": "Pv2",
    "IMRPhenomPv2_PM": "Pv2 (PM)",
    "IMRPhenomXPHM": "XPHM",
}

WF_ORDER = ["IMRPhenomXAS", "IMRPhenomPv2_PM", "IMRPhenomPv2", "IMRPhenomXPHM"]

WF_FNAME = {
    "IMRPhenomXAS": "XAS",
    "IMRPhenomPv2": "Pv2",
    "IMRPhenomPv2_PM": "Pv2PM",
    "IMRPhenomXPHM": "XPHM",
}
