"""Shared colours, dimensions, and typography for the paper figures."""

from seaborn import color_palette

# Plot style

# TeX points per inch; LaTeX lengths and the TeX font sizes of the figure text use this point
TEX_PT_PER_IN = 72.27

# revtex4-2 widths of one column and of the full text, in TeX points
COLUMN_WIDTH_PT = 246
TEXT_WIDTH_PT = 510

# Scale physical sizes and all drawing sizes together before inclusion in LaTeX
FIGSIZE_SCALE = 2.0

# Sizes in points in print
_BASE_FONT_SIZE = 10
_BASE_TICK_LABEL_SIZE = 9
_BASE_LEGEND_SIZE = 9
_BASE_AXES_LINEWIDTH = 0.6
_BASE_TICK_MINOR_WIDTH = 0.5
_BASE_LINE_LINEWIDTH = 0.9
_BASE_MARKEREDGEWIDTH = 0.5
_BASE_GRID_LINEWIDTH = 0.5
# Blank border between the drawn content and the page edge, in inches in print
_BASE_PAGE_PAD_IN = 0.02

# Computer Modern design sizes (pt) of the text, math italic, and math symbol fonts
_CM_DESIGNS = {
    ("OT1", "cmr", "cmr"): (5, 6, 7, 8, 9, 10, 12, 17),
    ("OML", "cmm", "cmmi"): (5, 6, 7, 8, 9, 10, 12),
    ("OMS", "cmsy", "cmsy"): (5, 6, 7, 8, 9, 10),
}


def _printed_size_fonts() -> str:
    """Return font shapes that choose each design by printed size, as in the paper's text."""
    shapes = []
    for (encoding, family, name), designs in _CM_DESIGNS.items():
        shape = "it" if family == "cmm" else "n"
        # Typeset sizes are FIGSIZE_SCALE times the printed sizes
        edges = ["", *(f"{size * FIGSIZE_SCALE:g}" for size in designs[1:]), ""]
        ranges = "".join(
            f"<{low}-{high}>{name}{size}" for low, high, size in zip(edges, edges[1:], designs)
        )
        shapes.append(
            rf"\DeclareFontShape{{{encoding}}}{{{family}}}{{m}}{{{shape}}}{{{ranges}}}{{}}"
        )
    return "\n".join(shapes)


def apply_prd_style() -> None:
    """Apply Computer Modern typography and the shared figure dimensions."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "text.latex.preamble": _printed_size_fonts(),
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
            "grid.linewidth": _BASE_GRID_LINEWIDTH * FIGSIZE_SCALE,
            # One faint dashed style for every grid, major and minor
            "grid.linestyle": "--",
            "grid.alpha": 0.25,
        }
    )


DPI = 150

# Height of a raised superscript, in em, which matplotlib's TeX text extents leave out
_SUPERSCRIPT_RISE_EM = 0.25


def page_size(width_pt: float, height_pt: float) -> tuple[float, float]:
    """Figure size, in inches, of a figure included at width_pt that prints height_pt tall.

    The page is FIGSIZE_SCALE times the printed size, so LaTeX reduces it by exactly 1 / FIGSIZE_SCALE
    and the text prints at the sizes set in apply_prd_style.
    """
    return (FIGSIZE_SCALE * width_pt / TEX_PT_PER_IN, FIGSIZE_SCALE * height_pt / TEX_PT_PER_IN)


def _drawn_texts(fig):
    """Visible texts of the figure, leaving out the labels of ticks outside the axis limits."""
    from matplotlib.text import Text

    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    hidden.update((tick.label1, tick.label2))
    return [
        text
        for text in fig.findobj(Text)
        if text.get_visible() and text.get_text().strip() and text not in hidden
    ]


def _content_extents(fig):
    """Left, bottom, right, and top of the drawn content, in inches, with superscripts included."""
    renderer = fig.canvas.get_renderer()
    box = fig.get_tightbbox(renderer)
    top = box.y1
    for text in _drawn_texts(fig):
        if "^" in text.get_text():
            rise = _SUPERSCRIPT_RISE_EM * text.get_fontsize() / TEX_PT_PER_IN
            top = max(top, text.get_window_extent(renderer).y1 / fig.dpi + rise)
    return box.x0, box.y0, box.x1, top


def fit_to_page(fig, relayout=None, iterations: int = 6) -> None:
    """Move the subplot margins until the drawn content fills the page up to a blank border.

    relayout, if given, is called after each move to place artists anchored to the margins.
    """
    pad = _BASE_PAGE_PAD_IN * FIGSIZE_SCALE
    width, height = fig.get_size_inches()
    for _ in range(iterations):
        fig.canvas.draw()
        left, bottom, right, top = _content_extents(fig)
        params = fig.subplotpars
        fig.subplots_adjust(
            left=params.left - (left - pad) / width,
            right=params.right + (width - pad - right) / width,
            bottom=params.bottom - (bottom - pad) / height,
            top=params.top + (height - pad - top) / height,
        )
        if relayout is not None:
            relayout()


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
