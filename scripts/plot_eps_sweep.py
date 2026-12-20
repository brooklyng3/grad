#!/usr/bin/env python3
"""Plots the epsilon-budget sweep produced by ``--mode eps_sweep``.

Two figures per attack regime:

1. ``asr_vs_eps_{regime}``: conditional ASR against the nominal budget for
   the budgeted methods (FGSM, PGD-50, WGAN 1 draw, untrained WGAN).
2. ``asr_vs_linf_{regime}``: conditional ASR against the *achieved* mean
   L-infinity, including WGAN best-of-k and the unbudgeted references
   (clamp, PGD manifold, trained manifold, feedback refine).

Inputs are the CSVs written by ``run_pipeline.py --mode eps_sweep``. Outputs
are PNG and SVG under ``reports/figures/``.
"""

import argparse
import csv
import os
import re
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

# Palette (validated light-mode categorical order; see docs plan §4.5).
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

SERIES_STYLE = {
    "FGSM": ("#257de0", "o"),
    "PGD-50 (Box)": ("#f47230", "s"),
    "WGAN 1 draw": ("#00b894", "D"),
    "DeepFool bounded": ("#f2a600", "^"),
    "WGAN best-of-k": ("#ee7fac", "v"),
}

REFERENCE_LABELS = {
    "Envelope clamp only": "envelope clamp",
    "PGD manifold": "PGD manifold",
    "Manifold trained": "manifold trained",
    "WGAN 10-step refine": "10-step refine",
}

PLOT1_METHODS = ["FGSM", "PGD-50 (Box)", "WGAN 1 draw", "DeepFool bounded"]
PLOT2_METHODS = PLOT1_METHODS + ["WGAN best-of-k"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "system-ui"],
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "svg.fonttype": "none",
        }
    )


def _load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _budgeted(rows: List[Dict[str, str]], method: str) -> List[Dict[str, float]]:
    points = []
    for row in rows:
        if row["method"] != method or not row["nominal_eps"]:
            continue
        points.append(
            {
                "eps": float(row["nominal_eps"]),
                "asr": float(row["asr_cond_pct"]),
                "linf": float(row["mean_linf"]),
            }
        )
    return sorted(points, key=lambda p: p["eps"])


def _reference_label(method: str) -> Optional[str]:
    """Maps a reference row to a short label, tolerating any refine step count."""
    if method in REFERENCE_LABELS:
        return REFERENCE_LABELS[method]
    match = re.match(r"^WGAN (\d+)-step refine$", method)
    if match:
        return f"{match.group(1)}-step refine"
    return None


def _references(rows: List[Dict[str, str]]) -> List[Dict[str, object]]:
    refs: List[Dict[str, object]] = []
    for row in rows:
        label = _reference_label(row["method"])
        if row["nominal_eps"] or label is None:
            continue
        refs.append(
            {
                "method": row["method"],
                "label": label,
                "asr": float(row["asr_cond_pct"]),
                "linf": float(row["mean_linf"]),
            }
        )
    return refs


def _strip_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    # Lift the baseline away from y = 0 so flat zero-ASR series do not sit on
    # top of the axis spine.
    ax.spines["bottom"].set_position(("outward", 6))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def _plot_series(
    ax: plt.Axes,
    method: str,
    points: List[Dict[str, float]],
    x_key: str,
    label: Optional[str] = None,
) -> None:
    if not points:
        return
    color, marker = SERIES_STYLE[method]
    xs = [p[x_key] for p in points]
    ys = [p["asr"] for p in points]
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=2.0,
        marker=marker,
        markersize=6,
        markeredgecolor=SURFACE,
        markeredgewidth=1.0,
        label=label or method,
        zorder=3,
    )


LABEL_OFFSETS = {
    "FGSM": (10, 2),
    "PGD-50 (Box)": (-10, -8),
    "WGAN 1 draw": (10, -22),
    "DeepFool bounded": (10, 26),
    "WGAN best-of-k": (10, 14),
}

# When every curve sits at 0%, the plot is compressed into a sliver; spread
# the endpoint labels further apart so they remain readable.
FLAT_LABEL_OFFSETS = {
    "FGSM": (10, 4),
    "PGD-50 (Box)": (10, 16),
    "WGAN 1 draw": (10, 28),
    "DeepFool bounded": (10, 40),
    "WGAN best-of-k": (10, -14),
}


def _direct_label(
    ax: plt.Axes,
    method: str,
    point: Dict[str, float],
    text: str,
    x_key: str,
    flat: bool,
) -> None:
    offsets = FLAT_LABEL_OFFSETS if flat else LABEL_OFFSETS
    dx, dy = offsets.get(method, (10, 4))
    alignment = "right" if dx < 0 else "left"
    arrow = None
    if abs(dy) > 8:
        arrow = dict(arrowstyle="-", color=AXIS, linewidth=0.7, shrinkB=3)
    ax.annotate(
        text,
        xy=(point[x_key], point["asr"]),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_SECONDARY,
        ha=alignment,
        va="center",
        arrowprops=arrow,
        annotation_clip=False,
    )


def _legend(ax: plt.Axes) -> None:
    legend = ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.6,
        borderaxespad=0.2,
    )
    for line in legend.get_lines():
        line.set_linewidth(2.0)


def _save(fig: plt.Figure, figures_dir: str, stem: str) -> None:
    os.makedirs(figures_dir, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(
            os.path.join(figures_dir, f"{stem}.{ext}"),
            dpi=200,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_asr_vs_eps(rows: List[Dict[str, str]], regime: str, figures_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _strip_axes(ax)

    all_eps = set()
    budgeted_points = [
        point for method in PLOT1_METHODS for point in _budgeted(rows, method)
    ]
    flat = bool(budgeted_points) and max(p["asr"] for p in budgeted_points) < 2.0
    for method in PLOT1_METHODS:
        points = _budgeted(rows, method)
        if not points:
            continue
        _plot_series(ax, method, points, "eps")
        label_point = max(points, key=lambda point: point["asr"])
        if label_point["asr"] >= 1.0:
            _direct_label(ax, method, label_point, method, "eps", flat)
        all_eps.update(p["eps"] for p in points)

    if not all_eps:
        plt.close(fig)
        return

    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(all_eps))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Nominal L-infinity budget (epsilon)")
    ax.set_ylabel("Conditional ASR (%)")
    # Flat zero-ASR regimes autoscale to a sliver; give the axis enough room
    # that the zero lines and their endpoint labels stay separable.
    top = ax.get_ylim()[1]
    ax.set_ylim(bottom=0, top=max(top, 2.0))
    ax.set_title(
        f"Evasion vs. budget — {regime}",
        loc="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT_PRIMARY,
        pad=30,
    )
    ax.text(
        0.0,
        1.015,
        "Detected evaluation-split packets; ASR_cond is computed only over packets "
        "the defender flagged.",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_SECONDARY,
        va="bottom",
    )
    _legend(ax)
    _save(fig, figures_dir, f"asr_vs_eps_{regime}")


def plot_asr_vs_linf(rows: List[Dict[str, str]], regime: str, figures_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _strip_axes(ax)

    budgeted_points = [
        point for method in PLOT2_METHODS for point in _budgeted(rows, method)
    ]
    flat = bool(budgeted_points) and max(p["asr"] for p in budgeted_points) < 2.0
    for method in PLOT2_METHODS:
        points = _budgeted(rows, method)
        if not points:
            continue
        _plot_series(ax, method, points, "linf")
        # Selective direct labels: only series that separate from the cluster
        # near the origin; the legend identifies the flat low-ASR lines.
        label_point = max(points, key=lambda point: point["asr"])
        if label_point["asr"] >= 1.0:
            _direct_label(ax, method, label_point, method, "linf", flat)

    refs = _references(rows)
    for ref in refs:
        ax.scatter(
            ref["linf"],
            ref["asr"],
            s=42,
            marker="D",
            color=TEXT_SECONDARY,
            edgecolor=SURFACE,
            linewidth=1.0,
            zorder=4,
        )

    # Horizontal reference levels for the near-ceiling unbudgeted attacks
    # (manifold / clamp), in addition to their distortion-keyed markers.
    for level in sorted(
        {round(float(ref["asr"])) for ref in refs if ref["asr"] >= 99.0}
    ):
        ax.axhline(
            level,
            color=AXIS,
            linewidth=0.8,
            linestyle=(0, (3, 3)),
            zorder=1,
        )

    # Label the clustered unbudgeted references with thin leader lines.
    label_offsets = {
        "Envelope clamp only": (-14, -42),
        "PGD manifold": (-14, -26),
        "Manifold trained": (-14, -10),
        "WGAN 10-step refine": (10, 8),
    }
    for ref in refs:
        name = str(ref["label"])
        dx, dy = label_offsets.get(ref["method"], (8, 6))
        ax.annotate(
            name,
            xy=(ref["linf"], ref["asr"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            color=TEXT_SECONDARY,
            ha="right" if dx < 0 else "left",
            va="center",
            arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8, shrinkB=4),
        )

    ax.set_xlabel("Achieved mean L-infinity (normalised units)")
    ax.set_ylabel("Conditional ASR (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    ax.set_title(
        f"Evasion vs. achieved distortion — {regime}",
        loc="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT_PRIMARY,
        pad=30,
    )
    ax.text(
        0.0,
        1.015,
        "Budgeted methods connected across epsilon; diamonds are unbudgeted "
        "references.",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_SECONDARY,
        va="bottom",
    )
    _legend(ax)
    _save(fig, figures_dir, f"asr_vs_linf_{regime}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the epsilon-budget sweep.")
    parser.add_argument("--reports_dir", default="reports")
    parser.add_argument("--figures_dir", default="reports/figures")
    parser.add_argument(
        "--regimes",
        default="scanning,flood",
        help="Comma-separated regimes with eps_sweep_<regime>.csv files.",
    )
    args = parser.parse_args()

    _configure_style()
    for regime in [part.strip() for part in args.regimes.split(",") if part.strip()]:
        path = os.path.join(args.reports_dir, f"eps_sweep_{regime}.csv")
        if not os.path.exists(path):
            print(f"[!] Missing {path}; skipping {regime}.")
            continue
        rows = _load_rows(path)
        plot_asr_vs_eps(rows, regime, args.figures_dir)
        plot_asr_vs_linf(rows, regime, args.figures_dir)
        print(f"[+] Wrote figures for {regime} to {args.figures_dir}")


if __name__ == "__main__":
    main()
