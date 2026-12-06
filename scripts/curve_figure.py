"""Render ROC and precision–recall figures from the two fixed evaluation cohorts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/curve_study"
OUTPUT = ROOT / "output"
INK = "#162c39"
MUTED = "#526671"
GRID = "#dce3e5"
PAPER = "white"
LABELS = {
    "expanded_cnn": "Свёрточная сеть",
    "expanded_pair_multi": "Парная сеть, до 8 эталонов",
    "expanded_combined": "Ансамбль двух сетей",
    "template_sqdiff_shift": "Шаблон со сдвигом",
    "native_frozen": "ChipSuite, фиксированный эталон",
    "hybrid": "Гибрид",
    "rms": "YOLO, среднеквадратичное расстояние",
    "simple_max_px": "YOLO, максимальное смещение",
    "position_score": "YOLO, отклонение по каждой позиции",
}
COLORS = {
    "expanded_cnn": "#4269a5",
    "expanded_pair_multi": "#087e68",
    "expanded_combined": "#ad4f25",
    "template_sqdiff_shift": "#88559c",
    "native_frozen": "#303a42",
    "hybrid": "#bf2966",
    "rms": "#a75b22",
    "perfect": "#007d70",
}
STYLES = {
    "expanded_cnn": (0, (5, 2.5)),
    "expanded_pair_multi": "-",
    "expanded_combined": (0, (7, 2, 1, 2)),
    "template_sqdiff_shift": ":",
    "rms": (0, (5, 2)),
    "perfect": "-",
}
FULL = [
    "expanded_cnn",
    "expanded_pair_multi",
    "expanded_combined",
    "template_sqdiff_shift",
    "native_frozen",
    "hybrid",
]
CONTACT = ["rms", "simple_max_px", "position_score", "native_frozen"]
PERFECT = {"simple_max_px", "position_score", "native_frozen"}


def pct(value):
    percent = value * 100
    if percent == 0:
        return "0"
    if abs(percent - round(percent)) < 1e-8:
        return str(round(percent)) + " %"
    return f"{percent:.3g}".replace(".", ",") + " %"


def number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def compact_path(x, y):
    """Remove repeats and interior horizontal/vertical points without changing a segment."""
    different = np.r_[True, (np.diff(x) != 0) | (np.diff(y) != 0)]
    x, y = x[different], y[different]
    if len(x) <= 2:
        return x, y
    dx, dy = np.diff(x), np.diff(y)
    vertical = (dx[:-1] == 0) & (dx[1:] == 0) & (np.sign(dy[:-1]) == np.sign(dy[1:]))
    horizontal = (dy[:-1] == 0) & (dy[1:] == 0) & (np.sign(dx[:-1]) == np.sign(dx[1:]))
    keep = np.r_[True, ~(vertical | horizontal), True]
    return x[keep], y[keep]


def paths(npz, method):
    rx, ry = compact_path(npz[f"{method}__fpr"], npz[f"{method}__tpr"])
    recall, precision = npz[f"{method}__recall"], npz[f"{method}__precision"]
    # sklearn returns recall in decreasing order. Holding the starting precision on
    # each interval reproduces its non-interpolated average precision exactly.
    px, py = compact_path(np.repeat(recall, 2)[1:], np.repeat(precision, 2)[:-1])
    return (rx, ry), (px, py)


def draw_paths(roc, pr, arrays, method, style, inset=None):
    roc_xy, pr_xy = paths(arrays, method)
    line = dict(
        color=COLORS[style],
        lw=1.9,
        linestyle=STYLES[style],
        solid_capstyle="butt",
        zorder=3,
    )
    roc.plot(*roc_xy, **line)
    pr.plot(*pr_xy, **line)
    if inset is not None:
        inset.plot(*roc_xy, **{**line, "lw": 1.15})


def mark(ax, x, y, color, marker, small=False):
    if np.isfinite(y) and np.isfinite(x):
        ax.plot(
            x,
            y,
            marker=marker,
            markersize=4.8 if small else 7.3,
            markerfacecolor=PAPER,
            markeredgecolor=color,
            markeredgewidth=1.45,
            fillstyle="none" if marker == "+" else "full",
            zorder=7,
            linestyle="none",
            clip_on=False,
        )


def configure(ax, side, full):
    ax.set_facecolor(PAPER)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#aebfc2")
    ax.tick_params(colors=MUTED, labelsize=10, length=3)
    ax.set_xlim(-0.018, 1.022)
    ax.xaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: pct(value)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: pct(value)))
    ax.set_xlabel(
        "Доля ложных тревог" if side == "roc" else "Доля найденных подмен",
        color=INK,
        fontsize=11,
        labelpad=5,
    )
    ax.set_ylabel(
        "Доля найденных подмен" if side == "roc" else "Доля подмен среди тревог",
        color=INK,
        fontsize=11,
        labelpad=5,
    )
    if full and side == "pr":
        ax.set_yscale("symlog", linthresh=0.0001, linscale=0.65)
        ax.set_ylim(-0.000012, 1.22)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.0001, 0.001, 0.01, 0.1, 1]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: pct(value)))
    else:
        ax.set_ylim(-0.03, 1.045)
        ax.yaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
    if side == "roc":
        ax.plot([0, 1], [0, 1], color="#859298", linestyle=(0, (3, 3)), lw=1, zorder=1)


def magnifier(roc):
    inset = roc.inset_axes([0.49, 0.15, 0.46, 0.38], zorder=9)
    inset.set_xlim(-0.00045, 0.020)
    inset.set_ylim(-0.05, 1.09)
    inset.set_xticks([0, 0.01, 0.02], ["0", "1 %", "2 %"])
    inset.set_yticks([0, 0.5, 1], ["0", "50 %", "100 %"])
    inset.tick_params(colors=MUTED, labelsize=7, length=2, pad=2)
    inset.set_title("Низкая доля ложных тревог", fontsize=8.5, color=INK, pad=3)
    inset.grid(color=GRID, lw=0.6)
    for spine in inset.spines.values():
        spine.set_color("#aebfc2")
    return inset


def style_for(method, full):
    if not full and method in PERFECT:
        return "perfect"
    return method


def marker_for(method, full):
    if full:
        return {"native_frozen": "s", "hybrid": "D"}.get(method, "o")
    return {"rms": "s", "native_frozen": "D"}.get(method, "o")


def table(fig, methods, metrics, ops, full):
    headers = ("Метод", "ROC AUC", "AP", "Найдено", "Ложные тревоги", "Точность тревог")
    columns = (0.12, 0.48, 0.57, 0.674, 0.797, 0.92)
    header_y = 0.383
    for i, (x, label) in enumerate(zip(columns, headers)):
        fig.text(
            x,
            header_y,
            label,
            fontsize=10,
            ha="left" if i == 0 else "right",
            color=MUTED,
            weight="bold",
        )
    step = 0.041 if full else 0.053
    for i, method in enumerate(methods, 1):
        row = ops.loc[method]
        y = header_y - step * i
        style = style_for(method, full)
        color = COLORS[style]
        cy = y + 0.005
        if method in metrics.index:
            fig.add_artist(
                Line2D(
                    [0.068, 0.102],
                    [cy, cy],
                    transform=fig.transFigure,
                    lw=2,
                    color=color,
                    linestyle=STYLES[style],
                )
            )
        mark_line = Line2D(
            [0.085],
            [cy],
            transform=fig.transFigure,
            marker=marker_for(method, full),
            markerfacecolor=PAPER,
            markeredgecolor=color,
            markeredgewidth=1.25,
            markersize=6.5,
            linestyle="none",
        )
        fig.add_artist(mark_line)
        fig.text(columns[0], y, LABELS[method], color=INK, fontsize=10.4)
        scores = (
            [
                number(metrics.loc[method, "roc_auc"], 3),
                number(metrics.loc[method, "average_precision"], 4),
            ]
            if method in metrics.index
            else ["—", "—"]
        )
        total = int(row.tp + row.fn)
        precision = pct(row.precision) if np.isfinite(row.precision) else "—"
        values = [
            *scores,
            f"{int(row.tp)} из {total}",
            f"{int(row.fp):,}".replace(",", " "),
            precision,
        ]
        for x, val in zip(columns[1:], values):
            fig.text(x, y, val, color=INK, ha="right", fontsize=10.4)
    for y in [header_y - 0.012, header_y - step * len(methods) - 0.017]:
        fig.add_artist(
            Line2D(
                [0.066, 0.925], [y, y], transform=fig.transFigure, lw=0.7, color=GRID
            )
        )


def figure(group, booklet):
    full = group == "full"
    metrics = pd.read_csv(DATA / f"{group}_metrics.csv").set_index("method")
    ops = pd.read_csv(DATA / f"{group}_operating.csv").set_index("method")
    with np.load(DATA / f"{group}_curves.npz") as archive:
        arrays = dict(archive)
    methods = FULL if full else CONTACT
    npos = int(ops.iloc[0].tp + ops.iloc[0].fn)
    nneg = int(ops.iloc[0].fp + ops.iloc[0].tn)
    prevalence = npos / (npos + nneg)

    fig = plt.figure(figsize=(12.45, 8.45), facecolor=PAPER)
    fig.text(
        0.063,
        0.948,
        "Обнаружение подмен на кристалле" if full else "Сравнение контактов ячейки UO",
        fontsize=25,
        color=INK,
        weight="bold",
    )
    desc = (
        "6 известных подмен и 160 354 обычные функциональные ячейки на общих для методов позициях."
        if full
        else "1 известная подмена и 60 обычных ячеек UO одной ориентации. Все методы проверены на одной выборке."
    )
    fig.text(0.064, 0.902, desc, fontsize=12, color=MUTED)
    roc = fig.add_axes([0.088, 0.507, 0.375, 0.295])
    pr = fig.add_axes([0.565, 0.507, 0.375, 0.295])
    for ax, side, title in [(roc, "roc", "ROC"), (pr, "pr", "Precision–Recall")]:
        configure(ax, side, full)
        ax.set_title(
            title, fontsize=15, fontweight="bold", color=INK, loc="left", pad=10
        )
    inset = magnifier(roc) if full else None
    pr.axhline(prevalence, color="#7b858b", lw=1.2, linestyle=(0, (3, 3)), zorder=4)
    drawn = set()
    for method in methods:
        style = style_for(method, full)
        if method in metrics.index:
            if style == "perfect":
                assert np.isclose(metrics.loc[method, "roc_auc"], 1) and np.isclose(
                    metrics.loc[method, "average_precision"], 1
                )
            if style not in drawn:
                draw_paths(roc, pr, arrays, method, style, inset)
                drawn.add(style)
        row = ops.loc[method]
        marker = marker_for(method, full)
        color = COLORS[style]
        mark(roc, row.fpr, row.recall, color, marker)
        if inset is not None:
            if row.fpr <= 0.02:
                mark(inset, row.fpr, row.recall, color, marker, True)
        mark(pr, row.recall, row.precision, color, marker)
    table(fig, methods, metrics, ops, full)
    if full:
        notes = [
            "Маркеры показывают рабочие пороги. Для ChipSuite и гибрида на общей выборке сохранены бинарные решения.",
            "Пунктир на ROC — случайное ранжирование, на PR — доля подмен (0,00374 %). Шкала точности логарифмическая выше 0,01 %.",
        ]
    else:
        notes = [
            "Бирюзовая кривая общая для ChipSuite и двух поконтактных оценок YOLO. Маркеры показывают решения при рабочих порогах.",
            "У среднеквадратичного расстояния нет тревог при рабочем пороге, поэтому точность тревог не определена.",
            "Пунктир на ROC — случайное ранжирование, на PR — доля подмен (1,64 %). Метрики зависят здесь от ранга одной подмены.",
        ]
    fy = 0.074 if full else 0.103
    for j, note in enumerate(notes):
        fig.text(0.065, fy - 0.026 * j, note, color=MUTED, fontsize=9.4)
    name = "sem-chip-curves" if full else "sem-contact-curves"
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=180, facecolor=PAPER)
    booklet.savefig(fig, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.unicode_minus": False, "pdf.fonttype": 42}
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "pdf").mkdir(exist_ok=True, parents=True)
    with PdfPages(
        OUTPUT / "pdf/sem-roc-pr.pdf",
        metadata={"Title": "ROC и Precision–Recall на SEM-снимках"},
    ) as booklet:
        for cohort in ("contact", "full"):
            figure(cohort, booklet)
