"""Illustrate the two most displaced learned contact positions on the real UO test crop."""

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/element_study"
CASE = "90-330522"
REF = "90-221972"
BG = "#faf9f5"
INK = "#263735"
MUTED = "#506360"
RED = "#b43e37"
MATCH = "#45f0d7"
PRED = "#ffd255"


def native_crop(row):
    img = cv2.imread(str(ROOT / "data/raw/tiles" / row.tile), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(row.tile)
    return img[row.y0 : row.y1, row.x0 : row.x1]


def comma(value, precision=2):
    return f"{value:.{precision}f}".replace(".", ",")


def image_panel(fig, rect, grey):
    ax = fig.add_axes(rect, facecolor=BG)
    ax.imshow(grey, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_axis_off()
    return ax


def overlays(ax, rows, size=48):
    ax.scatter(
        rows.expected_x,
        rows.expected_y,
        marker="+",
        s=size,
        linewidths=1.2,
        color=MATCH,
    )
    ax.scatter(
        rows.observed_x,
        rows.observed_y,
        s=size,
        facecolors="none",
        edgecolors=PRED,
        linewidths=1.0,
    )


def main():
    meta = pd.read_csv(ROOT / "results/uo_study/yolo_manifest.csv").set_index("cell_id")
    obs, ref = native_crop(meta.loc[CASE]), native_crop(meta.loc[REF])
    ref_pts = np.array(json.loads(meta.loc[REF].yolo_centers_at_selected_confidence_xy))
    scores = pd.read_csv(OUT / "site_scores.csv.gz")
    slots = scores[scores.cell_id == CASE].sort_values("slot")
    threshold = json.loads((OUT / "summary.json").read_text())["position_threshold"]
    if len(slots) != 16 or len(ref_pts) != 16 or slots.slot.duplicated().any():
        raise ValueError(
            "This illustrated example must contain 16 distinct contact positions."
        )
    top = slots.dropna(subset=["observed_x", "observed_y", "z"]).nlargest(2, "z")

    fig = plt.figure(figsize=(12.8, 8.9), facecolor=BG)
    fig.text(
        0.055,
        0.947,
        "Проверка отдельных контактов UO",
        fontsize=24,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.908,
        "Одна YOLO находит центры контактов. После совмещения ячейки "
        "каждый центр сравнивается со своей ожидаемой позицией.",
        fontsize=11,
        color=MUTED,
    )
    for x, label, detail in [
        (0.055, "Обучающий эталон", REF),
        (0.292, "Проверяемая ячейка", CASE),
        (0.536, "Два самых больших отклонения", "Фрагменты проверяемой ячейки"),
    ]:
        fig.text(x, 0.848, label, fontsize=14, weight="bold", color=INK)
        fig.text(x, 0.820, detail, fontsize=10, color=MUTED)
    raw_ref = image_panel(fig, [0.047, 0.43, 0.212, 0.37], ref)
    raw_ref.scatter(
        *ref_pts.T, s=34, facecolors="none", edgecolors=PRED, linewidths=0.9
    )
    raw_obs = image_panel(fig, [0.281, 0.43, 0.212, 0.37], obs)
    overlays(raw_obs, slots, size=32)
    for side, r in enumerate(top.itertuples()):
        x, y = (r.expected_x + r.observed_x) / 2, (r.expected_y + r.observed_y) / 2
        raw_obs.annotate(
            str(r.slot),
            (x, y),
            xytext=(8, 6),
            textcoords="offset points",
            color="white",
            fontsize=8,
            weight="bold",
            bbox=dict(
                boxstyle="round,pad=.15", facecolor=INK, edgecolor="none", alpha=0.85
            ),
        )
        zoom = image_panel(fig, [0.536 + side * 0.213, 0.535, 0.190, 0.225], obs)
        zoom.set_xlim(x - 17.5, x + 17.5)
        zoom.set_ylim(y + 17.5, y - 17.5)
        zoom.plot(
            [r.expected_x, r.observed_x],
            [r.expected_y, r.observed_y],
            color="white",
            linewidth=1.0,
            alpha=0.9,
        )
        overlays(zoom, slots.loc[[r.Index]], size=115)
        fig.text(
            0.536 + side * 0.213,
            0.505,
            f"Позиция {r.slot}   ·   {comma(r.residual_px)} пикс.",
            fontsize=10.5,
            weight="bold",
            color=INK,
        )
    symbols = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor="#a07100",
            label="Центр YOLO на снимке",
            markersize=8,
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="+",
            color="#007968",
            label="Ожидаемая позиция",
            markersize=10,
        ),
    ]
    fig.legend(
        handles=symbols,
        loc="center left",
        bbox_to_anchor=(0.531, 0.444),
        frameon=False,
        labelcolor=INK,
        fontsize=10,
        handletextpad=0.4,
    )

    fig.text(
        0.055,
        0.365,
        "Отклонение по каждой позиции",
        fontsize=15,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.334,
        "Оценка учитывает обычный разброс координат для этой позиции.",
        fontsize=10.5,
        color=MUTED,
    )
    chart = fig.add_axes([0.072, 0.132, 0.86, 0.158], facecolor=BG)
    index = np.arange(len(slots))
    local = slots.z.to_numpy()
    chart.bar(
        index,
        local,
        width=0.57,
        color=np.where(slots.slot_alarm.to_numpy() == 1, RED, "#557b76"),
        zorder=3,
    )
    chart.axhline(threshold, color=RED, linestyle=(0, (4, 3)), linewidth=1.3, zorder=4)
    chart.text(
        0.995,
        threshold,
        f"порог {comma(threshold)}",
        transform=chart.get_yaxis_transform(),
        ha="right",
        va="bottom",
        color=RED,
        fontsize=9,
        backgroundcolor=BG,
    )
    chart.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    chart.set_ylim(0, max(np.nanmax(local), threshold) * 1.20)
    chart.set_xlim(-0.68, len(slots) - 0.32)
    chart.set_xticks(index, slots.slot.astype(str))
    chart.set_xlabel("Позиция в эталоне", color=MUTED, fontsize=9)
    chart.tick_params(axis="both", colors=MUTED, labelsize=9, length=0)
    chart.grid(axis="y", color="#deded7", linewidth=0.65, zorder=0)
    chart.spines[["left", "right", "top"]].set_visible(False)
    chart.spines["bottom"].set_color("#aeb6b2")
    fig.text(
        0.055,
        0.058,
        "Координаты отсчитываются от левого верхнего угла вырезки в пикселях "
        "исходного TIFF.",
        color=MUTED,
        fontsize=9,
    )
    fig.text(
        0.055,
        0.032,
        "Кристалл 90 нм   ·   SEM-снимки Puschner и соавт.   ·   Edmond, "
        "DOI 10.17617/3.396Q7I   ·   CC BY 4.0",
        color=MUTED,
        fontsize=9,
    )
    path = ROOT / "output/sem-element-uo.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=145,
        facecolor=BG,
        metadata={"Title": "Проверка отдельных контактов UO"},
    )
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
