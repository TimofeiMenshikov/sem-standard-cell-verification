"""Generate the offline Russian-language full-chip comparison from the measured tables."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from full_chip_compare import METHODS, OUT, ROOT


def draw_comparison(df):
    results = df.query("task == 'functional' and area == 'fresh' and support == 'common'").set_index("method")
    labels = {"native_online":"ChipSuite, штатный обход", "native_frozen":"ChipSuite, обучающие эталоны",
              "template_sqdiff_shift":"Шаблон со сдвигом, 32 × 64", "original_mlp":"Полносвязная сеть",
              "original_cnn":"Свёрточная сеть, 61 тип", "expanded_cnn":"Свёрточная сеть, 116 типов",
              "expanded_pair_multi":"Парная сеть, до 8 эталонов", "expanded_combined":"Две сети вместе"}
    comparison = results.loc[list(labels)]
    if comparison.nominal_scored.nunique() != 1 or comparison.positives_scored.min() != 6:
        raise ValueError("The reference figure requires a common cohort and six known cases.")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.3), sharey=True,
                                      gridspec_kw={"width_ratios":[1,1.8]})
    fig.subplots_adjust(left=.29, right=.935, top=.80, bottom=.16, wspace=.28)
    colors = ["#324e64" if k.startswith("native") else "#92603e" if k.startswith("template") else "#187453"
              for k in labels]
    y = np.arange(len(labels))
    for ax, values in [(left, comparison.tp.to_numpy()),(right, comparison.fp.to_numpy())]:
        for side in ["top","right","left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#8b9b97")
        ax.tick_params(axis="both", length=0, pad=5, labelsize=10)
        ax.grid(axis="x", color="#dce4df", linewidth=.7, zorder=0)
        positions = values if ax is left else np.log10(values+1)
        ax.hlines(y, 0, positions, color=colors, linewidth=2, zorder=2)
        ax.scatter(positions, y, color=colors, s=38, zorder=3)
        for pos, ypos, value in zip(positions, y, values):
            ax.annotate(f"{int(value):,}".replace(","," "), (pos,ypos),
                        xytext=(7,0), textcoords="offset points", va="center",fontsize=10,color="#162c26")
    left.set_yticks(y,list(labels.values()))
    left.invert_yaxis()
    left.set(xticks=[0,2,4,6], xlim=(-.2,7.15), title="Найдено из 6 подмен")
    cap = np.ceil(np.log10(max(comparison.fp)+1))
    ticks = [0]+[10**i for i in range(1,int(cap)+1)]
    right.set(xticks=np.log10(np.array(ticks)+1),xticklabels=[f"{v:,}".replace(","," ") for v in ticks],
              xlim=(-.10, max(np.log10(max(comparison.fp)+1)+.65,cap+.07)),title="Ложные тревоги")
    right.set_xlabel("Логарифмическая шкала",fontsize=9)
    fig.text(.035,.95,"Проверка функциональных ячеек кристалла 90 нм",fontsize=18,weight="bold")
    n = f"{int(comparison.nominal_scored.iloc[0]):,}".replace(","," ")
    fig.text(.035,.89,f"Одни и те же {n} обычных ячеек и 6 известных подмен вне полей обучения и валидации.",
             fontsize=10)
    fig.text(.035,.03,"Рабочие пороги зафиксированы до обхода кристалла. Каждый физический экземпляр учтён один раз.",
             fontsize=9,color="#456058")
    fig.savefig(ROOT / "output/sem-full-chip-comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    df = pd.read_csv(OUT / "comparison.csv")
    draw_comparison(df)
    cases = pd.read_csv(OUT / "known_cases.csv", keep_default_na=False)
    rows = pd.read_csv(ROOT / "data/full_chip/cells.csv.gz",
                       usecols=["is_filler","fresh","new_area","cell_type"], keep_default_na=False)
    coverage = json.loads((ROOT / "data/full_chip/provenance.json").read_text())
    payload = json.dumps({
        "rows": json.loads(df.to_json(orient="records")),
        "cases": json.loads(cases.replace("", None).to_json(orient="records")),
        "methods": METHODS,
    }, ensure_ascii=False, allow_nan=False)
    source = (Path(__file__).with_name("full_chip_report.html")).read_text()
    content = (source.replace("__RECORDS__", payload)
               .replace("__COUNT__", f"{len(rows):,}".replace(",", " "))
               .replace("__FRESH__", f"{int(rows.fresh.sum()):,}".replace(",", " "))
               .replace("__FIELDS__", str(coverage["primary_fields"]))
               .replace("__STITCHED__", f"{coverage['stitched_crops']:,}".replace(",", " ")))
    (ROOT / "output/sem-full-chip.html").write_text(content)


if __name__ == "__main__":
    main()
