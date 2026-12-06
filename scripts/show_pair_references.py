"""Plot actual training exemplars from the released verifier bank with physical IDs."""

from pathlib import Path
import base64
import json
from html import escape
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/pair_study/pair_expanded"
DEST = ROOT / "output/pair-references.png"


def write_gallery(rows, pixels):
    """Single-file offline index of the exact crops, including less frequent GDS types."""
    panels = []
    for name, group in rows.groupby("cell_type", sort=True):
        examples = []
        for i, row in group.sort_values("ref_rank").iterrows():
            blob = BytesIO()
            Image.fromarray(pixels[i]).save(blob, format="PNG")
            png = base64.b64encode(blob.getvalue()).decode("ascii")
            col, line = reversed(row.tile.split("_")[1].split("-")[:2])
            examples.append(
                f'<figure><img src="data:image/png;base64,{png}" alt="Эталон {escape(name)}" '
                f'width="128" height="64"><figcaption>№ {row.ref_rank} · {escape(row.cell_id)}'
                f"<small>Поле {int(col)}, {int(line)}</small></figcaption></figure>"
            )
        panels.append(
            f'<details data-type="{escape(name)}"><summary>{escape(name)} '
            f'<small>Эталонов: {len(group)}</small></summary><div class="examples">'
            + "".join(examples)
            + "</div></details>"
        )
    page = """<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>Банк эталонов SEM</title>
    <style>
    *{box-sizing:border-box}body{max-width:1120px;margin:0 auto;padding:clamp(20px,4vw,48px);
    background:#fbfaf6;color:#18323c;font:16px/1.5 system-ui,sans-serif}
    h1{font-size:clamp(28px,5vw,46px);margin:0 0 8px}p{max-width:810px;margin:0 0 18px}
    label{display:block;font-weight:650}input{font:inherit;width:min(100%,360px);padding:8px 12px;
    margin:5px 0 20px;border:1px solid #728782;border-radius:4px}details{border-top:1px solid #c9d6d1}
    summary{font-weight:700;cursor:pointer;padding:9px 5px;color:#00665e}summary small{font-weight:400;
    color:#456269;padding-left:14px}.examples{display:flex;flex-wrap:wrap;gap:12px;padding:8px 0 17px}
    figure{margin:0}figure img{display:block;image-rendering:pixelated;background:#333}
    figcaption{font-size:12px;margin-top:3px}figcaption small{display:block;color:#50666b}
    footer{margin-top:24px;color:#50666b;font-size:13px}a{color:#00665e}
    </style><main><h1>Банк эталонов SEM</h1>"""
    page += (
        f"<p>{len(rows)} реальных изображений для {rows.cell_type.nunique()} проектных типов. "
        "Раскрой тип, чтобы увидеть его эталоны с разных полей. Размер каждого снимка — 32 × 64 пикселя. "
        "Номер 1 используется в опыте с единственным эталоном.</p>"
        '<label for="find">Найти тип ячейки</label><input id="find" type="search" placeholder="Например, UO">'
        '<p hidden id="none">В банке нет типов с таким именем.</p>' + "".join(panels)
    )
    page += """<footer>Puschner и соавт. · Edmond, 90 нм · CC BY 4.0 ·
    <a href="https://doi.org/10.17617/3.396Q7I">Исходный набор</a></footer></main>
    <script>
    const search=document.getElementById('find'), panels=[...document.querySelectorAll('details')];
    search.addEventListener('input',()=>{
      const q=search.value.trim().toUpperCase();
      for(const panel of panels){panel.hidden=!panel.dataset.type.includes(q); panel.open=!!q&&!panel.hidden;}
      document.getElementById('none').hidden=panels.some(panel=>!panel.hidden);
    });
    </script></html>"""
    (DEST.parent / "reference-bank.html").write_text(page, encoding="utf-8")


def main():
    rows = pd.read_csv(MODEL / "templates.csv")
    state = torch.load(MODEL / "pair_verifier.pt", map_location="cpu", weights_only=True)
    pixels = state["bank_images"].numpy()
    if len(rows) != len(pixels):
        raise ValueError("Reference images and manifest do not match.")
    meta = json.loads((MODEL / "fit_summary.json").read_text())
    # These four GDS types were discussed in the first experiment; choose examples by bank order.
    types = ["UO", "UM", "SW", "FILL_TU"]
    fig = plt.figure(figsize=(13.2, 8), facecolor="#fbfaf6")
    fig.text(
        0.055,
        0.923,
        "С какими эталонами работает вторая сеть",
        size=25,
        weight="bold",
        color="#203642",
    )
    fig.text(
        0.056,
        0.867,
        "Каждая картинка — отдельная реальная ячейка из обучения. Внутри строки показан один проектный тип.",
        size=12,
        color="#465963",
    )
    fig.text(
        0.056,
        0.827,
        "Приведены первые четыре доступных эталона в порядке, записанном в банк.",
        size=11,
        color="#465963",
    )
    for r, name in enumerate(types):
        group = rows[rows.cell_type.eq(name)].sort_values("ref_rank")
        if group.empty:
            raise ValueError(f"No reference for {name}.")
        yy = 0.637 - r * 0.174
        fig.text(0.054, yy + 0.049, name, size=18, weight="bold", color="#006864")
        fig.text(0.055, yy + 0.012, f"В банке: {len(group)}", size=11, color="#445967")
        for j, (ix, row) in enumerate(group.head(4).iterrows()):
            left = 0.205 + 0.195 * j
            ax = fig.add_axes([left, yy, 0.149, 0.122])
            ax.imshow(pixels[ix], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_axis_off()
            field = row.tile.split("_")[1].split("-")
            fig.text(
                left + 0.009,
                yy - 0.021,
                f"{row.cell_id}   ·   поле {int(field[1])},{int(field[0])}",
                size=9,
                color="#334c58",
            )
    fig.text(
        0.055,
        0.050,
        f"Полный банк: {meta['bank_crops']} снимков для {meta['bank_types']} типов. "
        "Координаты полей указаны по номерам столбца и строки в именах TIFF.",
        size=10,
        color="#4b6069",
    )
    fig.text(
        0.055,
        0.023,
        "Puschner и соавт.  ·  Edmond, 90 нм  ·  CC BY 4.0  ·  doi.org/10.17617/3.396Q7I",
        size=9,
        color="#566972",
    )
    DEST.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    write_gallery(rows, pixels)


if __name__ == "__main__":
    main()
