"""Illustrate the measured UO discrepancy from the actual SEM crops, masks and CNN scores."""

import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/uo_study"
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"
WIDTH, HEIGHT = 1700, 1070
PAPER, INK, SOFT = "#fbfaf6", "#162d37", "#465d63"
RULE = "#c8d2cf"
# The three colors encode support of the two measured via masks, rather than SEM intensity.
BG = (20, 43, 53)
QUERY = (67, 208, 221)
REFERENCE = (255, 166, 68)
BOTH = (255, 251, 229)


def canonical(pixels):
    # Both original TIFF cutouts are R180. Match the displayed orientation to the CNN crop.
    return np.ascontiguousarray(np.swapaxes(pixels, 0, 1)[::-1, ::-1])


def overlay(observed_mask, reference_mask, shift):
    # Work on an enlarged grid to preserve the fractional-pixel diagnostic translation.
    scale = 4
    h, w = observed_mask.shape
    obs = cv2.resize((observed_mask > 127).astype(np.uint8), None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST).astype(bool)
    ref = cv2.resize((reference_mask > 127).astype(np.uint8), None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST)
    move = np.float32([[1, 0, shift[0] * scale], [0, 1, shift[1] * scale]])
    ref = cv2.warpAffine(ref, move, (w*scale,h*scale), flags=cv2.INTER_NEAREST).astype(bool)
    rgb = np.full((*obs.shape, 3), BG, dtype=np.uint8)
    rgb[obs] = QUERY
    rgb[ref] = REFERENCE
    rgb[obs & ref] = BOTH
    return Image.fromarray(canonical(rgb))


def number(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", ",")


def main():
    diagnosis = json.loads((DATA / "score_diagnosis.json").read_text())
    alignment = json.loads((DATA / "resolution_alignment.json").read_text())
    with (DATA / "resolution_per_cell.csv").open() as stream:
        measured, = [r for r in csv.DictReader(stream)
                     if r["cell_id"] == diagnosis["cell_id"] and
                     r["template_policy"] == "frozen" and r["level"] == "native"]
    assert measured["cell_id"] == "90-330522" and measured["alarm"] == "1"
    with np.load(DATA / "resolution_panels.npz") as panels:
        query = panels["observed_native_image"]
        reference = panels["frozen_native_image"]
        obs_vias = panels["observed_native_centers"]
        masks = overlay(panels["observed_native_mask"], panels["frozen_native_mask"],
                        alignment["banks"]["frozen"]["reference_to_observed_xy"])
    i = int(measured["cell_id"].split("-")[1])
    sample = np.load(ROOT / "data/full_chip/images.npy", mmap_mode="r")[i]
    assert sample.shape == (32, 64)
    fig = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(fig)

    def label(x, y, string, size=24, color=INK, bold=False):
        font = ImageFont.truetype(str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)
        if x + draw.textlength(string,font=font) > WIDTH - 28:
            raise ValueError(f"Text exceeds the canvas: {string}")
        draw.text((x,y),string,font=font,fill=color,anchor="lt")

    def picture(im, x, y, w, h, method=Image.Resampling.LANCZOS):
        if not isinstance(im, Image.Image):
            im = Image.fromarray(im)
        fig.paste(im.convert("RGB").resize((w,h),method),(x,y))

    def legend(x, y, color, text):
        draw.rounded_rectangle((x,y,x+19,y+19),radius=3,fill=color,outline="#8ba5a6",width=1)
        label(x+28,y,text,19)

    label(53, 39, "Пропущенная подмена на SEM-снимке", 56, bold=True)
    label(55, 119, "Техпроцесс 90 нм   ·   Позиция 90-330522   ·   По проекту здесь ожидается UO", 28, SOFT)
    draw.line((55,172,1645,172),fill=RULE,width=2)
    xs = [55,557,1060]
    for x,title,subtitle in zip(xs, ["Ячейка на кристалле","Обучающий эталон UO","Наложение масок контактов"],
                               [measured["cell_id"],measured["reference_id"],"Совмещение по центрам для иллюстрации"]):
        label(x,200,title,28,bold=True)
        label(x,242,subtitle,22,SOFT)
    panel_y, panel_w, panel_h = 283, 456, 294
    picture(canonical(query),xs[0],panel_y,panel_w,panel_h)
    ref_h = round(reference.shape[1] * panel_w / reference.shape[0])
    picture(canonical(reference),xs[1],panel_y,panel_w,ref_h)
    picture(masks,xs[2],panel_y,panel_w,panel_h)
    # Mark one illustrative offset in the superposition and display its own enlarged fragment.
    match = alignment["banks"]["frozen"]["matches"][0]
    obs_idx = match["observed_index"]
    px, py = obs_vias[obs_idx]
    # Displayed x,y in unscaled canonical coordinates.
    cx, cy = query.shape[0] - 1 - py, query.shape[1] - 1 - px
    half = 17
    bounds = (cx-half,cy-half,cx+half,cy+half)
    box = tuple(round(v*s+offset) for v,s,offset in
                zip(bounds,[panel_w/query.shape[0],panel_h/query.shape[1]]*2,[xs[2],panel_y]*2))
    draw.rectangle(box,outline="#b2c1c4",width=2)
    zoom = masks.crop(tuple(round(a*4) for a in bounds))
    zl, zt, side = 1532, panel_y + 28, 111
    picture(zoom,zl,zt,side,side,Image.Resampling.NEAREST)
    draw.rectangle((zl,zt,zl+side-1,zt+side-1),outline="#a1b7b7",width=2)
    label(zl,zt+side+10,"Сдвиг",19,SOFT)
    label(zl,zt+side+37,f"{number(match['distance_native_px'])} пикс.",19,SOFT)
    # A thin connector is drawn only in the free margin outside the map.
    draw.line((xs[2]+panel_w+1,zt+side//2,zl-1,zt+side//2),fill="#8da3a7",width=2)
    label(xs[0],597,f"{measured['n_vias']} выделенных контактов",22)
    label(xs[1],597,f"{measured['ref_n_vias']} выделенных контактов",22)
    legend(xs[2],598,QUERY,"Только снимок")
    legend(xs[2]+187,598,REFERENCE,"Только эталон")
    legend(xs[2]+378,598,BOTH,"Обе маски")
    label(55,647,f"Ошибка сопоставления по яркости {number(float(measured['image_error']),3)} при пороге 0,123.  "
                 f"Ошибка карты контактов {number(float(measured['via_error']),3)} при пороге 0,006.",26)
    label(55,690,"ChipSuite поднял тревогу при проверке расположения контактов.",28,"#00635d",True)
    draw.line((55,751,1645,751),fill=RULE,width=2)
    label(55,783,"Почему обе CNN пропустили подмену",34,bold=True)
    picture(sample,55,842,236,118,Image.Resampling.NEAREST)
    label(55,971,"Вход обеих CNN, 32 × 64",18,SOFT)
    for x, name, title in [(340,"original_cnn","Исходная CNN"),(990,"expanded_cnn","Расширенная CNN")]:
        result = diagnosis["classification"][name]
        top = next(iter(result["top_three_softmax"]))
        label(x,846,title,27,bold=True)
        runner_up = list(result["top_three_softmax"])[1]
        other = "UO" if top != "UO" else runner_up
        probabilities = result["top_three_softmax"]
        label(x,894,f"Первый выбор — {top} ({number(100*probabilities[top],1)} %).   "
                    f"P({other}) = {number(100*probabilities[other],1)} %.",24)
        label(x,938,f"Тревога при P(UO) ≤ {number(100*result['alarm_if_expected_probability_at_most'])} %.",22,SOFT)
    draw.line((55,1004,1645,1004),fill=RULE,width=2)
    label(55,1027,"SEM-снимки Puschner и соавт. · Edmond · DOI 10.17617/3.396Q7I · CC BY 4.0",20,SOFT)
    out = ROOT / "output/uo-missed-cell.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
