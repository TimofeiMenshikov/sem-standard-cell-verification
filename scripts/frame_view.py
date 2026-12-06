"""Show the original and the predicted cell windows at the native SEM pixel scale."""

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
PREDICTIONS = ROOT / "results/frame_study/frame_predictions.csv.gz"
UO = "90-330522"
FRAMES = {
    "gds": ("", "Рамка GDS", "#e4ae49", (0, (6, 4))),
    "cat": ("pred_", "CatBoost", "#26cb9a", "solid"),
    "chip": ("target_", "ChipSuite", "#b696ff", (0, (2, 3))),
}


def read_cases(predictions):
    with (ROOT / "data/confirmed_cases.csv").open() as stream:
        known = {
            r["cell_id"]: r
            for r in csv.DictReader(stream)
            if r["change_kind"] == "functional"
        }
    cases = []
    with gzip.open(predictions, "rt") as stream:
        for r in csv.DictReader(stream):
            if r["cell_id"] not in known:
                continue
            if int(r["known_change"]) != 1 or r["split"] != "test":
                raise ValueError(f"{r['cell_id']} is not a held-out known case")
            image = cv2.imread(
                str(ROOT / "data/raw/tiles" / r["tile"]), cv2.IMREAD_GRAYSCALE
            )
            if image is None:
                raise FileNotFoundError(r["tile"])
            height, width = image.shape
            boxes = {}
            for name, (prefix, _, _, _) in FRAMES.items():
                box = [int(r[prefix + key]) for key in ("x0", "y0", "x1", "y1")]
                x0, y0, x1, y1 = box
                if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
                    raise ValueError(f"Outside image: {r['cell_id']} {name} {box}")
                boxes[name] = box
            x0 = max(0, min(b[0] for b in boxes.values()) - 54)
            y0 = max(0, min(b[1] for b in boxes.values()) - 46)
            x1 = min(width, max(b[2] for b in boxes.values()) + 54)
            y1 = min(height, max(b[3] for b in boxes.values()) + 46)
            # All coordinates in the viewer refer to the embedded full-resolution patch.
            for name, (left, top, right, bottom) in boxes.items():
                boxes[name] = [left - x0, top - y0, right - x0, bottom - y0]
            markers = []
            if r["cell_id"] == UO:
                info = known[UO]
                alignment = json.loads(
                    (ROOT / "results/uo_study/resolution_alignment.json").read_text()
                )
                if r["tile"] == info["tile"] == alignment["observed_native_tile"]:
                    matches = sorted(
                        alignment["banks"]["frozen"]["matches"],
                        key=lambda p: p["distance_native_px"],
                        reverse=True,
                    )
                    for m in matches[:2]:
                        cx, cy = m["observed_xy"]
                        rx, ry = m["aligned_reference_xy"]
                        # Pixel centers in OpenCV are integers. The SVG image starts at its pixel edge.
                        markers.append(
                            [
                                int(info["paper_patch_x"]) + cx - x0 + 0.5,
                                int(info["paper_patch_y"]) + cy - y0 + 0.5,
                                int(info["paper_patch_x"]) + rx - x0 + 0.5,
                                int(info["paper_patch_y"]) + ry - y0 + 0.5,
                                m["distance_native_px"],
                            ]
                        )
            patch = image[y0:y1, x0:x1].copy()
            ok, png = cv2.imencode(".png", patch)
            if not ok or not np.array_equal(
                cv2.imdecode(png, cv2.IMREAD_GRAYSCALE), patch
            ):
                raise ValueError("Lossless crop check failed")
            cases.append(
                dict(
                    id=r["cell_id"],
                    type=r["cell_type"],
                    orientation=r["orientation"],
                    tile=r["tile"],
                    origin=[x0, y0],
                    w=x1 - x0,
                    h=y1 - y0,
                    boxes=boxes,
                    markers=markers,
                    png=base64.b64encode(png).decode("ascii"),
                )
            )
    if sorted(x["id"] for x in cases) != sorted(known):
        raise ValueError("Expected exactly the six published functional cases")
    return sorted(cases, key=lambda x: (x["id"] != UO, x["type"]))


def static_figure(case, outfile):
    data = cv2.imdecode(
        np.frombuffer(base64.b64decode(case["png"]), dtype="uint8"),
        cv2.IMREAD_GRAYSCALE,
    )
    pred = case["boxes"]["cat"]
    x0, y0, x1, y1 = pred
    cut = data[y0:y1, x0:x1]
    fig = plt.figure(figsize=(9.0, 6), facecolor="#faf9f5")
    fig.text(
        0.055,
        0.951,
        f"Уточнение рамки ячейки {case['type']}",
        color="#182c2c",
        fontsize=22,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.056,
        0.885,
        f"Кристалл 90 нм   ·   Ячейка {case['id']}   ·   Исходные пиксели SEM",
        fontsize=10.4,
        color="#50625e",
    )
    axes = [
        fig.add_axes((0.075, 0.215, 0.403, 0.572)),
        fig.add_axes((0.534, 0.215, 0.34, 0.572)),
    ]
    for ax, title in zip(axes, ("Границы на снимке", "Вырезка CatBoost")):
        ax.set_title(title, fontsize=12, color="#263f3b", pad=10, fontweight="bold")
        ax.axis("off")
    axes[0].imshow(
        data,
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
        extent=(0, case["w"], case["h"], 0),
    )
    for name in ("cat", "gds", "chip"):
        left, top, right, bottom = case["boxes"][name]
        _, _, color, style = FRAMES[name]
        axes[0].add_patch(
            Rectangle(
                (left, top),
                right - left,
                bottom - top,
                fill=False,
                lw=1.6,
                edgecolor=color,
                linestyle=style,
            )
        )
    axes[0].set(xlim=(0, case["w"]), ylim=(case["h"], 0))
    axes[1].imshow(
        cut,
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
        extent=(x0, x1, y1, y0),
    )
    for x, y, _, _, _ in case["markers"]:
        if x0 <= x < x1 and y0 <= y < y1:
            axes[1].add_patch(
                Circle((x, y), 10, edgecolor="#ffd85c", fill=False, lw=1.15)
            )
    for ax, key in zip(axes, ("gds", "cat")):
        left, top, right, bottom = case["boxes"][key]
        position = ax.get_position()
        fig.text(
            (position.x0 + position.x1) / 2,
            0.188,
            f"{FRAMES[key][1]} · {right - left} × {bottom - top} пикс.",
            ha="center",
            fontsize=9,
            color="#445a55",
        )
    labels, handles = [], []
    for _, label, color, style in FRAMES.values():
        handles.append(Line2D([], [], lw=2, color=color, linestyle=style))
        labels.append(label)
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.50, 0.143),
        ncol=3,
        frameon=False,
        handlelength=2.2,
        columnspacing=2,
        fontsize=10,
    )
    if case["markers"]:
        fig.text(
            0.5,
            0.085,
            "Кружками отмечены два контакта из отдельной проверки геометрии.",
            ha="center",
            fontsize=9.4,
            color="#445a55",
        )
    fig.text(
        0.5,
        0.033,
        "Снимок Puschner и соавт. · Edmond · DOI 10.17617/3.396Q7I · CC BY 4.0",
        ha="center",
        fontsize=7.6,
        color="#566863",
    )
    fig.savefig(outfile, dpi=175)
    plt.close(fig)


HTML = r"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Рамки ячеек на SEM-снимках</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f6f1;color:#1c302c;font:16px/1.45 Inter,system-ui,sans-serif}
main{max-width:1230px;margin:auto;padding:36px 32px 32px}h1{font-size:clamp(28px,4vw,47px);letter-spacing:-.05em;line-height:1.04;margin:0 0 12px}
h2{font-size:1.08rem;line-height:1.4;margin:0}.subtitle,.meta,footer{color:#51645c}.subtitle{margin:0 0 24px}
.toolbar{border-block:1px solid #cdd7cb;display:flex;align-items:center;gap:14px 29px;flex-wrap:wrap;padding:16px 0}
fieldset{padding:0;border:0;margin:0;min-width:0}.label,legend{font-size:.77rem;color:#44594d;font-weight:650;margin-bottom:5px;padding:0}
select{font:inherit;background:#fcfcf8;color:#21392f;border:1px solid #98a89b;padding:6px 9px;border-radius:4px;max-width:100%}
.toggle{white-space:nowrap;display:inline-flex;align-items:center;gap:6px;margin-right:12px;cursor:pointer;font-size:.92rem}
input{accent-color:#147d58}.swatch{display:inline-block;width:19px;border-top:3px solid}.swatch.gds{border-color:#b07a20;border-top-style:dashed}
.swatch.cat{border-color:#16845c}.swatch.chip{border-color:#8764be;border-top-style:dotted}
.panels{display:grid;grid-template-columns:1fr 1.08fr;gap:18px;margin-top:20px}.panel{min-width:0}.bar{min-height:44px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:0 0 8px}
.stage{height:clamp(380px,52vw,594px);background:#19221f;border-radius:3px;overflow:auto;position:relative;scrollbar-color:#87988f #25352e}
.overview{display:flex;align-items:center;justify-content:center;padding:12px}.overview svg{width:100%;height:100%}
svg{display:block}.detail{image-rendering:pixelated}.detailWrap{display:grid;min-width:100%;min-height:100%;width:max-content;place-items:center}
.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.controls label{font-size:.82rem;color:#506253}
.controls select{font-size:.86rem;padding:4px 5px}
.focus{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-top:8px}.focus[hidden]{display:none}
.focus button{background:#e8f0e9;border:1px solid #99ae9d;border-radius:4px;color:#234833;font:inherit;font-size:.81rem;padding:4px 8px;cursor:pointer}
.focus small{font-size:.82rem;color:#445a4c}
.meta{margin:8px 0 0;font-size:.85rem;font-variant-numeric:tabular-nums}.hint{margin:12px 0 0;font-size:.85rem}.file{overflow-wrap:anywhere}
footer{border-top:1px solid #cdd7cb;padding-top:12px;margin:17px 0 0;font-size:.82rem}a{color:#186f50}
@media(max-width:710px){main{padding:24px 14px}.panels{grid-template-columns:1fr}.stage{height:415px}.toolbar{gap:12px}.panels{gap:15px}.overview{height:370px}}
</style>
<main><header><h1>Рамки ячеек на SEM-снимках</h1>
<p class="subtitle">Шесть известных функциональных подмен на кристалле 90 нм. Линии показывают границы вырезки в исходном TIFF.</p></header>
<div class="toolbar"><div><div class="label"><label for="case">Позиция и проектный тип</label></div><select id="case"></select></div>
<fieldset><legend>Рамки на снимке</legend>
<label class="toggle"><input id="gds" type="checkbox" checked><i class="swatch gds"></i>GDS</label>
<label class="toggle"><input id="cat" type="checkbox" checked><i class="swatch cat"></i>CatBoost</label>
<label class="toggle"><input id="chip" type="checkbox"><i class="swatch chip"></i>ChipSuite</label></fieldset>
<fieldset id="markControl"><legend>Детали UO</legend><label class="toggle"><input id="marks" type="checkbox" checked>Два смещённых контакта</label></fieldset></div>
<section class="panels"><div class="panel"><div class="bar"><h2>Положение рамок</h2></div>
<div class="stage overview"><svg xmlns="http://www.w3.org/2000/svg" id="overview" role="img" aria-label="Исходный снимок с границами вырезок"></svg></div>
<p class="meta file" id="tile"></p></div>
<div class="panel"><div class="bar"><h2>Вырезка</h2><div class="controls"><label for="crop">Рамка</label>
<select id="crop"><option value="cat">CatBoost</option><option value="gds">GDS</option><option value="chip">ChipSuite</option></select>
<label for="zoom">Масштаб</label><select id="zoom"><option value="1">1×</option><option value="2" selected>2×</option><option value="3">3×</option><option value="4">4×</option></select></div></div>
<div class="stage" id="scroll" tabindex="0" aria-label="Вырезка с прокруткой"><div class="detailWrap"><svg xmlns="http://www.w3.org/2000/svg" class="detail" id="detail" role="img" aria-label="Увеличенная вырезка"></svg></div></div><p class="meta" id="size"></p>
<div class="focus" id="focus"><small>Увеличить контакт до 4×</small><button type="button" id="point0"></button><button type="button" id="point1"></button></div></div></section>
<p class="hint" id="markerKey">На UO жёлтый кружок показывает центр на снимке, голубой крест — положение соответствующего центра на совмещённом эталоне UO. Координаты получены отдельной проверкой контактов.</p>
<p class="hint">В режиме 1× один пиксель TIFF занимает один экранный CSS-пиксель. При увеличении вырезку можно прокручивать.</p>
<footer>Серые уровни сохранены из исходного TIFF. Координаты отсчитываются от его левого верхнего угла. Источник снимков — Puschner и соавт., CC BY 4.0. <a href="https://doi.org/10.17617/3.396Q7I">Набор данных Edmond</a></footer></main>
<script type="application/json" id="dataset">__DATA__</script>
<script>
"use strict";
const cases=JSON.parse(document.getElementById("dataset").textContent);
const get=id=>document.getElementById(id);
const choice=get("case"), overview=get("overview"), detail=get("detail"), scroll=get("scroll");
const styles={gds:["#edb444","8 6"],cat:["#26d5a2",""],chip:["#c5a1ff","2 4"]};
for(const c of cases){const o=new Option(c.id+" · "+c.type,c.id);choice.add(o);}
function node(name,attrs){const el=document.createElementNS("http://www.w3.org/2000/svg",name);for(const [k,v] of Object.entries(attrs)){el.setAttribute(k,v)}return el}
function image(c){return node("image",{href:"data:image/png;base64,"+c.png,width:c.w,height:c.h,"image-rendering":"pixelated"})}
function drawMarkers(target,c){if(!get("marks").checked)return;for(const [cx,cy,rx,ry] of c.markers){
 target.append(node("circle",{cx,cy,r:10,fill:"none",stroke:"#ffd85c","stroke-width":1.5,"vector-effect":"non-scaling-stroke"}));
 target.append(node("path",{d:"M"+(rx-3.5)+" "+ry+"h7M"+rx+" "+(ry-3.5)+"v7",stroke:"#65f1ff","stroke-width":1.7,"vector-effect":"non-scaling-stroke"}));}}
function render(){
 const c=cases.find(x=>x.id===choice.value);
 get("markControl").hidden=!c.markers.length;
 get("focus").hidden=!c.markers.length;get("markerKey").hidden=!c.markers.length;
 c.markers.forEach((m,i)=>get("point"+i).textContent="Сдвиг "+m[4].toLocaleString("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:2})+" пикс.");
 overview.setAttribute("viewBox","0 0 "+c.w+" "+c.h);
 overview.replaceChildren(image(c));
 for(const k of ["cat","gds","chip"]){if(!get(k).checked)continue;
  const [x,y,right,bottom]=c.boxes[k]; const [stroke,dash]=styles[k];
  overview.append(node("rect",{x,y,width:right-x,height:bottom-y,stroke,"stroke-width":2,"stroke-dasharray":dash,fill:"none","vector-effect":"non-scaling-stroke"}));}
 drawMarkers(overview,c);
 const [x,y,right,bottom]=c.boxes[get("crop").value],w=right-x,h=bottom-y,z=Number(get("zoom").value);
 detail.setAttribute("viewBox",[x,y,w,h].join(" "));detail.setAttribute("width",w*z);detail.setAttribute("height",h*z);
 detail.replaceChildren(image(c));drawMarkers(detail,c);
 get("size").textContent=w+" × "+h+" пикс. в TIFF · левый верхний угол ("+(c.origin[0]+x)+", "+(c.origin[1]+y)+")";
 get("tile").textContent=c.tile+" · ориентация "+c.orientation;
}
function center(){detail.parentElement.style.padding="0";scroll.scrollLeft=(scroll.scrollWidth-scroll.clientWidth)/2;scroll.scrollTop=(scroll.scrollHeight-scroll.clientHeight)/2;}
function focusMarker(i){
 const c=cases.find(x=>x.id===choice.value),[cx,cy]=c.markers[i],[left,top]=c.boxes.cat;
 get("crop").value="cat";get("zoom").value="4";get("marks").checked=true;render();
 detail.parentElement.style.padding=scroll.clientHeight/2+"px "+scroll.clientWidth/2+"px";
 const a=detail.getBoundingClientRect(),b=scroll.getBoundingClientRect();
 scroll.scrollLeft+=a.left+4*(cx-left)-b.left-scroll.clientWidth/2;
 scroll.scrollTop+=a.top+4*(cy-top)-b.top-scroll.clientHeight/2;
}
for(const i of [0,1])get("point"+i).addEventListener("click",()=>focusMarker(i));
choice.addEventListener("change",()=>{render();center()});
get("crop").addEventListener("change",()=>{render();center()});
get("zoom").addEventListener("change",()=>{render();center()});
for(const k of ["gds","cat","chip","marks"])get(k).addEventListener("change",render);
render();center();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = read_cases(args.input)
    html = HTML.replace(
        "__DATA__", json.dumps(cases, separators=(",", ":"), ensure_ascii=False)
    )
    (args.output_dir / "sem-frame-view.html").write_text(html, encoding="utf-8")
    static_figure(cases[0], args.output_dir / "sem-frame-uo.png")


if __name__ == "__main__":
    main()
