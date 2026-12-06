"""Generate the Russian project report from the saved measurements and SEM crops."""
from io import BytesIO
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DEST = ROOT / "output" / "pdf" / "sem-study.pdf"
DEST.parent.mkdir(parents=True, exist_ok=True)
W, H = A4
INK, TEAL, ORANGE, GRAY = "#192b36", "#006e70", "#a94c26", "#435866"
LIGHT = "#e9f2f1"
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts/ttf"
for name, filename in {"Body": "DejaVuSans.ttf", "Bold": "DejaVuSans-Bold.ttf",
                       "Serif": "DejaVuSerif.ttf"}.items():
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
PDF = canvas.Canvas(str(DEST), pagesize=A4)
PDF.setTitle("Поиск расхождений между SEM-снимками кристалла и проектной топологией")
PDF.setAuthor("Попова Елизавета, Мартынычева Ксения, Румянцев Алексей, Меньшиков Тимофей, Хальфин Бахтияр")
NAMES = {"pixel_mlp": "Перцептрон (MLP)", "cell_cnn": "Свёрточная сеть (CNN)",
         "template_sqdiff_shift": "Шаблон со сдвигом", "template_zncc": "Корреляция с усреднённым шаблоном",
         "intensity_knn": "Ближайшие соседи", "hog_svm": "HOG + линейный SVM", "extra_trees": "Случайные деревья (Extra Trees)"}


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}".replace(".", ",") + " %"


def number(value):
    return f"{value:,}".replace(",", " ")


def para(x, top, width, text, size=10, font="Body", color=INK, lead=None):
    text = escape(str(text))
    p = Paragraph(text, ParagraphStyle("text", fontName=font, fontSize=size,
                  leading=lead or size * 1.48, textColor=colors.HexColor(color)))
    _, h = p.wrap(width, 1000)
    if top + h > H - 35:
        raise ValueError(f"Page overflow: {top}, {h}, {text[:50]}")
    p.drawOn(PDF, x, H - top - h)
    return top + h


def box(x, top, width, height, color):
    PDF.setFillColor(colors.HexColor(color))
    PDF.rect(x, H-top-height, width, height, fill=1, stroke=0)


def line(x1, top, x2):
    PDF.setStrokeColor(colors.HexColor("#d1dedf"))
    PDF.line(x1, H-top, x2, H-top)


def page(index, section):
    para(45, 28, 330, "АППАРАТНАЯ БЕЗОПАСНОСТЬ  /  SEM", 8, "Bold", TEAL)
    para(400, 28, 155, f"90 нм   /   {section}", 8, color=GRAY)
    line(45, 52, 550)
    line(45, 801, 550)
    PDF.setFont("Body", 8)
    PDF.setFillColor(colors.HexColor(GRAY))
    PDF.drawString(45, H-818, "Сверка кристалла с проектом")
    PDF.drawRightString(550, H-818, str(index))


def h1(title):
    return para(45, 72, 507, title, 26, "Serif", lead=33) + 18


def heading(top, title):
    return para(45, top, 507, title, 14, "Bold", TEAL) + 7


def body(top, text):
    return para(45, top, 505, text, 10.1) + 12


def image(x, top, w, h, item):
    PDF.drawImage(ImageReader(item), x, H-top-h, w, h, mask="auto")


def figure(x, top, width, height, fig):
    b = BytesIO()
    fig.savefig(b, format="png", dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    b.seek(0)
    img = Image.open(b)
    factor = min(width / img.width, height / img.height)
    w, h = img.width * factor, img.height * factor
    image(x+(width-w)/2, top, w, h, img)
    return top + h


def table(top, headers, rows, widths, font_size=8.5, highlight=None):
    x0 = 45
    def draw_row(top, vals, header=False, hi=False):
        styles = []
        for j, (val, wid) in enumerate(zip(vals, widths)):
            font = "Bold" if header or (j == 0 and hi) else "Body"
            p = Paragraph(escape(str(val)), ParagraphStyle("cell", fontName=font, fontSize=font_size,
                          leading=font_size*1.35, textColor=colors.HexColor(TEAL if hi else INK)))
            styles.append((p, p.wrap(wid-9, 100)[1]))
        height = max(v[1] for v in styles) + 9
        if header or hi:
            box(x0, top, sum(widths), height, LIGHT if hi else "#eff2f4")
        x = x0
        for (p, h), w in zip(styles, widths):
            p.drawOn(PDF, x+4, H-top-4-h)
            x += w
        line(x0, top+height, x)
        return top + height
    top = draw_row(top, headers, True)
    for i, row in enumerate(rows):
        top = draw_row(top, row, hi=(i == highlight))
    return top + 12


def hyperlink(top, title, url):
    end = para(45, top, 505, title, 9.5, "Bold", TEAL)
    PDF.linkURL(url, (45, H-end, 550, H-top), relative=0)
    return end + 7


def main():
    s = json.loads((OUT/"summary.json").read_text())
    m = pd.read_csv(OUT/"comparison.csv").set_index("method")
    candidates = pd.read_csv(OUT/"suspects.csv")
    pairs = pd.read_csv(OUT/"confused_pairs.csv")
    audit = pd.read_csv(OUT/"paired_test.csv")
    fun = pd.read_csv(OUT/"functional_only.csv").set_index("method")
    meta = pd.read_csv(ROOT/"data/cells.csv")
    with np.load(ROOT/"data/cells.npz") as packed:
        images = packed["images"]
    net, base = s["selected"], s["baseline"]
    nn, bb, ci = m.loc[net], m.loc[base], s["matched_bootstrap"]
    binary = json.loads((OUT/"filler_binary.json").read_text())
    native_summary = json.loads((OUT/"chipsuite_native.json").read_text())
    common_eval = pd.read_csv(OUT/"confirmed_common.csv").set_index("method")
    filler_eval = pd.read_csv(OUT/"confirmed_filler.csv").set_index("method")
    pn, pc = common_eval.loc[net], common_eval.loc["ChipSuite_published"]
    cmp_native = pd.read_csv(OUT/"paired_common.csv").set_index("method")
    short = "CNN" if net == "cell_cnn" else "MLP"
    page(1, "Итог")
    y = h1("Поиск подмен стандартных ячеек по SEM-снимкам кристалла")
    y = para(45,y,505,"Попова Елизавета, Мартынычева Ксения, Румянцев Алексей,",10.1)
    y = para(45,y,505,"Меньшиков Тимофей, Хальфин Бахтияр",10.1)+12
    y = body(y, "Можно ли сократить число ложных тревог при сверке микросхемы с проектом? Мы обучили классификаторы на метках из GDSII и проверили их на отложенных участках кристалла. Снимки получены сканирующим электронным микроскопом с обратной стороны образца.")
    y += 6
    box(45, y, 505, 103, LIGHT)
    para(58, y+10, 479, "Подтверждённые функциональные подмены на общих ячейках", 10, "Bold", TEAL)
    para(58, y+34, 225, f"{int(pn.tp)} из {int(pn.positives)}", 23, "Serif")
    para(306, y+34, 220, f"{int(pc.tp)} из {int(pc.positives)}", 23, "Serif")
    para(58, y+73, 240, f"{short}  ·  ложных тревог: {int(pn.fp)}", 9.5)
    para(306, y+73, 225, f"ChipSuite  ·  ложных тревог: {int(pc.fp)}", 9.5)
    y += 119
    y = body(y, f"Гипотеза о преимуществе нейросети над алгоритмом статьи на подтверждённых подменах не подтвердилась. На общих для двух методов {number(int(pc.negatives))} исправных функциональных ячейках ChipSuite с опубликованными порогами дал {int(pc.fp)} ложных тревог. Для нейросети использован порог, заранее выбранный на валидации.")
    y = heading(y, "Что показал контрольный эксперимент")
    y = body(y, f"На {number(s['n_test_pairs'])} контролируемых подменах тип ячейки меняли с сохранением габаритов. При полноте не ниже 90 % число тревог на исходных экземплярах составило {number(int(nn.fp_at_90))} у {short} и {number(int(bb.fp_at_90))} у упрощённого шаблона со сдвигом. Это {pct(nn.fpr_at_90,2)} и {pct(bb.fpr_at_90,2)} соответственно. Для сравнения при общей чувствительности пороги взяты с тестовых кривых.")
    y = body(y, f"95%-й интервал разности долей тревог «нейросеть минус упрощённый шаблон» составляет от {ci['low']*100:.2f} до {ci['high']*100:.2f} процентного пункта. Реальные изображения и проектные метки общие для всех методов. Эксперимент охватывает один образец 90 нм.")
    y = body(y, "Авторы внесли изменения в цифровую топологию, с которой сверяют изготовленный кристалл. Так можно проверить обнаружение расхождений на реальном кремнии. Установление вредоносной функции требует отдельного анализа схемы.")
    PDF.showPage()

    page(2, "Данные")
    y = h1("От координат проекта к снимку ячейки")
    y = body(y, f"В открытом наборе Edmond есть четыре техпроцесса. Эксперимент охватывает один 90-нм кристалл. Из {sum(s['tiles'].values())} тайлов получено {number(s['n_cells'])} уникальных экземпляров. Одинаковые анонимные имена обозначают один тип, префикс FILL_ обозначает заполнитель. Ручная разметка для обучения не требовалась.")
    y = table(y, ["Часть", "Тайлы", "Ячейки", "Использование"],
              [[t, s["tiles"][k], number(s["split_counts"][k]), desc] for k, t, desc in
               [("train","Обучение","Веса и эталоны"),("val","Валидация","Выбор сети, порога и калибровка"),
                ("test","Тест","Итоговая оценка и ранжирование")]], [110,72,88,235])
    y = body(y, f"Для каждого типа требовалось минимум {s['min_train']} обучающих экземпляров. В обучение вошли {s['classes']} из {s['all_classes']} типов в собранных тайлах. На основном тесте модель поддерживает {number(s['n_test_scored'])} из {number(s['split_counts']['test'])} экземпляров. Остальные перечислены в таблице кандидатов со статусом unsupported_type.")
    y = body(y, "По опубликованным координатам сшивки и углам кристалла проектные границы проецируются на тайл. Берутся целые ячейки внутри кадра. Поперёк ряда с каждой стороны отбрасываются 10 % ширины рамки. Поворот и отражение из GDS приводят экземпляры к общей ориентации. Изображение уменьшается до 32 × 64 пикселей.")
    y = heading(y, "Один тип на нескольких полях съёмки")
    common = list(meta[(meta.split=="train") & ~meta.cell_type.str.contains("FILL_")].cell_type.value_counts().index[:4])
    for i, cname in enumerate(common):
        x = 45 + i*128
        para(x, y, 115, cname, 8.5, "Bold")
        group = meta[(meta.split=="train") & (meta.cell_type==cname)].drop_duplicates("tile").head(3)
        for j, rid in enumerate(group.row_id):
            image(x, y + 20 + j*36, 67, 33.5, Image.fromarray(images[rid]))
    y += 132
    body(y, "Каждый столбец показывает один проектный тип на трёх обучающих тайлах. Ещё шесть тайлов с известными подменами использованы только для отдельной проверки на странице 6. Технология, способ съёмки и кристалл общие для всех трёх частей выборки. Перенос на другой физический образец потребует отдельной проверки.")
    PDF.showPage()

    page(3, "Метрики")
    y = h1("Как сравнивались методы")
    y = body(y, f"На тесте у {number(s['n_test_pairs'])} ячеек нашёлся другой изученный тип с теми же шириной и высотой по GDS. Каждый снимок проверен дважды — со своим проектным типом и с одним случайно выбранным другим типом такого же размера. Так положительный и отрицательный примеры имеют одни и те же пиксели. Список пар одинаков для всех методов.")
    y = body(y, f"Для каждого метода на {number(s['n_validation_pairs'])} валидационных парах выбран самый строгий порог, обнаруживающий не менее 90 % подмен. В таблице приведены результаты после переноса этого порога на тест. Из оценки распознавания и исходных контрольных пар исключён известный изменённый заполнитель. Accuracy и macro-F1 рассчитаны по остальным поддерживаемым тестовым экземплярам.")
    data = [[NAMES.get(k,k), pct(r.accuracy), f"{r.macro_f1:.3f}", f"{r.auroc:.3f}", pct(r.recall), pct(r.fpr,2)]
            for k, r in m.iterrows()]
    y = table(y, ["Метод", "Accuracy", "Macro-F1", "ROC AUC", "Полнота", "Тревоги¹"], data,
              [167, 69, 67, 63, 65, 74], font_size=8.1, highlight=list(m.index).index(net))
    y = para(45,y,505,"¹ Доля тревог на исходных проектных метках среди тех же пар. При неизвестных авторских подменах эта величина служит приближением к частоте ложных тревог.",8.7,color=GRAY)+15
    y = heading(y, "Что измеряет каждый показатель")
    y = body(y, "Accuracy — доля совпадений предсказанного типа с проектом. Macro-F1 даёт одинаковый вес каждому представленному в тесте типу, в том числе редкому. ROC AUC оценивает порядок подозрительности по всем порогам. Полнота показывает долю известных контрольных подмен, которые обнаружил детектор.")
    if not fun.empty:
        y = body(y, f"Отдельная проверка замен одного функционального типа другим, без заполнителей, охватывает {number(s['n_test_functional_pairs'])} пар. При том же рабочем пороге полнота {short} составляет {pct(fun.loc[net].recall)}, шаблона — {pct(fun.loc[base].recall)}. Подробные результаты для всех методов сохранены в functional_only.csv.")
    PDF.showPage()

    page(4, "Детектор")
    y = h1("Цена дополнительной чувствительности")
    y = body(y, "При снижении порога детектор находит больше подмен и чаще отправляет исходные ячейки на проверку. На графике точки обозначают рабочие пороги, выбранные на валидационной части. Горизонтальная линия соответствует целевой полноте 90 %.")
    fig, axes = plt.subplots(1,2,figsize=(7.25, 3.05),sharey=False)
    t = np.repeat([0,1],len(audit))
    for k,color in [(base,ORANGE),("pixel_mlp","#727587"),("cell_cnn",TEAL)]:
        risk = np.r_[audit[k+"_original"],audit[k+"_counterfactual"]]
        fx, sy, _ = roc_curve(t,risk)
        for ax in axes:
            ax.plot(fx*100, sy*100, color=color, label=NAMES[k], lw=1.6)
            ax.scatter(m.loc[k,"fpr"]*100,m.loc[k,"recall"]*100, s=22, color=color,zorder=3)
    for ax in axes:
        ax.axhline(90, color="#89969a", ls=":", lw=1)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.12)
        ax.tick_params(labelsize=8)
    axes[0].set(xlabel="Тревоги, %", ylabel="Обнаружено подмен, %", xlim=(-0.7,100), ylim=(-1,101))
    axes[1].set(xlabel="Тревоги, %  ·  участок от 0 до 5", xlim=(-.05,5), ylim=(64,101))
    axes[0].legend(loc="lower right",frameon=False,fontsize=6.9)
    fig.tight_layout()
    y = figure(45,y,505,235,fig)+13
    y = heading(y, "Что означает оценка подозрительности")
    y = body(y, f"Для рабочего детектора выбрана {NAMES[net]}: из двух сетей она дала меньшую долю тревог на валидации при целевой полноте. Оценка равна минус логарифму вероятности, которую классификатор назначил ожидаемому типу. Высокое значение поднимает ячейку в списке проверки.")
    y = body(y, "В suspects.csv есть также оценка вероятности несоответствия. Это логистическая калибровка на валидационных парах при условии, что подменён 1 % проверяемых ячеек. Эта доля задана для сценария. Частоту закладок в производстве по этим данным оценить нельзя.")
    confirmed = pd.read_csv(OUT/"confirmed_ranking.csv")
    missed = confirmed[confirmed.is_known_functional_change.eq(1) & confirmed.flag.eq(False)]
    if len(missed) == 1:
        row = missed.iloc[0]
        y = body(y, f"Пример пропуска на подтверждённых случаях. У ячейки {row.cell_id} в проекте записан тип {row.cell_type}, а сеть предсказала {row.predicted_type}. Её оценка {row.mismatch_score:.2f} оказалась ниже рабочего порога {nn.threshold_val:.2f}. Ячейка заняла место {int(row['rank'])} в очереди из {number(s['external']['functional_scored'])} функциональных экземпляров.")
    y = body(y, f"Интервал разности на странице 1 получен по {ci['replicates']} повторным выборкам из {ci['tiles']} тестовых полей съёмки. В каждом повторе целые поля выбирались с возвращением, а пороги для сравнения при 90 % полноты рассчитывались заново. Интервал характеризует разброс внутри этого кристалла.")
    PDF.showPage()

    page(5, "Проверка")
    y = h1("Какие ячейки проверить вручную")
    y = body(y, "Ниже первые три строки очереди по исходному GDS. Для каждого экземпляра указаны тип в проекте и наиболее вероятный тип по модели. Под таблицей показаны снимки. По имени тайла и пиксельным границам в suspects.csv можно открыть соответствующее место на исходном снимке.")
    y = table(y, ["Место","Экземпляр","Поле (x, y)","Проект","Прогноз","Оценка¹"], [
        [int(r["rank"]),r.cell_id,f"{r.grid_x}, {r.grid_y}",r.cell_type,r.predicted_type,f"{r.mismatch_score:.2f}"]
        for _,r in candidates.head(3).iterrows()], [52,114,82,83,91,83])
    for i, r in candidates.head(3).iterrows():
        image(45+i*163,y,105,52.5,Image.fromarray(images[int(r.row_id)]))
        para(45+i*163,y+55,140,f"№ {i+1}   ·   {r.cell_id}",8,color=GRAY)
    y+=80
    y = para(45,y,505,"¹ Чем выше оценка, тем меньше модель доверяет типу из проекта. Высокое место может объясняться ошибкой совмещения, редким вариантом изображения или малым числом обучающих примеров.",8.7,color=GRAY)+17
    y = heading(y,"Пары типов, которые путает нейросеть")
    top = pairs[pairs.same_gds_size & (pairs.support_a>0) & (pairs.support_b>0)].head(5)
    y = table(y, ["Тип A","Тип B","A → B","Всего A","B → A","Всего B"],
              [[r.type_a,r.type_b,int(r.a_predicted_b),int(r.support_a),int(r.b_predicted_a),int(r.support_b)]
               for _,r in top.iterrows()], [88,88,81,83,81,84])
    y = body(y, "Показаны пары одинакового проектного размера, для которых в тесте встречались оба типа. Они упорядочены по числу ошибок распознавания. Столбцы «Всего» дают число примеров соответствующего типа. У небольших классов даже одна ошибка заметно меняет долю. Полная матрица и оба направления ошибок сохранены в confusion_matrix.csv и confused_pairs.csv.")
    y = body(y, "Если два типа дают одинаковое распределение изображений после съёмки и обработки, признаки в этих снимках не позволяют их различить. Список ошибок показывает наблюдавшиеся трудности конкретной модели. Для доказательства физической неразличимости конкретной пары нужны дополнительные сведения о слоях и независимые измерения.")
    PDF.showPage()

    page(6, "Разметка")
    y = h1("Проверка на подменах из публикации")
    y = body(y, f"В более позднем артефакте DAFT опубликованы идентификаторы всех шести функциональных подмен 90 нм. Мы сопоставили их с GDS и кадрами. Дополнительно одна подмена заполнителя найдена на основном тестовом тайле. Для семи случаев вырезки совпали пиксель в пиксель с изображениями приложения A.1 к исходной статье.")
    y = body(y, f"Шесть дополнительных полей выбраны по присутствию известных подмен. После исключения областей, пересекающихся с основной выборкой, осталось {number(s['external']['functional'])} функциональных ячеек. Чтобы сравнить методы напрямую, ниже приведены решения на пересечении их покрытия: {int(pc.positives)} подтверждённых подмен и {number(int(pc.negatives))} остальных функциональных ячеек.")
    real_table = [["ChipSuite · пороги статьи", int(pc.tp), int(pc.fp), int(pc.fp_at_all_positives)]]
    for k in m.index:
        ref = common_eval.loc[k]
        real_table.append([NAMES[k], int(ref.tp), int(ref.fp), int(ref.fp_at_all_positives)])
    y = table(y, ["Метод","Найдено из 6","Ложные тревоги","Тревоги при 6/6¹"], real_table, [198,88,102,117],8.3,1+list(m.index).index(net))
    y = para(45,y,505,"¹ Для последнего столбца порог сдвинут до самой низкой оценки среди шести подмен. Основные столбцы используют опубликованные пороги ChipSuite и валидационные пороги остальных методов.",8.7,color=GRAY)+13
    rr=filler_eval.loc[net]
    if rr.status == "unsupported_type":
        nfill=int(((meta.split=="train") & (meta.cell_type=="FILL_TU")).sum())
        case_result=f"В обучении для FILL_TU было {nfill} примеров при минимуме {s['min_train']}. Нейросеть вернула статус «тип вне словаря»."
    else:
        outcome="отметила" if rr.flag else "пропустила"
        case_result=f"Нейросеть {outcome} её при рабочем пороге (место {int(rr.rank_min)} из {number(int(rr.ranked))})."
    y = body(y,f"Отдельный результат для заполнителей. В демонстрационном тайле исходный ChipSuite проверил 101 заполнитель и отметил один. Он совпал с опубликованной подменой FILL_TU. {case_result} Для трёх других замен заполнителей в выбранных полях подтверждения нет.")
    y = body(y, f"Отдельная бинарная CNN училась отличать заполнители от функциональных ячеек по всем проектным меткам. Среди {binary['covered']} доступных ей ячеек демонстрационного тайла она поставила известную подмену на первое место. Число тревог среди остальных заполнителей у обоих методов равно нулю (проверен {binary['nominal_covered']} экземпляр). Порог CNN задан 99-м перцентилем на валидационных заполнителях. Положительный пример здесь один.")
    y = body(y,f"Покрытие различается. У семи унифицированных методов есть оценка для {number(s['external']['functional_scored'])} из {number(s['external']['functional'])} функциональных ячеек. У ChipSuite — для {number(native_summary['with_native_crop_and_both_oriented_templates']['physical'])}. Строки за пределами пересечения и причины пропусков сохранены в отдельных CSV.")
    PDF.showPage()

    page(7, "Источники")
    y = h1("Сопоставление с работой Puschner и соавторов")
    y = body(y, "Основной шаблонный метод выбирает по одному реальному представителю каждого типа из обучения. После гауссова сглаживания он ищет минимальную нормированную квадратичную ошибку при небольших сдвигах. В статье используются нативные изображения, настройки для конкретного техпроцесса и дополнительная проверка переходных отверстий.")
    cn, nnative = cmp_native.loc[net], cmp_native.loc["ChipSuite_published"]
    y = body(y, f"Нативная проверка использует код ChipSuite, исходные параметры 90 нм и эталоны из обучающих полей. На {int(cn.n_pairs)} одинаковых парах контрольных функциональных ячеек число найденных подмен составило {int(nnative.tp)} у ChipSuite и {int(cn.tp)} у {short}. Ложных тревог на исходных ячейках было {int(nnative.fp)} и {int(cn.fp)} соответственно. Авторы подбирали нативные параметры для того же кристалла 90 нм. На другом образце соотношение методов может измениться.")
    y = heading(y,"Другие методы")
    y = body(y,"Второй шаблон использует корреляцию с усреднённым изображением типа. Метод ближайших соседей усредняет расстояния до трёх обучающих примеров типа. Линейный SVM использует гистограммы направлений градиента (HOG), а Extra Trees — градиенты и яркость. MLP работает с уменьшенными нормализованными пикселями. CNN обучает свёрточные фильтры по снимкам. Эпоха обучения нейросетей выбрана по средней по классам ошибке на валидации.")
    y = heading(y,"Данные, статья и код авторов")
    y = hyperlink(y,"Puschner et al. Back-Side SEM Images and Respective Modified GDSII Chip Designs. Edmond, v1.4. CC BY 4.0.", "https://doi.org/10.17617/3.396Q7I")
    y = hyperlink(y,"Puschner et al. Red Team vs. Blue Team: A Real-World Hardware Trojan Detection Case Study Across Four Modern CMOS Technology Generations. IEEE S&P, 2023.", "https://eprint.iacr.org/2022/1720")
    y = hyperlink(y,"ChipSuite. Исходные алгоритмы и настройки авторов для 90 нм. Лицензия MIT.", "https://github.com/emsec/ChipSuite/tree/323f2b565e3bc168e266d7593d0f3fc6f6990afe")
    y = hyperlink(y,"Dorschel et al. Артефакт DAFT, версия 2. Список шести функциональных подмен 90 нм опубликован в run.ipynb. Zenodo, 2026.", "https://doi.org/10.5281/zenodo.19565490")
    y = body(y+10,"В проекте сохранены подготовленные снимки, их координаты, веса обеих сетей, код эксперимента и таблицы результатов. Инструкции для повторного расчёта приведены в README.md. Файл paired_test.csv содержит оценки всех методов до и после контролируемой смены проектного типа.")
    PDF.showPage()
    PDF.save()


if __name__ == "__main__":
    main()
