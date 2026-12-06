"""Build the follow-up report using the saved pairwise experiment tables."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/pair_study"
MODELS = ROOT / "models/pair_study"
TARGET = ROOT / "output/pdf/sem-pair-study.pdf"
W, H = A4
LEFT, RIGHT = 45, W - 45
WIDTH = RIGHT - LEFT
BLACK, TEAL, MUTE, TINT = "#172d38", "#006d6e", "#425861", "#e7f2ef"
METHODS = {
    "original_cnn": "Классификатор, исходное обучение",
    "expanded_cnn": "Классификатор, расширенное обучение",
    "original_pair_single": "Исходное обучение, один эталон",
    "original_pair_multi": "Исходное обучение, до восьми эталонов",
    "expanded_pair_single": "Расширенное обучение, один эталон",
    "expanded_pair_multi": "Расширенное обучение, до восьми эталонов",
    "expanded_combined": "Расширенное обучение, объединённая оценка",
    "chipsuite_published": "ChipSuite, пороги публикации",
}
DOI = "https://doi.org/10.17617/3.396Q7I"
PAPER = "https://eprint.iacr.org/2022/1720"
CASES = "https://doi.org/10.5281/zenodo.19565490"


def load(path):
    return json.loads(path.read_text())


def num(v):
    return f"{int(v):,}".replace(",", " ")


def dec(v, digits=1):
    return f"{v:.{digits}f}".replace(".", ",")


def percent(v):
    return f"{dec(v*100, 2)} %"


def styled(value, size=10.4, face="PairText", color=BLACK, leading=None):
    return Paragraph(escape(str(value)), ParagraphStyle("p", fontName=face,
        fontSize=size, leading=leading or size * 1.43, textColor=colors.HexColor(color)))


class Page:
    def __init__(self, pdf, idx, title):
        self.pdf = pdf
        self.y = 31
        self.text("SEM-СНИМКИ КРИСТАЛЛА   /   ПАРНАЯ ПРОВЕРКА", 8.2, "PairBold", TEAL)
        self.line(54)
        self.line(H - 39)
        pdf.setFillColor(colors.HexColor(MUTE))
        pdf.setFont("PairText", 8)
        pdf.drawString(LEFT, 24, "Аппаратная безопасность   /   90 нм")
        pdf.drawRightString(RIGHT, 24, str(idx))
        self.y = 73
        self.text(title, 24, "PairTitle", leading=30)
        self.y += 14

    def line(self, top):
        self.pdf.setStrokeColor(colors.HexColor("#cddadb"))
        self.pdf.setLineWidth(0.65)
        self.pdf.line(LEFT, H-top, RIGHT, H-top)

    def text(self, value, size=10.4, face="PairText", color=BLACK, leading=None, after=0):
        para = styled(value, size, face, color, leading)
        _, height = para.wrap(WIDTH, H)
        para.drawOn(self.pdf, LEFT, H-self.y-height)
        self.y += height + after

    def subtitle(self, value):
        self.y += 9
        self.text(value, 13, "PairBold", TEAL, after=6)

    def table(self, headers, rows, widths, highlight=None):
        data = [[styled(cell, 8.4, "PairBold", TEAL) for cell in headers]]
        data += [[styled(v, 9.0, "PairBold" if i == highlight and j == 0 else "PairText")
                  for j, v in enumerate(row)] for i, row in enumerate(rows)]
        tbl = Table(data, colWidths=[WIDTH*s for s in widths])
        commands = [('VALIGN', (0,0), (-1,-1), 'MIDDLE'), ('BACKGROUND',(0,0),(-1,0),colors.HexColor("#eef3f3")),
                    ('LINEBELOW',(0,0),(-1,-1),0.4,colors.HexColor("#d0dede")),
                    ('TOPPADDING',(0,0),(-1,-1),5), ('BOTTOMPADDING',(0,0),(-1,-1),5)]
        if highlight is not None:
            commands.append(('BACKGROUND',(0,highlight+1),(-1,highlight+1),colors.HexColor(TINT)))
        tbl.setStyle(TableStyle(commands))
        _, h = tbl.wrap(WIDTH, H)
        tbl.drawOn(self.pdf, LEFT, H-self.y-h)
        self.y += h + 12

    def link(self, text, url):
        top = self.y
        self.text(text, 9.3, "PairText", TEAL, after=3)
        self.pdf.linkURL(url,(LEFT,H-self.y,RIGHT,H-top),relative=0)

    def end(self):
        if self.y > H-47:
            raise ValueError(f"Page content exceeds footer (y={self.y:.1f}).")
        self.pdf.showPage()


def main():
    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for alias, file in [("PairText", "DejaVuSans.ttf"), ("PairBold", "DejaVuSans-Bold.ttf"),
                        ("PairTitle", "DejaVuSerif.ttf")]:
        pdfmetrics.registerFont(TTFont(alias, str(font_dir/file)))
    summary = load(RESULTS / "summary.json")
    coverage = summary["coverage"]
    prior_accuracy = pd.read_csv(ROOT/"results/comparison.csv").set_index("method").loc["cell_cnn","accuracy"]
    source = load(ROOT / "data/expanded/provenance.json")
    original, added, combined = [source["coverage_" + k] for k in ("original_train","extension","combined_train")]
    fit0, fit1 = [load(MODELS/("pair_"+s)/"fit_summary.json") for s in ["original","expanded"]]
    templates = pd.read_csv(MODELS/"pair_expanded/templates.csv")
    controlled = pd.read_csv(RESULTS/"controlled_comparison.csv")
    functional = pd.read_csv(RESULTS/"functional_comparison.csv")
    common = functional[functional.cohort.eq("common")].set_index("method")
    supported = functional[functional.cohort.eq("all_supported")].set_index("method")
    test = controlled[controlled.cohort.eq("original_test")].set_index("method")
    new_test = controlled[controlled.cohort.eq("expanded_test")].set_index("method")
    primary = "expanded_pair_multi"
    comparison = ["original_cnn", "expanded_cnn", "original_pair_single", "original_pair_multi",
                  "expanded_pair_single", primary, "expanded_combined"]
    native_test = pd.read_csv(RESULTS/"native_test_comparison.csv").set_index("method")
    native_pair = native_test.loc[primary]
    native_cs = native_test.loc["chipsuite_published"]
    final = common.loc[primary]
    n, nn = int(final.positive), int(final.negative)
    six = pd.read_csv(RESULTS/"published_six.csv").sort_values("cell_type")
    filler = pd.read_csv(RESULTS/"published_filler.csv").set_index("method").loc[primary]
    demo = pd.read_csv(RESULTS/"filler_demo_comparison.csv").set_index("method").loc[primary]
    # The source table contains booleans or blanks, depending on support.
    assert n == len(six) == 6 and common.negative.nunique() == 1
    assert (templates.groupby("cell_type").tile.nunique() == templates.groupby("cell_type").size()).all()
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    pdf = canvas.Canvas(str(TARGET), pagesize=A4)
    pdf.setAuthor("Попова Елизавета, Мартынычева Ксения, Румянцев Алексей, Меньшиков Тимофей, Хальфин Бахтияр")
    pdf.setTitle("Проверка ячеек по нескольким SEM-эталонам")

    p = Page(pdf,1,"Проверка ячеек по нескольким SEM-эталонам")
    p.text("Попова Елизавета, Мартынычева Ксения, Румянцев Алексей, Меньшиков Тимофей, Хальфин Бахтияр",9.6,color=MUTE,after=15)
    p.text(f"Парная нейросеть с расширенным обучением обнаружила {int(final.tp)} из {n} подтверждённых функциональных подмен. Число ложных тревог на {num(nn)} общих контрольных ячейках составило {num(final.fp)}. Модель сравнивала каждую ячейку с реальными снимками типа, указанного в проекте.",12.2,after=6)
    p.subtitle("Подтверждённые подмены на общих ячейках")
    modes = [*comparison, "chipsuite_published"]
    p.table(["Метод","Найдено из 6","Ложные тревоги"],[[METHODS[k],num(common.loc[k,"tp"]),num(common.loc[k,"fp"])] for k in modes],[.59,.18,.23],highlight=modes.index(primary))
    p.text(f"При расширенном обучении переход от одного эталона к нескольким изменил число ложных тревог с {num(common.loc['expanded_pair_single','fp'])} до {num(final.fp)}. Число найденных функциональных подмен составило {num(common.loc['expanded_pair_single','tp'])} и {num(final.tp)} соответственно.",9.8,after=5)
    p.text("Для нейросетей рабочие пороги зафиксированы на общей валидационной выборке с контрольными подменами. Для ChipSuite использованы опубликованные пороги этого техпроцесса.",9.2,color=MUTE,after=8)
    p.subtitle("На каких данных это проверено")
    p.text(f"К {num(original['fields'])} исходным обучающим полям добавили {num(added['fields'])} полей того же физического кристалла. Объём обучения вырос с {num(original['cells'])} до {num(combined['cells'])} ячеек, число поддерживаемых типов с {coverage['classes_old']} до {coverage['classes_expanded']}. Из {num(coverage['test_count'])} ячеек основного теста модель поддерживает {num(coverage['test_scored'])}, раньше — {num(coverage['test_scored_old'])}. Новые поля не пересекаются с проверочными по пикселям или экземплярам GDS. На прежнем наборе распознавания точность снизилась с {percent(prior_accuracy)} до {percent(coverage['accuracy_expanded_old_cohort'])}, а по всем поддерживаемым тестовым типам новая сеть достигла {percent(coverage['accuracy_expanded'])}.")
    p.text("Авторы исследования имитировали подмены, изменив цифровой проект после изготовления чипа. Снимки показывают реальные физические ячейки. Типы для обучения взяты автоматически из GDSII. Шесть известных случаев позволяют проверить конкретные решения детектора. Перенос результата на другой кристалл или техпроцесс требует отдельного испытания.",after=2)
    p.end()

    p = Page(pdf,2,"Что сравнивают две сети")
    p.text("Классификатор по изображению предлагает тип ячейки. Для независимой сверки с проектом вторая сеть получает снимок ячейки и эталон ожидаемого типа из GDSII. Если классификатор ошибся, проектный тип по-прежнему определяет набор эталонов.")
    p.y += 10
    img = Image.open(ROOT/"output/pair-references.png")
    iw, ih = img.size
    scale = min(WIDTH/iw, 285/ih)
    w, h = iw*scale, ih*scale
    pdf.drawImage(ImageReader(img),LEFT+(WIDTH-w)/2,H-p.y-h,w,h)
    p.y += h+10
    p.subtitle("Как выбирали эталоны")
    p.text(f"Для каждого типа выбрано до восьми эталонов из разных обучающих полей. Первым идёт снимок, чьи признаки ближе всего к средним признакам этого типа. Расширенный банк содержит {num(fit1['bank_crops'])} экземпляров {fit1['bank_types']} типов. У {num(templates.groupby('cell_type').size().ge(3).sum())} типов есть минимум три разных поля с эталонами. В исходном банке было {num(fit0['bank_crops'])} экземпляров.")
    p.subtitle("Как училась парная сеть")
    p.text(f"Один свёрточный модуль извлекает признаки обоих изображений размером 32 × 64 пикселя. Сеть оценивает разность признаков в соответствующих областях. Для обучения формируются четвёрки из двух ячеек каждого из двух одноразмерных типов. Каждая ячейка участвует и в совпадении, и в несовпадении. Для каждой версии сети выполнено {num(fit1['epochs']*fit1['steps_per_epoch'])} шагов обновления весов. Число предъявлений каждого вида пар составило {num(fit1['match_pairs'])}.")
    p.text(f"В оптимизации весов участвовали {num(fit1['distinct_training_rows_sampled'])} разных обучающих ячеек. Число типов без подходящего одноразмерного соседа равно {len(fit1['no_equal_size_pair_training'])}. У них есть эталоны, а правило сравнения усвоено на остальных типах.", after=2)
    p.end()

    p = Page(pdf,3,"Вклад объёма данных и числа эталонов")
    p.text(f"На основном тесте зафиксированы {num(coverage['original_test_pairs'])} пар. Каждый снимок проверяется дважды. Один раз задаётся его проектный тип, второй раз подставляется другой тип тех же габаритов. Все методы получают одинаковые снимки и задания. На {num(summary['validation_pairs'])} отдельных валидационных парах каждый метод получил собственный рабочий порог для полноты 90 %.",after=12)
    p.table(["Метод","Найдено","Полнота","Ложные тревоги","FPR"],[[METHODS[k],num(test.loc[k,"tp"]),percent(test.loc[k,"recall"]),num(test.loc[k,"fp"]),percent(test.loc[k,"fpr"])] for k in comparison],[.43,.125,.15,.15,.145],highlight=comparison.index(primary))
    p.text("FPR — доля тревог на исходных экземплярах. В строках с одним и несколькими эталонами веса сети одинаковы для данного объёма обучения. При нескольких эталонах итоговая оценка равна медиане логитов несоответствия. Объединённая оценка усредняет сигналы классификатора и парной сети после приведения шкал к одному масштабу на валидации.",9.4,color=MUTE,after=4)
    p.subtitle("При одинаковой полноте")
    dt=summary["matched90_delta_pair_minus_cnn"]
    p.text(f"Отдельный расчёт устанавливает пороги непосредственно по тестовой кривой при полноте 90 %. Число ложных тревог расширенной парной модели составило {num(test.loc[primary,'fp_at_test90'])}, расширенного классификатора — {num(test.loc['expanded_cnn','fp_at_test90'])}. Разность долей равна {dec(dt['delta_fpr']*100,2)} п.п. Интервал парного бутстрэпа по {dt['tiles']} тестовым полям составляет от {dec(dt['low']*100,2)} до {dec(dt['high']*100,2)} п.п. (95 %). Для реального запуска остаются пороги валидации.")
    p.subtitle("Дополнительные типы и охват")
    z=new_test.loc[primary]
    p.text(f"Когда контрольные замены строятся из расширенного словаря, доступны {num(z.n_pairs)} пар на тех же полях. Расширенная парная модель обнаружила {num(z.tp)} подмен при числе ложных тревог {num(z.fp)}. Этот результат характеризует более широкий набор типов. Таблица выше сравнивает методы на одних и тех же ячейках.")
    p.text(f"Для {num(native_pair.n_pairs)} контролируемых пар функциональных ячеек доступны нативные оценки ChipSuite. При своих рабочих порогах ChipSuite нашёл {num(native_cs.tp)} и дал {num(native_cs.fp)} ложных тревог. У расширенной парной модели соответствующие числа равны {num(native_pair.tp)} и {num(native_pair.fp)}.")
    p.end()

    p = Page(pdf,4,"Какие подмены попали в очередь проверки")
    p.text("Шесть функциональных расхождений независимо подтверждены совпадением вырезок из статьи с SEM-пикселями. Строки показывают, достиг ли сигнал замороженного рабочего порога на каждом примере.",after=10)
    keys=["original_cnn","expanded_cnn","expanded_pair_single",primary,"expanded_combined"]
    def yes(v):
        return "Да" if bool(v) else "Нет"
    p.table(["Тип","Ячейка","Исходная CNN","Новая CNN","Один эталон¹","До восьми¹","Вместе¹"],
        [[r["cell_type"],r["cell_id"],*[yes(r[k+"_flag"]) for k in keys]] for _,r in six.iterrows()],
        [.08,.17,.15,.14,.15,.16,.15])
    p.text("¹ Расширенное обучение. ChipSuite нашёл все шесть при опубликованных порогах.",9.1,color=MUTE,after=4)
    p.subtitle("Охват и порог на реальных случаях")
    allp=supported.loc[primary]
    p.text(f"Полная область оценки парной сети включает {num(allp.negative)} контрольных функциональных ячеек. Из них она отметила {num(allp.fp)}. В сравнении на первой странице у методов общий знаменатель — {num(nn)}. Если постфактум снизить порог до обнаружения всех шести подмен, на общем наборе число ложных тревог составит {num(common.loc[primary,'fp_at_all_six'])} у парной сети и {num(common.loc['expanded_cnn','fp_at_all_six'])} у расширенного классификатора.")
    p.subtitle("Отдельная проверка заполнителя")
    text = ("Парная сеть отметила подтверждённое расхождение." if bool(filler.flag) else
            "Оценка подтверждённого расхождения оказалась ниже рабочего порога.") if bool(filler.supported) else "Тип заполнителя находится вне словаря парной сети."
    filler_note = ("Для FILL_TU сформированы эталоны, но в обучении не нашлось другого типа того же размера." 
                   if "FILL_TU" in fit1["no_equal_size_pair_training"] else "")
    p.text(f"Экземпляр {filler.cell_id} имеет в проекте тип FILL_TU. {text} {filler_note} Среди остальных заполнителей на демонстрационном поле число тревог составило {num(demo.fp)} из {num(demo.negatives)}. Здесь один подтверждённый положительный пример.")
    p.subtitle("Источники и воспроизведение")
    p.link("Puschner и соавт. SEM-снимки и GDSII, Edmond v1.4. Лицензия CC BY 4.0.",DOI)
    p.link("Puschner и соавт. Red Team vs. Blue Team, IEEE S&P 2023.",PAPER)
    p.link("Dorschel и соавт. DAFT, таблица подтверждённых замен 90 нм, Zenodo v2.",CASES)
    p.text("Исходные таблицы лежат в results/pair_study, ID эталонов и веса в models/pair_study. Набор условий повторяет прежнее исследование на том же кристалле. Известные результаты на этих полях могли повлиять на выбор следующего метода.",9.2,color=MUTE,after=3)
    p.end()
    pdf.save()
    print(TARGET)


if __name__ == "__main__":
    main()
