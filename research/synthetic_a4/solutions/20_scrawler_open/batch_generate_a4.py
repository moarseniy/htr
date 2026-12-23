#!/usr/bin/env python3
"""Generate a varied mixed A4 document dataset with Scrawler handwriting."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


SCRIPT_DIR = Path(__file__).resolve().parent
COMPOSITOR = SCRIPT_DIR.parents[1] / "solutions" / "01_a4_compositor" / "render_a4.py"
DEFAULT_PRINT_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
DEFAULT_TITLE_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
A4_W_MM = 210.0
A4_H_MM = 297.0


CONTRACT_CLAUSES = [
    "Автомобиль осмотрен до подписания договора, кузов и салон проверены.",
    "Замечаний по внешнему виду, комплектности и переданным документам нет.",
    "Ключи и документы получены покупателем вместе с автомобилем.",
    "Показания одометра на дату передачи внесены в договор.",
    "Техническое состояние автомобиля покупателю известно.",
    "Стоимость и порядок расчета согласованы сторонами заранее.",
    "Оборудование автомобиля проверено, сведения о комплектации подтверждены.",
    "Претензий к продавцу на момент передачи покупатель не заявляет.",
    "Автомобиль передан без видимых повреждений и посторонних предметов.",
    "Свидетельство о регистрации и ключи вручены при подписании.",
    "Кузов проверен при дневном освещении, салон осмотрен отдельно.",
    "Указанный продавцом пробег зафиксирован в таблице договора.",
    "Фактическая комплектация соответствует сведениям, внесенным сторонами.",
    "Покупатель подтверждает получение транспортного средства и документов.",
    "Стороны согласовали дату передачи и место окончательного расчета.",
    "Дополнительные замечания внесены в соответствующий раздел договора.",
    "Проверка основных систем проведена при передаче автомобиля покупателю.",
    "Продавец сообщил сведения об обслуживании и замененных деталях.",
    "После осмотра стороны подтвердили соответствие автомобиля условиям сделки.",
    "Покупатель получил комплект ключей и документы на автомобиль.",
    "Информация о пробеге сверена с данными, указанными продавцом.",
    "Переданное оборудование перечислено в приложении к договору.",
    "Расчет произведен в полном объеме до передачи автомобиля.",
    "Стороны не заявили дополнительных требований по состоянию автомобиля.",
]

APPLICATION_CLAUSES = [
    "Прошу предоставить заверенную копию договора купли продажи автомобиля и акта приема передачи.",
    "Документы необходимы для регистрации транспортного средства по месту жительства.",
    "Оригиналы документов могу предъявить при личном обращении в организацию.",
    "Ответ прошу направить по указанному адресу в установленные сроки.",
    "При необходимости представлю дополнительные документы и сведения.",
    "Также прошу сообщить дату и время выдачи подготовленных копий.",
    "Копии планирую использовать при регистрации автомобиля на нового владельца.",
    "Заявление подаю лично, паспорт предъявлю сотруднику при обращении.",
    "Сведения о продавце и транспортном средстве указаны в договоре.",
    "Если потребуется, предоставлю подтверждение произведенного расчета.",
    "Прошу сообщить, когда комплект документов будет готов к выдаче.",
    "Подготовленные документы нужны для оформления транспортного средства.",
    "Для уточнения данных со мной можно связаться по телефону.",
    "Обращение прошу рассмотреть в порядке, установленном организацией.",
    "Мне нужна справка о совершенной сделке и произведенных расчетах.",
    "Копию договора планирую использовать при постановке автомобиля на учет.",
    "При необходимости можно подтвердить сведения личным присутствием.",
    "Все документы могу предоставить по дополнительному запросу сотрудника.",
    "Прошу выдать ответ на бумажном носителе при личном визите.",
    "Документы прошу подготовить в двух экземплярах для дальнейшего оформления.",
    "Заявитель может дополнить обращение сведениями по запросу.",
    "Дополнительные пояснения предоставлю при рассмотрении заявления.",
]

FEMALE_FIRST = [
    "Анна", "Мария", "Дарья", "Елена", "Ольга", "Наталья", "Ирина", "Татьяна",
    "Светлана", "Екатерина", "Виктория", "Полина", "Алина", "Юлия", "Ксения",
    "Валерия", "Надежда", "Людмила", "Анастасия", "Вероника", "Марина", "Галина",
]
MALE_FIRST = [
    "Иван", "Александр", "Сергей", "Дмитрий", "Андрей", "Михаил", "Павел", "Николай",
    "Владимир", "Евгений", "Максим", "Роман", "Артем", "Константин", "Виктор",
    "Олег", "Юрий", "Илья", "Григорий", "Антон", "Федор", "Василий",
]
FEMALE_LAST = [
    "Иванова", "Петрова", "Соколова", "Смирнова", "Кузнецова", "Попова", "Васильева",
    "Михайлова", "Новикова", "Федорова", "Морозова", "Волкова", "Алексеева", "Лебедева",
    "Семенова", "Егорова", "Павлова", "Козлова", "Степанова", "Николаева", "Орлова",
]
MALE_LAST = [
    "Иванов", "Петров", "Соколов", "Смирнов", "Кузнецов", "Попов", "Васильев",
    "Михайлов", "Новиков", "Федоров", "Морозов", "Волков", "Алексеев", "Лебедев",
    "Семенов", "Егоров", "Павлов", "Козлов", "Степанов", "Николаев", "Орлов",
]
FEMALE_PATRONYMIC = [
    "Ивановна", "Петровна", "Александровна", "Сергеевна", "Дмитриевна", "Михайловна",
    "Андреевна", "Владимировна", "Николаевна", "Евгеньевна", "Павловна", "Олеговна",
]
MALE_PATRONYMIC = [
    "Иванович", "Петрович", "Александрович", "Сергеевич", "Дмитриевич", "Михайлович",
    "Андреевич", "Владимирович", "Николаевич", "Евгеньевич", "Павлович", "Олегович",
]
VEHICLES = [
    "Тойота Камри", "Лада Веста", "Хендай Солярис", "Киа Рио", "Шкода Октавия",
    "Фольксваген Поло", "Рено Логан", "Ниссан Кашкай", "Тойота Королла", "Лада Гранта",
    "Хендай Крета", "Киа Спортейдж", "Шкода Рапид", "Форд Фокус", "Мазда 6",
    "Митсубиси Аутлендер", "Ниссан Альмера", "Рено Дастер", "Хонда Цивик", "Лада Ларгус",
    "Тойота Рав 4", "Хендай Элантра", "Киа Сид", "Шкода Кодиак", "Фольксваген Тигуан",
    "Мазда СХ 5", "Ниссан Икс Трейл", "Лада Нива", "Рено Сандеро", "Хонда Аккорд",
]
CITIES = ["Москва", "Казань", "Тула", "Пермь", "Тверь", "Самара", "Омск", "Томск", "Курск", "Псков"]
ORGANIZATIONS = [
    "ООО «Север»", "АО «Маяк»", "ООО «Горизонт»", "АО «Вектор»", "ООО «Рассвет»",
    "АО «Партнер»", "ООО «Меридиан»", "АО «Сфера»", "ООО «Профиль»", "АО «Орион»",
]
POSITIONS = ["Генеральному директору", "Директору", "Руководителю отдела кадров", "Начальнику управления"]


@dataclass
class StyleRef:
    style_id: str
    path: Path
    text: str


@dataclass
class PlannedLine:
    line_id: str
    text: str
    role: str
    paragraph: int = -1
    cer: float | None = None
    closeness: float | None = None
    width: int = 0
    height: int = 0


def mm_px(value: float, dpi: int) -> int:
    return round(value * dpi / 25.4)


def count_words(text: str) -> int:
    return len(text.split())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        target.flush()


def crop_to_ink(source: Path, destination: Path, threshold: int = 242) -> tuple[int, int]:
    image = Image.open(source).convert("RGB")
    gray = ImageOps.grayscale(image)
    bbox = gray.point(lambda value: 255 if value < threshold else 0).getbbox()
    if bbox is None:
        raise ValueError(f"No handwritten ink found in generated line: {source}")
    left, top, right, bottom = bbox
    pad_x = max(10, image.width // 200)
    pad_y = max(8, image.height // 32)
    crop = image.crop((max(0, left-pad_x), max(0, top-pad_y),
                       min(image.width, right+pad_x), min(image.height, bottom+pad_y)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    crop.save(destination, optimize=True)
    return crop.size


def choose_person(rng: random.Random) -> dict[str, str]:
    female = rng.random() < 0.5
    if female:
        last, first, patronymic = rng.choice(FEMALE_LAST), rng.choice(FEMALE_FIRST), rng.choice(FEMALE_PATRONYMIC)
    else:
        last, first, patronymic = rng.choice(MALE_LAST), rng.choice(MALE_FIRST), rng.choice(MALE_PATRONYMIC)
    return {"last": last, "first": first, "patronymic": patronymic, "full": f"{last} {first} {patronymic}"}


def unique_person(rng: random.Random, seen: set[str]) -> dict[str, str]:
    for _ in range(10000):
        person = choose_person(rng)
        if person["full"] not in seen:
            seen.add(person["full"])
            return person
    raise RuntimeError("Could not sample a new synthetic person name")


def unique_paragraph(rng: random.Random, clauses: list[str], seen: set[str], minimum: int, maximum: int) -> list[str]:
    for _ in range(20000):
        clause_count = rng.choice((3, 4, 4, 5))
        selected = rng.sample(clauses, clause_count)
        text = " ".join(selected)
        words = count_words(text)
        if minimum <= words <= maximum and text not in seen:
            seen.add(text)
            return selected
    raise RuntimeError("Could not compose a new paragraph within the requested word range")


def wrap_text(text: str, rng: random.Random, maximum_chars: int = 34) -> list[str]:
    """Wrap at word boundaries with a varying right edge and avoid long model inputs."""
    words = text.split()
    result: list[str] = []
    index = 0
    while index < len(words):
        target = rng.randint(max(26, maximum_chars - 5), maximum_chars)
        line_words: list[str] = []
        line_len = 0
        while index < len(words):
            word = words[index]
            proposed = line_len + (1 if line_words else 0) + len(word)
            if line_words and proposed > target:
                break
            if len(word) > maximum_chars:
                raise ValueError(f"Word is too long for Scrawler line wrapping: {word}")
            line_words.append(word)
            line_len = proposed
            index += 1
        if not line_words:
            raise RuntimeError("Text wrapper failed to make progress")
        result.append(" ".join(line_words))
    return result


def paragraph_word_count(paragraphs: list[str]) -> int:
    return sum(count_words(paragraph) for paragraph in paragraphs)


def build_documents(count: int, seed: int, contract_fraction: float, styles: list[StyleRef]) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    n_contracts = round(count * contract_fraction)
    kinds = ["contract"] * n_contracts + ["application"] * (count - n_contracts)
    rng.shuffle(kinds)
    seen_people: set[str] = set()
    seen_contracts: set[str] = set()
    seen_applications: set[str] = set()
    docs: list[dict[str, Any]] = []
    date_start = date(2020, 1, 1)
    date_span = (date(2026, 12, 31) - date_start).days

    for index, kind in enumerate(kinds, 1):
        task_id = f"a4_{kind}_{index:06d}"
        style = rng.choice(styles)
        document_seed = rng.randrange(1, 2**31 - 1)
        event_date = date_start + timedelta(days=rng.randrange(date_span + 1))
        if kind == "contract":
            buyer = unique_person(rng, seen_people)
            vehicle = rng.choice(VEHICLES)
            year = rng.randint(2005, 2024)
            price = rng.randrange(250, 8500) * 1000
            city = rng.choice(CITIES)
            clauses = unique_paragraph(rng, CONTRACT_CLAUSES, seen_contracts, 30, 40)
            paragraphs = [" ".join(clauses)]
            fields = {
                "city": city,
                "date": event_date,
                "vehicle": vehicle,
                "year": year,
                "price": price,
                "buyer": buyer,
            }
        else:
            applicant = unique_person(rng, seen_people)
            org = rng.choice(ORGANIZATIONS)
            position = rng.choice(POSITIONS)
            clauses = unique_paragraph(rng, APPLICATION_CLAUSES, seen_applications, 30, 40)
            split_at = max(2, min(len(clauses) - 1, round(len(clauses) / 2)))
            paragraphs = [" ".join(clauses[:split_at]), " ".join(clauses[split_at:])]
            fields = {
                "date": event_date,
                "applicant": applicant,
                "organization": org,
                "position": position,
            }
        if not 30 <= paragraph_word_count(paragraphs) <= 40:
            raise AssertionError(f"Generated prose word count outside range for {task_id}")

        body_lines: list[PlannedLine] = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            for line_index, line_text in enumerate(wrap_text(paragraph, rng)):
                body_lines.append(PlannedLine(
                    line_id=f"{task_id}_body_{paragraph_index + 1}_{line_index + 1}",
                    text=line_text,
                    role="paragraph",
                    paragraph=paragraph_index,
                ))

        field_lines: list[PlannedLine] = []
        if kind == "contract":
            field_values = [
                ("vehicle", fields["vehicle"], "table"),
                ("year", str(fields["year"]), "table"),
                ("price", f"{fields['price']:,}".replace(",", " "), "table"),
                ("buyer", fields["buyer"]["full"], "buyer"),
                ("date", fields["date"].strftime("%d.%m.%Y"), "date"),
            ]
        else:
            field_values = [
                ("applicant", fields["applicant"]["full"], "applicant"),
                ("signature", fields["applicant"]["last"], "signature"),
                ("date", fields["date"].strftime("%d.%m.%Y"), "date"),
            ]
        for field_name, value, role in field_values:
            field_lines.append(PlannedLine(line_id=f"{task_id}_{field_name}", text=value, role=role))
        paragraph_line_counts = [sum(line.paragraph == paragraph_index for line in body_lines)
                                 for paragraph_index in range(len(paragraphs))]

        docs.append({
            "task_id": task_id,
            "kind": kind,
            "style": style,
            "seed": document_seed,
            "fields": fields,
            "paragraphs": paragraphs,
            "paragraph_line_counts": paragraph_line_counts,
            "body_lines": body_lines,
            "print_font": None,
            "layout_seed": rng.randrange(1, 2**31 - 1),
            "hand_lines": field_lines + body_lines,
            "layout": {},
        })
    return docs


def load_styles(repo: Path, style_paths: list[Path], style_texts: list[str], demo_hwr200: bool = False) -> list[StyleRef]:
    if not style_paths:
        if not demo_hwr200:
            raise ValueError("Pass one or more --style-ref files, or explicitly opt into the bundled demo with --demo-hwr200")
        style_paths = [repo / "examples" / "ref_hwr200.npy"]
    elif demo_hwr200:
        raise ValueError("Use either --style-ref or --demo-hwr200, not both")
    if style_texts and len(style_texts) != len(style_paths):
        raise ValueError("Pass either zero --style-text values or one per --style-ref")
    styles = []
    for index, path in enumerate(style_paths):
        path = path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Style reference not found: {path}")
        if style_texts:
            text = style_texts[index]
        else:
            sidecar = path.with_suffix(".json")
            if sidecar.is_file():
                text = str(json.loads(sidecar.read_text(encoding="utf-8"))["text"])
            elif path.name == "ref_hwr200.npy":
                text = "незаменима, как средство развития"
            else:
                raise ValueError(f"Add a matching --style-text for reference {path}")
        styles.append(StyleRef(style_id=f"{index:02d}_{path.stem}", path=path, text=text))
    return styles


def font_at(path: Path, points: float, dpi: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), max(1, round(points * dpi / 72)))


def draw_print_text(draw: ImageDraw.ImageDraw, text: str, xy_mm: tuple[float, float], face: ImageFont.FreeTypeFont,
                    dpi: int, color: str = "#202020", anchor: str | None = None) -> None:
    xy = (mm_px(xy_mm[0], dpi), mm_px(xy_mm[1], dpi))
    draw.text(xy, text, font=face, fill=color, anchor=anchor)


def body_width(line: PlannedLine, out_dir: Path, rng: random.Random, target_height_mm: float,
               max_width: float) -> float:
    path = out_dir / "hand_lines" / f"{line.line_id}.png"
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        aspect = image.width / max(1, image.height)
    width = aspect * target_height_mm * rng.uniform(0.96, 1.05)
    return round(max(48.0, min(max_width, width)), 2)


def make_hand_line(line_id: str, text: str, role: str, paragraph: int = -1) -> PlannedLine:
    return PlannedLine(line_id=line_id, text=text, role=role, paragraph=paragraph)


def line_report(result: dict[str, Any]) -> dict[str, Any]:
    from scrawler.site_model import to_strokes

    return {
        "text": result["text"],
        "pick": int(result["pick"]),
        "cer": [round(float(value), 4) for value in result["cer"]],
        "cos": [round(float(value), 4) for value in result["cos"]],
        "attempts": [[[[round(float(x), 4), round(float(y), 4)] for x, y in stroke]
                      for stroke in to_strokes(candidate)] for candidate in result["lines"]],
    }


def split_overlong(text: str) -> tuple[str, str]:
    words = text.split()
    if len(words) < 2:
        raise ValueError(f"Scrawler cannot fit the single token into a line: {text}")
    target = sum(len(word) + 1 for word in words) / 2
    best_index, best_delta = 1, float("inf")
    current = 0
    for index in range(1, len(words)):
        current += len(words[index - 1]) + 1
        delta = abs(current - target)
        if delta < best_delta:
            best_index, best_delta = index, delta
    return " ".join(words[:best_index]), " ".join(words[best_index:])


def generate_line_chunks(model: Any, reference: Any, text: str, seed: int, attempts: int,
                         line_id: str, role: str, paragraph: int, max_splits: int = 4) -> list[tuple[PlannedLine, dict[str, Any]]]:
    try:
        result = model.write(text, reference, attempts=attempts, seed=seed)
    except ValueError as error:
        if "line is too long" not in str(error):
            raise
        if max_splits <= 0:
            raise ValueError(f"Line remains too long after splitting: {text}") from error
        left, right = split_overlong(text)
        first = generate_line_chunks(model, reference, left, seed, attempts, line_id + "a", role, paragraph, max_splits - 1)
        second = generate_line_chunks(model, reference, right, seed + 1009, attempts, line_id + "b", role, paragraph, max_splits - 1)
        return first + second
    if result["text"] != text:
        raise ValueError(f"Scrawler normalized text; refusing a label mismatch: {text!r} -> {result['text']!r}")
    return [(PlannedLine(line_id=line_id, text=text, role=role, paragraph=paragraph,
                         cer=float(result["cer"][result["pick"]]), closeness=float(result["cos"][result["pick"]])), result)]


def wrap_by_scrawler_duration(text: str, rng: random.Random, model: Any, reference: Any,
                              target_min: int = 1000, target_max: int = 1180,
                              max_chars: int = 44) -> list[str]:
    """Wrap prose using Scrawler's own duration planner, with a randomized line width."""
    words = text.split()

    def points(candidate: str) -> int:
        if model.clean(candidate) != candidate:
            raise ValueError(f"Unsupported Scrawler characters in paragraph text: {candidate!r}")
        durations = model._durations(candidate, reference["semb"])
        return sum(max(1, int(round(duration * reference["spread"]))) for duration in durations)

    lines: list[str] = []
    start = 0
    while start < len(words):
        target = rng.randint(target_min, target_max)
        line_words: list[str] = []
        end = start
        while end < len(words):
            candidate_words = words[start:end + 1]
            candidate = " ".join(candidate_words)
            if len(candidate) > max_chars and line_words:
                break
            if len(candidate) > max_chars:
                raise ValueError(f"Single word exceeds max line characters: {candidate!r}")
            duration = points(candidate)
            if duration > target and line_words:
                break
            if duration > 1190:
                if line_words:
                    break
                raise ValueError(f"Single word exceeds safe Scrawler duration: {candidate!r} ({duration})")
            line_words.append(words[end])
            end += 1
        if not line_words:
            raise RuntimeError("Scrawler duration wrapper failed to make progress")
        lines.append(" ".join(line_words))
        start = end
    return lines


def save_hand_line(out_dir: Path, line: PlannedLine, result: dict[str, Any], write_line_module: Any,
                   metrics: list[dict[str, Any]], task_id: str, style: StyleRef, seed: int) -> None:
    hand_dir = out_dir / "hand_lines"
    source_dir = out_dir / "source_lines" / line.line_id
    hand_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    selected = result["lines"][result["pick"]]
    placed = write_line_module.place(selected, 0)
    width, height = write_line_module.page_size([placed])
    raw_image = source_dir / "line_raw.png"
    cropped_image = hand_dir / f"{line.line_id}.png"
    write_line_module.write_png(placed, width, height, str(raw_image), 1.1)
    line.width, line.height = crop_to_ink(raw_image, cropped_image)
    report = line_report(result)
    (source_dir / "strokes.json").write_text(json.dumps({
        "reference_text": style.text,
        "lines": [report],
    }, ensure_ascii=False), encoding="utf-8")
    line.cer = float(result["cer"][result["pick"]])
    line.closeness = float(result["cos"][result["pick"]])
    metrics.append({
        "task_id": task_id,
        "line_id": line.line_id,
        "role": line.role,
        "style_id": style.style_id,
        "text": line.text,
        "cer_internal": line.cer,
        "style_closeness_internal": line.closeness,
        "attempts": len(result["cer"]),
        "seed": seed,
        "image": str((hand_dir / f"{line.line_id}.png").relative_to(out_dir)),
    })


def generate_lines(docs: list[dict[str, Any]], scrawler_repo: Path, out_dir: Path,
                   attempts: int, seed: int, metrics_path: Path, rewrap: bool = True,
                   max_line_chars: int = 44) -> list[dict[str, Any]]:
    existing_metrics = []
    if metrics_path.is_file():
        existing_metrics = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics_by_id = {row["line_id"]: row for row in existing_metrics}
    metrics = list(existing_metrics)

    sys.path.insert(0, str(scrawler_repo))
    import numpy as np
    import write_line as write_line_module
    from scrawler.common import DEVICE
    from scrawler.site_model import SiteModel

    print(f"Scrawler device: {DEVICE}")
    model = SiteModel("site")
    references: dict[str, Any] = {}
    styles = {doc["style"].style_id: doc["style"] for doc in docs}
    for style_id, style in styles.items():
        vector = np.load(style.path).astype(np.float32)
        references[style_id] = model.reference(vector, style.text)
        print(f"Loaded handwriting style {style_id} from {style.path}")

    if rewrap:
        for doc in docs:
            style = doc["style"]
            reference = references[style.style_id]
            field_lines = [line for line in doc["hand_lines"] if line.role != "paragraph"]
            body_lines: list[PlannedLine] = []
            paragraph_line_counts: list[int] = []
            paragraph_rng = random.Random(doc["seed"] ^ 0x5EED)
            for paragraph_index, paragraph in enumerate(doc["paragraphs"]):
                wrapped = wrap_by_scrawler_duration(paragraph, paragraph_rng, model, reference,
                                                    max_chars=max_line_chars)
                paragraph_line_counts.append(len(wrapped))
                for line_index, text in enumerate(wrapped, 1):
                    body_lines.append(make_hand_line(
                        f"{doc['task_id']}_body_{paragraph_index + 1}_{line_index:02d}",
                        text, "paragraph", paragraph_index
                    ))
            doc["body_lines"] = body_lines
            doc["paragraph_line_counts"] = paragraph_line_counts
            doc["hand_lines"] = field_lines + body_lines
        write_jsonl(out_dir / "plan.jsonl", make_plan_rows(docs))

    pending = []
    for doc in docs:
        for line in doc["hand_lines"]:
            image_path = out_dir / "hand_lines" / f"{line.line_id}.png"
            if line.line_id not in metrics_by_id or not image_path.is_file():
                pending.append((doc, line))
            else:
                metric = metrics_by_id[line.line_id]
                line.cer = float(metric["cer_internal"])
                line.closeness = float(metric["style_closeness_internal"])
                with Image.open(image_path) as image:
                    line.width, line.height = image.size
    if not pending:
        write_jsonl(metrics_path, metrics)
        return metrics

    pending_total = len(pending)
    complete = 0
    for doc in docs:
        style = doc["style"]
        reference = references[style.style_id]
        expanded: list[PlannedLine] = []
        for line_index, line in enumerate(doc["hand_lines"]):
            image_path = out_dir / "hand_lines" / f"{line.line_id}.png"
            metric = metrics_by_id.get(line.line_id)
            if metric is not None and image_path.is_file():
                line.cer = float(metric["cer_internal"])
                line.closeness = float(metric["style_closeness_internal"])
                with Image.open(image_path) as image:
                    line.width, line.height = image.size
                expanded.append(line)
                continue
            normalized = model.clean(line.text)
            if normalized != line.text:
                raise ValueError(f"Unsupported Scrawler characters in {line.line_id}: {line.text!r}")
            chunks = generate_line_chunks(model, reference, line.text, doc["seed"] + line_index * 31,
                                          attempts, line.line_id, line.role, line.paragraph)
            for chunk_offset, (chunk_line, result) in enumerate(chunks):
                save_hand_line(out_dir, chunk_line, result, write_line_module, metrics,
                               doc["task_id"], style, doc["seed"] + line_index * 31 + chunk_offset)
                append_jsonl(metrics_path, metrics[-1])
                metrics_by_id[chunk_line.line_id] = metrics[-1]
                expanded.append(chunk_line)
                complete += 1
                if complete % 5 == 0 or complete == pending_total:
                    print(f"Generated handwriting lines: {complete}/{pending_total} pending")
        doc["hand_lines"] = expanded
        doc["body_lines"] = [line for line in expanded if line.role == "paragraph"]
        doc["paragraph_line_counts"] = [sum(line.paragraph == index for line in doc["body_lines"])
                                        for index in range(len(doc["paragraphs"]))]
        write_jsonl(out_dir / "plan.jsonl", make_plan_rows(docs))
    write_jsonl(metrics_path, metrics)
    return metrics


def layout_contract(doc: dict[str, Any], out_dir: Path, rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fields = doc["fields"]
    body_lines = doc["body_lines"]
    table_top = rng.uniform(74, 84)
    table_header = rng.uniform(14, 17)
    table_row = rng.uniform(28, 33)
    section_y = table_top + table_header + table_row + rng.uniform(7, 10)
    body_start = section_y + 23
    body_line_count = max(1, len(body_lines))
    available_step = (239 - body_start) / max(1, body_line_count - 1)
    body_step = max(7.5, min(rng.uniform(10.1, 11.1), available_step))
    body_line_height = max(6.0, min(8.4, body_step - 0.9))
    buyer_y = min(257.0, max(246.0, body_start + len(body_lines) * body_step + 6))
    layout = {"table_top": table_top, "table_header": table_header, "table_row": table_row,
              "section_y": section_y, "body_start": body_start, "body_step": body_step,
              "body_line_height": body_line_height, "buyer_y": buyer_y}
    return [], layout


def layout_application(doc: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    title_y = rng.uniform(58, 69)
    request_y = title_y + rng.uniform(31, 34)
    body_start = request_y + rng.uniform(10, 12)
    paragraph_gap = rng.uniform(6, 9)
    body_line_count = max(1, len(doc["body_lines"]))
    available_step = (228 - body_start - paragraph_gap) / body_line_count
    body_step = max(7.3, min(rng.uniform(10.0, 11.0), available_step))
    body_line_height = max(5.8, min(8.5, body_step - 0.9))
    return {"title_y": title_y, "request_y": request_y, "body_start": body_start,
            "body_step": body_step, "body_line_height": body_line_height, "paragraph_gap": paragraph_gap,
            "header_x": rng.uniform(100, 116), "date_y": 239.0}


def render_contract_background(canvas: Image.Image, doc: dict[str, Any], layout: dict[str, Any], out_dir: Path,
                               print_font: Path, title_font: Path, dpi: int, rng: random.Random) -> list[dict[str, Any]]:
    draw = ImageDraw.Draw(canvas)
    regular = font_at(print_font, rng.uniform(10.5, 12), dpi)
    small = font_at(print_font, rng.uniform(9.5, 10.5), dpi)
    heading = font_at(title_font, rng.uniform(14, 17), dpi)
    fields = doc["fields"]
    title_y = rng.uniform(10, 17)
    draw_print_text(draw, "ДОГОВОР КУПЛИ-ПРОДАЖИ", (105, title_y), heading, dpi, anchor="mt")
    draw_print_text(draw, f"г. {fields['city']}", (20, title_y + 15), regular, dpi)
    draw_print_text(draw, fields["date"].strftime("%d.%m.%Y"), (150, title_y + 15), regular, dpi)
    draw_print_text(draw, "Продавец передает, а Покупатель принимает транспортное средство:", (20, title_y + 28), regular, dpi)
    draw_print_text(draw, "1. Предмет договора", (20, title_y + 44), heading, dpi)
    draw_print_text(draw, "Стороны согласовали следующие сведения:", (20, title_y + 56), regular, dpi)

    x0 = 20.0
    x1, x2, x3 = rng.uniform(95, 101), rng.uniform(140, 146), 190.0
    y0 = layout["table_top"]
    y1 = y0 + layout["table_header"]
    y2 = y1 + layout["table_row"]
    p0, p1, p2, p3 = (mm_px(value, dpi) for value in (x0, x1, x2, x3))
    q0, q1, q2 = (mm_px(value, dpi) for value in (y0, y1, y2))
    stroke = max(1, mm_px(0.25, dpi))
    draw.rectangle((p0, q0, p3, q2), outline="#222222", width=stroke)
    draw.line((p1, q0, p1, q2), fill="#222222", width=stroke)
    draw.line((p2, q0, p2, q2), fill="#222222", width=stroke)
    draw.line((p0, q1, p3, q1), fill="#222222", width=stroke)
    labels = [rng.choice(options) for options in (
        ("Марка, модель", "Модель автомобиля", "Автомобиль"),
        ("Год выпуска", "Год", "Год изготовления"),
        ("Цена, руб.", "Стоимость, руб.", "Цена договора, руб."),
    )]
    for x, label in zip((x0, x1, x2), labels):
        draw_print_text(draw, label, (x + 2, y0 + 4), small, dpi)
    section_y = layout["section_y"]
    draw_print_text(draw, "2. Расчеты и передача автомобиля", (20, section_y), heading, dpi)
    draw_print_text(draw, "Покупатель подтверждает получение транспортного средства.", (20, section_y + 12), regular, dpi)
    draw_print_text(draw, "Покупатель:", (20, layout["buyer_y"] + 2), regular, dpi)
    draw_print_text(draw, "Дата подписания:", (20, 278), regular, dpi)

    body_lines = [line for line in doc["body_lines"]]
    buyer = next(line for line in doc["hand_lines"] if line.role == "buyer")
    contract_date = next(line for line in doc["hand_lines"] if line.role == "date")
    image_blocks: list[dict[str, Any]] = []
    x_table = (x0, x1, x2)
    widths = (x1 - x0 - 5, x2 - x1 - 5, x3 - x2 - 5)
    for line, x, width in zip((line for line in doc["hand_lines"] if line.role == "table"), x_table, widths):
        image_blocks.append(image_block(line, x + 2, y0 + layout["table_header"] + 3, width, out_dir, 8.8, rng))
    for index, line in enumerate(body_lines):
        image_blocks.append(image_block(line, rng.uniform(21, 27), layout["body_start"] + index * layout["body_step"],
                                        158, out_dir, layout["body_line_height"], rng))
    image_blocks.append(image_block(buyer, 51, layout["buyer_y"], 86, out_dir, 8.4, rng))
    image_blocks.append(image_block(contract_date, 72, 275, 46, out_dir, 7.0, rng))
    return [
        {"text": "ДОГОВОР КУПЛИ-ПРОДАЖИ", "mode": "print", "render": False},
        {"text": f"г. {fields['city']}", "mode": "print", "render": False},
        {"text": fields["date"].strftime("%d.%m.%Y"), "mode": "print", "render": False},
        {"text": "Продавец передает, а Покупатель принимает транспортное средство:", "mode": "print", "render": False},
        {"text": "1. Предмет договора", "mode": "print", "render": False},
        {"text": "Стороны согласовали следующие сведения:", "mode": "print", "render": False},
        {"text": " | ".join(labels), "mode": "print", "render": False},
        *image_blocks[:3],
        {"text": "2. Расчеты и передача автомобиля", "mode": "print", "render": False},
        {"text": "Покупатель подтверждает получение транспортного средства.", "mode": "print", "render": False},
        *image_blocks[3:-2],
        {"text": "Покупатель:", "mode": "print", "render": False},
        image_blocks[-2],
        {"text": "Дата подписания:", "mode": "print", "render": False},
        image_blocks[-1],
    ]


def render_application_background(canvas: Image.Image, doc: dict[str, Any], layout: dict[str, Any],
                                  print_font: Path, title_font: Path, dpi: int, rng: random.Random,
                                  out_dir: Path) -> list[dict[str, Any]]:
    draw = ImageDraw.Draw(canvas)
    regular = font_at(print_font, rng.uniform(11, 12), dpi)
    small = font_at(print_font, rng.uniform(9.5, 10.5), dpi)
    heading = font_at(title_font, rng.uniform(14, 17), dpi)
    fields = doc["fields"]
    header_x = layout["header_x"]
    recipient = f"{fields['position']} {fields['organization']}"
    draw_print_text(draw, recipient, (header_x, 22), small, dpi)
    draw_print_text(draw, "от:", (header_x, 34), small, dpi)
    draw_print_text(draw, "ЗАЯВЛЕНИЕ", (105, layout["title_y"]), heading, dpi, anchor="mt")
    draw_print_text(draw, "Прошу:", (20, layout["request_y"]), regular, dpi)
    draw_print_text(draw, "Дата:", (20, layout["date_y"]), regular, dpi)
    draw_print_text(draw, "Подпись:", (119, layout["date_y"]), regular, dpi)

    applicant = next(line for line in doc["hand_lines"] if line.role == "applicant")
    application_date = next(line for line in doc["hand_lines"] if line.role == "date")
    signature = next(line for line in doc["hand_lines"] if line.role == "signature")
    body_lines = doc["body_lines"]
    blocks = [
        {"text": recipient, "mode": "print", "render": False},
        {"text": "от:", "mode": "print", "render": False},
        image_block(applicant, header_x + 9, 30, 82, out_dir, 8.2, rng),
        {"text": "ЗАЯВЛЕНИЕ", "mode": "print", "render": False},
        {"text": "Прошу:", "mode": "print", "render": False},
    ]
    y = layout["body_start"]
    break_at = doc["paragraph_line_counts"][0]
    for index, line in enumerate(body_lines):
        if index == break_at:
            y += layout["paragraph_gap"]
        blocks.append(image_block(line, rng.uniform(21, 27), y, 158, out_dir, layout["body_line_height"], rng))
        y += layout["body_step"]
    blocks.extend([
        {"text": "Дата:", "mode": "print", "render": False},
        image_block(application_date, 35, layout["date_y"] - 3, 70, out_dir, 6.3, rng),
        {"text": "Подпись:", "mode": "print", "render": False},
        image_block(signature, 143, layout["date_y"] - 3, 61, out_dir, 8.0, rng),
    ])
    return blocks


def image_block(line: PlannedLine, x: float, y: float, max_width: float, out_dir: Path,
                target_height: float, rng: random.Random) -> dict[str, Any]:
    image_path = out_dir / "hand_lines" / f"{line.line_id}.png"
    with Image.open(image_path) as image:
        aspect = image.width / max(1, image.height)
    width = min(max_width, max(40.0, aspect * target_height * rng.uniform(0.96, 1.04)))
    return {"text": line.text, "mode": "image", "image": f"hand_lines/{line.line_id}.png",
            "x_mm": round(x, 2), "y_mm": round(y, 2), "width_mm": round(width, 2)}


def make_style_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--style-ref", action="append", type=Path, default=[], help="Scrawler .npy reference; repeat for a writer pool")
    parser.add_argument("--style-text", action="append", default=[], help="Exact text for each --style-ref, in the same order")
    parser.add_argument("--demo-hwr200", action="store_true", help="Explicitly use Scrawler's bundled HWR200 demo style (smoke only)")


def make_plan_rows(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for doc in docs:
        rows.append({
            "task_id": doc["task_id"],
            "kind": doc["kind"],
            "style_id": doc["style"].style_id,
            "word_count": paragraph_word_count(doc["paragraphs"]),
            "paragraphs": doc["paragraphs"],
            "line_chunks": [line.text for line in doc["body_lines"]],
            "paragraph_line_counts": doc["paragraph_line_counts"],
            "seed": doc["seed"],
            "layout_seed": doc["layout_seed"],
            "hand_lines": [{"line_id": line.line_id, "text": line.text, "role": line.role,
                            "paragraph": line.paragraph} for line in doc["hand_lines"]],
            "fields": {key: (value["full"] if isinstance(value, dict) and "full" in value else
                             value.isoformat() if isinstance(value, date) else value)
                       for key, value in doc["fields"].items()},
        })
    return rows


def load_existing_run(out_dir: Path) -> tuple[list[dict[str, Any]], list[StyleRef], dict[str, Any]]:
    style_rows = json.loads((out_dir / "styles.json").read_text(encoding="utf-8"))
    styles = [StyleRef(row["style_id"], Path(row["path"]), row["reference_text"]) for row in style_rows]
    by_style = {style.style_id: style for style in styles}
    plan_rows = [json.loads(line) for line in (out_dir / "plan.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    metric_path = out_dir / "line_metrics.jsonl"
    metric_rows = ([json.loads(line) for line in metric_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                   if metric_path.is_file() else [])
    metrics_by_task: dict[str, list[dict[str, Any]]] = {}
    for metric in metric_rows:
        metrics_by_task.setdefault(metric["task_id"], []).append(metric)

    docs = []
    for row in plan_rows:
        task_id = row["task_id"]
        kind = row["kind"]
        fields = dict(row["fields"])
        fields["date"] = date.fromisoformat(fields["date"])
        if kind == "contract":
            full = fields["buyer"]
            parts = full.split()
            fields["buyer"] = {"full": full, "last": parts[0], "first": parts[1] if len(parts) > 1 else "",
                               "patronymic": parts[2] if len(parts) > 2 else ""}
        else:
            full = fields["applicant"]
            parts = full.split()
            fields["applicant"] = {"full": full, "last": parts[0], "first": parts[1] if len(parts) > 1 else "",
                                   "patronymic": parts[2] if len(parts) > 2 else ""}
        task_metrics = {metric["line_id"]: metric for metric in metrics_by_task.get(task_id, [])}
        planned_lines = row.get("hand_lines")
        if planned_lines is None:
            planned_lines = [{"line_id": metric["line_id"], "text": metric["text"], "role": metric["role"],
                              "paragraph": int(re.search(r"_body_(\d+)_", metric["line_id"]).group(1)) - 1
                              if re.search(r"_body_(\d+)_", metric["line_id"]) else -1}
                             for metric in metrics_by_task.get(task_id, [])]
        hand_lines: list[PlannedLine] = []
        for planned in planned_lines:
            line_id = planned["line_id"]
            metric = task_metrics.get(line_id)
            line = PlannedLine(line_id, planned["text"], planned["role"], int(planned.get("paragraph", -1)),
                               float(metric["cer_internal"]) if metric else None,
                               float(metric["style_closeness_internal"]) if metric else None)
            image_path = out_dir / (metric["image"] if metric else f"hand_lines/{line_id}.png")
            if image_path.is_file():
                raw_path = out_dir / "source_lines" / line.line_id / "line_raw.png"
                if not raw_path.exists():
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image_path, raw_path)
                line.width, line.height = crop_to_ink(image_path, image_path)
            hand_lines.append(line)
        body_lines = [line for line in hand_lines if line.role == "paragraph"]
        paragraph_count = len(row["paragraphs"])
        paragraph_line_counts = [sum(line.paragraph == index for line in body_lines) for index in range(paragraph_count)]
        layout_seed = row.get("layout_seed")
        if layout_seed is None:
            digest = hashlib.sha256(f"{task_id}:{row.get('seed', 0)}".encode("utf-8")).digest()
            layout_seed = int.from_bytes(digest[:8], "big")
        docs.append({
            "task_id": task_id,
            "kind": kind,
            "style": by_style[row["style_id"]],
            "seed": int(row.get("seed", 0)),
            "fields": fields,
            "paragraphs": row["paragraphs"],
            "paragraph_line_counts": paragraph_line_counts,
            "body_lines": body_lines,
            "hand_lines": hand_lines,
            "layout_seed": int(layout_seed),
        })
    run_config_path = out_dir / "run_config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8")) if run_config_path.is_file() else {}
    summary = {
        "count": len(docs),
        "contracts": sum(doc["kind"] == "contract" for doc in docs),
        "applications": sum(doc["kind"] == "application" for doc in docs),
        "split": run_config.get("split", "train"),
        "styles": style_rows,
        "resumed": True,
    }
    return docs, styles, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scrawler-repo", type=Path, required=True, help="Path to a local Scrawler-open clone")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory; must not exist")
    parser.add_argument("--count", type=int, default=100, help="Number of A4 pages (default: 100)")
    parser.add_argument("--contract-fraction", type=float, default=0.5, help="Fraction of sale contracts")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--attempts", type=int, default=4, help="Scrawler candidates per line")
    parser.add_argument("--min-body-words", type=int, default=30)
    parser.add_argument("--max-body-words", type=int, default=40)
    parser.add_argument("--max-line-chars", type=int, default=36)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--print-font", action="append", type=Path, default=[])
    parser.add_argument("--split", default="train", choices=("train", "pilot"))
    parser.add_argument("--dry-run", action="store_true", help="Create and validate the text/layout plan without Scrawler inference")
    parser.add_argument("--resume", action="store_true", help="Reuse an existing plan and generated line images; continue page composition")
    make_style_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0 <= args.contract_fraction <= 1:
        raise SystemExit("--contract-fraction must be in [0, 1]")
    if not 1 <= args.attempts <= 8:
        raise SystemExit("--attempts must be between 1 and 8")
    if not 30 <= args.min_body_words <= args.max_body_words <= 40:
        raise SystemExit("body word limits must satisfy 30 <= min <= max <= 40")
    if args.max_line_chars < 28 or args.max_line_chars > 48:
        raise SystemExit("--max-line-chars must be between 28 and 48")
    scrawler_repo = args.scrawler_repo.expanduser().resolve()
    if not (scrawler_repo / "write_line.py").is_file():
        raise SystemExit(f"Scrawler repository not found: {scrawler_repo}")
    metrics_path = args.output_dir / "line_metrics.jsonl"
    if args.resume:
        if not args.output_dir.is_dir():
            raise SystemExit(f"Cannot resume; output directory not found: {args.output_dir}")
        if args.dry_run:
            raise SystemExit("--resume and --dry-run cannot be combined")
        docs, styles, summary = load_existing_run(args.output_dir)
        metrics = generate_lines(docs, scrawler_repo, args.output_dir, args.attempts, args.seed,
                                 metrics_path, rewrap=False, max_line_chars=args.max_line_chars)
        print(f"Reusing or completing {len(metrics)} generated handwriting lines.")
    else:
        if args.output_dir.exists():
            raise SystemExit(f"Output directory already exists: {args.output_dir}")
        args.output_dir.mkdir(parents=True)
        styles = load_styles(scrawler_repo, args.style_ref, args.style_text, args.demo_hwr200)
        docs = build_documents(args.count, args.seed, args.contract_fraction, styles)
        summary = {
            "count": len(docs),
            "contracts": sum(doc["kind"] == "contract" for doc in docs),
            "applications": sum(doc["kind"] == "application" for doc in docs),
            "seed": args.seed,
            "styles": [{"style_id": style.style_id, "path": str(style.path), "reference_text": style.text} for style in styles],
            "attempts": args.attempts,
            "split": args.split,
        }
        (args.output_dir / "styles.json").write_text(json.dumps(summary["styles"], ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output_dir / "run_config.json").write_text(json.dumps({
            "seed": args.seed, "count": args.count, "contract_fraction": args.contract_fraction,
            "attempts": args.attempts, "split": args.split,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        write_jsonl(args.output_dir / "plan.jsonl", make_plan_rows(docs))
        if args.dry_run:
            (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Dry-run plan: {args.output_dir / 'plan.jsonl'}")
            print(f"Pages: {summary['count']} (contracts={summary['contracts']}, applications={summary['applications']})")
            return

        print(f"Generating {args.count} pages with {len(styles)} available style reference(s).")
        print("One style reference is assigned per document and used for all of its handwritten lines.")
        if len(styles) == 1:
            print("WARNING: one reference creates one writer style across the whole dataset; add more --style-ref files for writer diversity.")
        generate_lines(docs, scrawler_repo, args.output_dir, args.attempts, args.seed, metrics_path,
                       max_line_chars=args.max_line_chars)
        write_jsonl(args.output_dir / "plan.jsonl", make_plan_rows(docs))

    font_pool = args.print_font or [DEFAULT_PRINT_FONT]
    font_pool = [path.expanduser().resolve() for path in font_pool]
    for path in font_pool:
        if not path.is_file():
            raise SystemExit(f"Print font not found: {path}")
    title_font = DEFAULT_TITLE_FONT if DEFAULT_TITLE_FONT.is_file() else font_pool[0]
    input_rows = []
    source_split = summary.get("split", args.split)
    for doc in docs:
        rng = random.Random(doc["layout_seed"])
        doc["print_font"] = rng.choice(font_pool)
        canvas = Image.new("RGB", (mm_px(A4_W_MM, args.dpi), mm_px(A4_H_MM, args.dpi)), "#fffefa")
        if doc["kind"] == "contract":
            _, layout = layout_contract(doc, args.output_dir, rng)
            doc["layout"] = layout
            blocks = render_contract_background(canvas, doc, layout, args.output_dir, doc["print_font"], title_font, args.dpi, rng)
        else:
            layout = layout_application(doc, rng)
            doc["layout"] = layout
            blocks = render_application_background(canvas, doc, layout, doc["print_font"], title_font,
                                                   args.dpi, rng, args.output_dir)
        background = args.output_dir / "backgrounds" / f"{doc['task_id']}.png"
        background.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(background, format="PNG", optimize=True)
        input_rows.append({
            "task_id": doc["task_id"],
            "source_dataset": "scrawler_open_a4_mixed_batch_v1",
            "source_split": source_split,
            "style_id": doc["style"].style_id,
            "background": str(background.relative_to(args.output_dir)),
            "degradation": rng.choices(("none", "light", "medium"), (0.55, 0.35, 0.10))[0],
            "blocks": blocks,
        })
    input_path = args.output_dir / "documents.jsonl"
    write_jsonl(input_path, input_rows)
    page_dir = args.output_dir / "pages"
    manifest = args.output_dir / "manifest.jsonl"
    subprocess_run = [
        sys.executable, str(COMPOSITOR), "--input", str(input_path), "--out-dir", str(page_dir),
        "--manifest", str(manifest), "--dpi", str(args.dpi), "--seed", str(args.seed),
    ]
    import subprocess
    subprocess.run(subprocess_run, check=True)
    summary.update({
        "output_dir": str(args.output_dir.resolve()),
        "manifest": str(manifest.resolve()),
        "dpi": args.dpi,
        "line_count": len(metrics_path.read_text(encoding="utf-8").splitlines()),
        "print_fonts": [str(path) for path in font_pool],
    })
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated pages: {page_dir}")
    print(f"Manifest: {manifest}")
    print(f"Line metrics: {metrics_path}")


if __name__ == "__main__":
    main()
