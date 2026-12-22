#!/usr/bin/env python3
"""Crop Scrawler lines and compose two labelled A4 pilot documents."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
COMPOSITOR = ROOT.parents[1] / "solutions" / "01_a4_compositor" / "render_a4.py"
DEFAULT_PRINT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def mm(value: float, dpi: int) -> int:
    return round(value * dpi / 25.4)


def font(path: str, points: float, dpi: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, max(1, round(points * dpi / 72)))


def printed_page(path: Path, dpi: int, print_font: str, title_font: str, draw_content) -> None:
    page = Image.new("RGB", (mm(210, dpi), mm(297, dpi)), "#fffefa")
    draw = ImageDraw.Draw(page)
    draw_content(draw, dpi, print_font, title_font)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path, format="PNG", optimize=True)


def draw_contract(draw: ImageDraw.ImageDraw, dpi: int, regular: str, title: str) -> None:
    draw.text((mm(105, dpi), mm(11, dpi)), "ДОГОВОР КУПЛИ-ПРОДАЖИ", font=font(title, 16, dpi),
              fill="#111111", anchor="mt")
    body = font(regular, 11, dpi)
    small = font(regular, 10, dpi)
    draw.text((mm(20, dpi), mm(25, dpi)), "г. Москва", font=body, fill="#202020")
    draw.text((mm(135, dpi), mm(25, dpi)), "21 декабря 2026 г.", font=body, fill="#202020")
    draw.text((mm(20, dpi), mm(37, dpi)), "Продавец передает, а Покупатель принимает транспортное средство:",
              font=body, fill="#202020")
    draw.text((mm(20, dpi), mm(51, dpi)), "1. Предмет договора", font=font(title, 12, dpi), fill="#111111")
    draw.text((mm(20, dpi), mm(63, dpi)), "Стороны согласовали следующие сведения:", font=body, fill="#202020")

    x0, x1, x2, x3 = (mm(x, dpi) for x in (20, 98, 143, 190))
    y0, y1, y2 = (mm(y, dpi) for y in (75, 91, 123))
    draw.rectangle((x0, y0, x3, y2), outline="#222222", width=max(1, mm(0.25, dpi)))
    draw.line((x1, y0, x1, y2), fill="#222222", width=max(1, mm(0.25, dpi)))
    draw.line((x2, y0, x2, y2), fill="#222222", width=max(1, mm(0.25, dpi)))
    draw.line((x0, y1, x3, y1), fill="#222222", width=max(1, mm(0.25, dpi)))
    draw.text((x0 + mm(2, dpi), y0 + mm(4, dpi)), "Марка, модель", font=small, fill="#222222")
    draw.text((x1 + mm(2, dpi), y0 + mm(4, dpi)), "Год выпуска", font=small, fill="#222222")
    draw.text((x2 + mm(2, dpi), y0 + mm(4, dpi)), "Цена, руб.", font=small, fill="#222222")

    draw.text((mm(20, dpi), mm(133, dpi)), "2. Расчеты и передача автомобиля", font=font(title, 12, dpi), fill="#111111")
    draw.text((mm(20, dpi), mm(145, dpi)), "Покупатель подтверждает получение транспортного средства.", font=body,
              fill="#202020")
    draw.text((mm(20, dpi), mm(246, dpi)), "Покупатель:", font=body, fill="#202020")
    draw.text((mm(20, dpi), mm(276, dpi)), "Дата подписания:", font=body, fill="#202020")


def draw_application(draw: ImageDraw.ImageDraw, dpi: int, regular: str, title: str) -> None:
    body = font(regular, 12, dpi)
    small = font(regular, 11, dpi)
    draw.text((mm(108, dpi), mm(22, dpi)), "Генеральному директору ООО «Север»", font=small, fill="#202020")
    draw.text((mm(108, dpi), mm(34, dpi)), "от:", font=small, fill="#202020")
    draw.text((mm(105, dpi), mm(61, dpi)), "ЗАЯВЛЕНИЕ", font=font(title, 16, dpi), fill="#111111", anchor="mt")
    draw.text((mm(20, dpi), mm(93, dpi)), "Прошу:", font=body, fill="#202020")
    draw.text((mm(20, dpi), mm(238, dpi)), "Дата:", font=body, fill="#202020")
    draw.text((mm(119, dpi), mm(238, dpi)), "Подпись:", font=body, fill="#202020")


def crop_hand_lines(dpi: int) -> dict[str, dict[str, object]]:
    specs = {
        "car_model": ("car_model", "Тойота Камри"),
        "year": ("year", "2019 года выпуска"),
        "price": ("price", "350000"),
        "name": ("name", "Иванов Иван Иванович"),
        "contract_paragraph_1": ("contract_paragraph_1", "Автомобиль лично осмотрен, кузов и салон"),
        "contract_paragraph_2": ("contract_paragraph_2", "автомобиля проверены; замечаний по"),
        "contract_paragraph_3": ("contract_paragraph_3", "внешнему виду и комплектности нет."),
        "contract_paragraph_4": ("contract_paragraph_4", "Ключи и документы получены покупателем."),
        "contract_paragraph_5": ("contract_paragraph_5", "Состояние автомобиля мне хорошо"),
        "contract_paragraph_6": ("contract_paragraph_6", "известно, претензий к продавцу не имею."),
        "applicant_name": ("applicant_name", "Соколова Дарья Андреевна"),
        "application_paragraph_1": ("application_paragraph_1", "Прошу выдать заверенную копию"),
        "application_paragraph_2": ("application_paragraph_2", "договора, также копию акта"),
        "application_paragraph_3": ("application_paragraph_3", "приема-передачи."),
        "application_paragraph_4": ("application_paragraph_4", "Эти документы нужны для"),
        "application_paragraph_5": ("application_paragraph_5", "регистрации автомобиля. Регистрацию"),
        "application_paragraph_6": ("application_paragraph_6", "планирую провести по месту"),
        "application_paragraph_7": ("application_paragraph_7", "жительства. Оригиналы готова"),
        "application_paragraph_8": ("application_paragraph_8", "предъявить при обращении, ответ"),
        "application_paragraph_9": ("application_paragraph_9", "прошу направить по указанному адресу."),
        "application_signature": ("application_signature", "Соколова"),
        "date": ("date", "21.12.2026"),
        "application_date": ("application_date", "22 декабря 2026 года"),
    }
    out = ROOT / "hand_lines"
    out.mkdir(exist_ok=True)
    expected_pngs = {f"{key}.png" for key in specs}
    for stale_png in out.glob("*.png"):
        if stale_png.name not in expected_pngs:
            stale_png.unlink()
    rows = {}
    for key, (source_name, text) in specs.items():
        source = ROOT / "source_lines" / source_name / "line.png"
        stroke_data = json.loads((ROOT / "source_lines" / source_name / "strokes.json").read_text(encoding="utf-8"))
        line_data = stroke_data["lines"][0]
        pick = int(line_data["pick"])
        image = Image.open(source).convert("RGB")
        gray = ImageOps.grayscale(image)
        bbox = gray.point(lambda v: 255 if v < 242 else 0).getbbox()
        if bbox is None:
            raise RuntimeError(f"No ink found in {source}")
        left, top, right, bottom = bbox
        pad_x, pad_y = max(6, image.width // 180), max(5, image.height // 16)
        crop = image.crop((max(0, left-pad_x), max(0, top-pad_y),
                           min(image.width, right+pad_x), min(image.height, bottom+pad_y)))
        target = out / f"{key}.png"
        crop.save(target, optimize=True)
        rows[key] = {
            "text": text,
            "image": f"hand_lines/{key}.png",
            "cer_internal": float(line_data["cer"][pick]),
            "style_closeness_internal": float(line_data["cos"][pick]),
            "source": f"source_lines/{source_name}/line.png",
        }
    metric_path = out / "metrics.jsonl"
    metric_path.write_text(
        "".join(json.dumps({"key": key, **value}, ensure_ascii=False) + "\n"
                for key, value in rows.items()),
        encoding="utf-8",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--print-font", default=DEFAULT_PRINT_FONT)
    args = parser.parse_args()
    if not Path(args.print_font).is_file():
        parser.error(f"Print font not found: {args.print_font}")
    title_font = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
    if not Path(title_font).is_file():
        title_font = args.print_font

    lines = crop_hand_lines(args.dpi)
    bg_dir = ROOT / "backgrounds"
    printed_page(bg_dir / "contract.png", args.dpi, args.print_font, title_font, draw_contract)
    printed_page(bg_dir / "application.png", args.dpi, args.print_font, title_font, draw_application)

    def printed(text: str) -> dict[str, object]:
        return {"text": text, "mode": "print", "render": False, "include_in_gt": True}

    def image(key: str, x: float, y: float, width: float) -> dict[str, object]:
        item = lines[key]
        return {"text": item["text"], "mode": "image", "image": item["image"],
                "x_mm": x, "y_mm": y, "width_mm": width}

    docs = [
        {
            "task_id": "scrawler_contract_a4_pilot",
            "source_split": "pilot",
            "source_dataset": "scrawler_open_hwr200_reference_demo",
            "style_id": "scrawler_hwr200_reference",
            "background": "backgrounds/contract.png",
            "handwriting_ratio": 0.24,
            "degradation": "none",
            "blocks": [
                printed("ДОГОВОР КУПЛИ-ПРОДАЖИ"), printed("г. Москва"), printed("21 декабря 2026 г."),
                printed("Продавец передает, а Покупатель принимает транспортное средство:"),
                printed("1. Предмет договора"), printed("Стороны согласовали следующие сведения:"),
                printed("Марка, модель | Год выпуска | Цена, руб."),
                image("car_model", 22, 100, 72), image("year", 100, 100, 40), image("price", 145, 100, 43),
                printed("2. Расчеты и передача автомобиля"),
                printed("Покупатель подтверждает получение транспортного средства."),
                image("contract_paragraph_1", 22, 153, 136),
                image("contract_paragraph_2", 26, 166, 130),
                image("contract_paragraph_3", 23, 179, 116),
                image("contract_paragraph_4", 22, 192, 164),
                image("contract_paragraph_5", 25, 205, 149),
                image("contract_paragraph_6", 24, 218, 134),
                printed("Покупатель:"), image("name", 51, 243, 81),
                printed("Дата подписания:"), image("date", 72, 273, 36),
            ],
        },
        {
            "task_id": "scrawler_application_a4_pilot",
            "source_split": "pilot",
            "source_dataset": "scrawler_open_hwr200_reference_demo",
            "style_id": "scrawler_hwr200_reference",
            "background": "backgrounds/application.png",
            "handwriting_ratio": 0.45,
            "degradation": "none",
            "blocks": [
                printed("Генеральному директору ООО «Север»"), printed("от:"), image("applicant_name", 117, 30, 75),
                printed("ЗАЯВЛЕНИЕ"), printed("Прошу:"),
                image("application_paragraph_1", 22, 105, 105),
                image("application_paragraph_2", 25, 117, 114),
                image("application_paragraph_3", 22, 129, 88),
                image("application_paragraph_4", 25, 151, 89),
                image("application_paragraph_5", 22, 163, 149),
                image("application_paragraph_6", 25, 175, 103),
                image("application_paragraph_7", 22, 187, 122),
                image("application_paragraph_8", 25, 199, 130),
                image("application_paragraph_9", 22, 211, 134),
                printed("Дата:"), image("application_date", 35, 235, 66),
                printed("Подпись:"), image("application_signature", 143, 235, 61),
            ],
        },
    ]
    for document in docs:
        handwritten_words = sum(
            len(str(block.get("text", "")).split())
            for block in document["blocks"]
            if block.get("mode") == "image"
        )
        if not 30 <= handwritten_words <= 40:
            raise ValueError(
                f"{document['task_id']} has {handwritten_words} handwritten words; expected 30..40"
            )
        print(f"{document['task_id']} handwritten words: {handwritten_words}")
    input_path = ROOT / "documents.jsonl"
    input_path.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs), encoding="utf-8")
    out_dir = ROOT / "pages"
    manifest = ROOT / "manifest.jsonl"
    subprocess.run([
        sys.executable, str(COMPOSITOR), "--input", str(input_path), "--out-dir", str(out_dir),
        "--manifest", str(manifest), "--dpi", str(args.dpi), "--seed", "20261222",
    ], check=True)
    print(f"Pilot artifacts: {ROOT}")


if __name__ == "__main__":
    main()
