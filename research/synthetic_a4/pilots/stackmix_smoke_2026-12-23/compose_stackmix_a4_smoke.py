#!/usr/bin/env python3
"""Generate two StackMix table values and place them on a printed A4 contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
COMPOSITOR = ROOT.parents[1] / "solutions" / "01_a4_compositor" / "render_a4.py"


def mm(value: float, dpi: int) -> int:
    return round(value * dpi / 25.4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stackmix-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fragment-bank", type=Path,
                        default=ROOT / "output_native_mwe" / "data")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"Output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    sys.path.insert(0, str(args.stackmix_repo.expanduser().resolve()))
    from src.stackmix import StackMix

    stackmix = StackMix(
        mwe_tokens_dir=str(args.fragment_bank.resolve()),
        data_dir=str(args.fragment_bank.resolve()),
        dataset_name="digits",
        image_h=64,
        p_background_smoothing=0.0,
    )
    stackmix.load()
    price = stackmix.run_stackmix("350000", tokenizer=stackmix.tokenizers[6])
    year = stackmix.run_stackmix("2019", tokenizer=stackmix.tokenizers[4])
    if price is None or year is None:
        raise RuntimeError("StackMix could not build one of the table values from the smoke bank")

    hand_dir = args.output_dir / "hand_lines"
    hand_dir.mkdir()
    price_path = hand_dir / "price.png"
    year_path = hand_dir / "year.png"
    cv2.imwrite(str(price_path), price)
    cv2.imwrite(str(year_path), year)

    dpi = 300
    page = Image.new("RGB", (mm(210, dpi), mm(297, dpi)), "#fffefa")
    draw = ImageDraw.Draw(page)
    regular_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
    title_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
    regular = ImageFont.truetype(str(regular_path), round(11 * dpi / 72))
    small = ImageFont.truetype(str(regular_path), round(10 * dpi / 72))
    title = ImageFont.truetype(str(title_path), round(16 * dpi / 72))
    draw.text((mm(105, dpi), mm(16, dpi)), "ДОГОВОР КУПЛИ-ПРОДАЖИ", font=title, fill="#111", anchor="mt")
    draw.text((mm(20, dpi), mm(34, dpi)), "г. Москва", font=regular, fill="#202020")
    draw.text((mm(142, dpi), mm(34, dpi)), "24.02.2025", font=regular, fill="#202020")
    draw.text((mm(20, dpi), mm(52, dpi)), "Продавец передает, а Покупатель принимает автомобиль:", font=regular, fill="#202020")
    draw.text((mm(20, dpi), mm(72, dpi)), "1. Предмет договора", font=title, fill="#111")
    draw.text((mm(20, dpi), mm(86, dpi)), "Стороны согласовали следующие сведения:", font=regular, fill="#202020")

    x0, x1, x2, x3 = (mm(value, dpi) for value in (20, 98, 143, 190))
    y0, y1, y2 = (mm(value, dpi) for value in (101, 117, 150))
    rule = max(1, mm(0.25, dpi))
    draw.rectangle((x0, y0, x3, y2), outline="#222", width=rule)
    draw.line((x1, y0, x1, y2), fill="#222", width=rule)
    draw.line((x2, y0, x2, y2), fill="#222", width=rule)
    draw.line((x0, y1, x3, y1), fill="#222", width=rule)
    draw.text((x0 + mm(2, dpi), y0 + mm(4, dpi)), "Марка, модель", font=small, fill="#222")
    draw.text((x1 + mm(2, dpi), y0 + mm(4, dpi)), "Год", font=small, fill="#222")
    draw.text((x2 + mm(2, dpi), y0 + mm(4, dpi)), "Цена, руб.", font=small, fill="#222")
    draw.text((mm(20, dpi), mm(166, dpi)), "2. Расчеты и передача автомобиля", font=title, fill="#111")
    draw.text((mm(20, dpi), mm(181, dpi)), "Покупатель подтверждает получение транспортного средства.", font=regular, fill="#202020")
    draw.text((mm(20, dpi), mm(249, dpi)), "Покупатель: Иванов Иван Иванович", font=regular, fill="#202020")
    draw.text((mm(20, dpi), mm(270, dpi)), "Дата подписания: 24.02.2025", font=regular, fill="#202020")

    background_dir = args.output_dir / "backgrounds"
    background_dir.mkdir()
    background = background_dir / "contract.png"
    page.save(background, format="PNG", optimize=True)
    doc = {
        "task_id": "stackmix_contract_field_smoke",
        "source_dataset": "stackmix_manual_numeric_fragment_smoke",
        "source_split": "pilot",
        "style_id": "stackmix_hwr200_numeric_fragment_bank",
        "background": "backgrounds/contract.png",
        "degradation": "none",
        "blocks": [
            {"text": "ДОГОВОР КУПЛИ-ПРОДАЖИ", "mode": "print", "render": False},
            {"text": "г. Москва", "mode": "print", "render": False},
            {"text": "24.02.2025", "mode": "print", "render": False},
            {"text": "Продавец передает, а Покупатель принимает автомобиль:", "mode": "print", "render": False},
            {"text": "1. Предмет договора", "mode": "print", "render": False},
            {"text": "Стороны согласовали следующие сведения:", "mode": "print", "render": False},
            {"text": "Марка, модель | Год | Цена, руб.", "mode": "print", "render": False},
            {"text": "Тойота Камри", "mode": "print", "render": False},
            {"text": "2019", "mode": "image", "image": "hand_lines/year.png", "x_mm": 100, "y_mm": 124, "width_mm": 40},
            {"text": "350000", "mode": "image", "image": "hand_lines/price.png", "x_mm": 145, "y_mm": 124, "width_mm": 43},
            {"text": "2. Расчеты и передача автомобиля", "mode": "print", "render": False},
            {"text": "Покупатель подтверждает получение транспортного средства.", "mode": "print", "render": False},
            {"text": "Покупатель: Иванов Иван Иванович", "mode": "print", "render": False},
            {"text": "Дата подписания: 24.02.2025", "mode": "print", "render": False},
        ],
    }
    input_path = args.output_dir / "documents.jsonl"
    input_path.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")
    pages = args.output_dir / "pages"
    manifest = args.output_dir / "manifest.jsonl"
    import subprocess
    subprocess.run([
        sys.executable, str(COMPOSITOR), "--input", str(input_path), "--out-dir", str(pages),
        "--manifest", str(manifest), "--dpi", str(dpi), "--seed", "20261223",
    ], check=True)
    print(f"StackMix A4 smoke page: {pages / 'stackmix_contract_field_smoke.png'}")


if __name__ == "__main__":
    main()
