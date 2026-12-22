#!/usr/bin/env python3
"""Render labelled A4 documents with printed and handwritten text blocks.

This is a deterministic baseline compositor, not a handwriting model. Handwritten
blocks can use a Cyrillic handwriting font or a line image produced by another
generator. The output manifest follows the task_id/image/gt schema used by this
repository's full-page OCR benchmark and Qwen SFT converter.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0


def stable_rng(seed: int, task_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def mm_to_px(value: float, dpi: int) -> int:
    return round(value * dpi / 25.4)


def load_font(path: str | Path, point_size: float, dpi: int) -> ImageFont.FreeTypeFont:
    font_path = Path(path).expanduser()
    if not font_path.is_file():
        raise FileNotFoundError(f"Font file not found: {font_path}")
    pixel_size = max(1, round(point_size * dpi / 72.0))
    try:
        return ImageFont.truetype(str(font_path), pixel_size)
    except OSError as exc:
        raise ValueError(f"Cannot load font {font_path}: {exc}") from exc


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if font.getlength(candidate) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def image_text_mask(image: Image.Image) -> Image.Image:
    luminance = ImageOps.grayscale(image)
    mask = ImageOps.invert(luminance)
    # Suppress faint background texture while keeping light pen strokes.
    return mask.point(lambda value: 0 if value < 10 else min(255, round((value - 10) * 1.08)))


def place_image_block(
    canvas: Image.Image,
    block: dict[str, Any],
    input_dir: Path,
    dpi: int,
    x: int,
    y: int,
) -> tuple[int, int]:
    image_ref = block.get("image")
    if not isinstance(image_ref, str) or not image_ref:
        raise ValueError("An image block needs an image path")
    source_path = Path(image_ref).expanduser()
    if not source_path.is_absolute():
        source_path = input_dir / source_path
    source = Image.open(source_path).convert("RGB")
    target_width = mm_to_px(float(block.get("width_mm", 70)), dpi)
    if target_width <= 0:
        raise ValueError("Image block width_mm must be positive")
    target_height = max(1, round(source.height * target_width / source.width))
    source = source.resize((target_width, target_height), Image.Resampling.LANCZOS)
    mask = image_text_mask(source)
    opacity = float(block.get("opacity", 1.0))
    if not 0 <= opacity <= 1:
        raise ValueError("Image block opacity must be between 0 and 1")
    if opacity < 1:
        mask = mask.point(lambda value: round(value * opacity))
    canvas.paste(source, (x, y), mask)
    return target_width, target_height


def draw_text_block(
    canvas: Image.Image,
    block: dict[str, Any],
    font_path: str | Path,
    dpi: int,
    x: int,
    y: int,
) -> tuple[int, int]:
    text = block.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A text block needs a nonempty text string")
    point_size = float(block.get("font_size_pt", 12))
    font = load_font(block.get("font", font_path), point_size, dpi)
    width = mm_to_px(float(block.get("width_mm", 170)), dpi)
    if width <= 0:
        raise ValueError("Text block width_mm must be positive")
    spacing = float(block.get("line_spacing", 1.25))
    if spacing < 0.8 or spacing > 3.0:
        raise ValueError("line_spacing must be in the range 0.8..3.0")
    fill = block.get("ink", "#202020")
    draw = ImageDraw.Draw(canvas)
    lines = wrap_text(text, font, width)
    ascent, descent = font.getmetrics()
    line_step = max(1, round((ascent + descent) * spacing))
    for line_number, line in enumerate(lines):
        draw.text((x, y + line_number * line_step), line, font=font, fill=fill)
    return width, max(line_step, len(lines) * line_step)


def choose_auto_modes(blocks: list[dict[str, Any]], ratio: float, rng: random.Random) -> None:
    auto_blocks = [block for block in blocks if block.get("mode", "print") == "auto"]
    total_chars = sum(len(str(block.get("text", ""))) for block in auto_blocks)
    target = round(total_chars * ratio)
    shuffled = auto_blocks[:]
    rng.shuffle(shuffled)
    selected: set[int] = set()
    current = 0
    for block in shuffled:
        length = len(str(block.get("text", "")))
        if current < target and (current + length <= target or target - current >= length / 2):
            selected.add(id(block))
            current += length
    for block in auto_blocks:
        block["mode"] = "hand" if id(block) in selected else "print"


def apply_degradation(image: Image.Image, level: str) -> Image.Image:
    if level == "none":
        return image
    if level == "light":
        image = image.filter(ImageFilter.GaussianBlur(radius=0.18))
        quality = 91
    else:
        image = image.filter(ImageFilter.GaussianBlur(radius=0.45))
        quality = 78
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def render_document(
    document: dict[str, Any],
    input_dir: Path,
    out_dir: Path,
    dpi: int,
    print_fonts: list[str],
    hand_fonts: list[str],
    seed: int,
    hand_ratio_range: tuple[float, float],
    default_degradation: str,
) -> dict[str, Any]:
    task_id = str(document.get("task_id") or document.get("id") or "")
    if not task_id:
        raise ValueError("Each input JSONL row needs task_id or id")
    blocks_value = document.get("blocks")
    if not isinstance(blocks_value, list) or not blocks_value:
        raise ValueError(f"Document {task_id!r} needs a nonempty blocks list")
    blocks = [dict(block) for block in blocks_value]
    rng = stable_rng(seed, task_id)

    ratio_value = document.get("handwriting_ratio")
    if ratio_value is None:
        ratio = rng.uniform(*hand_ratio_range)
    else:
        ratio = float(ratio_value)
    if not 0 <= ratio <= 1:
        raise ValueError(f"handwriting_ratio for {task_id!r} must be between 0 and 1")
    choose_auto_modes(blocks, ratio, rng)
    page_print_font = rng.choice(print_fonts) if print_fonts else None
    page_hand_font = rng.choice(hand_fonts) if hand_fonts else None

    width = round(A4_WIDTH_MM / 25.4 * dpi)
    height = round(A4_HEIGHT_MM / 25.4 * dpi)
    background_ref = document.get("background")
    if background_ref:
        background_path = Path(str(background_ref)).expanduser()
        if not background_path.is_absolute():
            background_path = input_dir / background_path
        canvas = Image.open(background_path).convert("RGB").resize(
            (width, height), Image.Resampling.LANCZOS
        )
    else:
        paper = document.get("paper_color", "#fffefa")
        canvas = Image.new("RGB", (width, height), paper)

    cursor_y = mm_to_px(float(document.get("top_margin_mm", 18)), dpi)
    rendered_characters = 0
    handwritten_characters = 0
    gt_parts: list[str] = []

    for block in blocks:
        text = block.get("text", "")
        if not isinstance(text, str):
            raise ValueError(f"Text in {task_id!r} must be a string")
        mode = str(block.get("mode", "print"))
        if mode not in {"print", "hand", "image"}:
            raise ValueError(f"Unsupported mode {mode!r} in document {task_id!r}")
        include = bool(block.get("include_in_gt", True))
        if include and text.strip():
            gt_parts.append(text.strip())
            rendered_characters += len(text.strip())
            if mode in {"hand", "image"}:
                handwritten_characters += len(text.strip())

        x = mm_to_px(float(block.get("x_mm", document.get("left_margin_mm", 20))), dpi)
        y = mm_to_px(float(block.get("y_mm", cursor_y * 25.4 / dpi)), dpi)
        if block.get("render", True):
            if mode == "image":
                block_width, block_height = place_image_block(canvas, block, input_dir, dpi, x, y)
            else:
                if mode == "print":
                    font_pool = print_fonts
                else:
                    font_pool = hand_fonts
                page_font = page_print_font if mode == "print" else page_hand_font
                font_path = block.get("font")
                if font_path is not None:
                    font_path = Path(font_path).expanduser()
                    if not font_path.is_absolute():
                        font_path = input_dir / font_path
                if font_path is None:
                    if not font_pool:
                        raise ValueError(
                            f"Document {task_id!r} uses {mode} text but no corresponding font was supplied"
                        )
                    font_path = rng.choice(font_pool) if document.get("vary_font_per_block", False) else page_font
                block_width, block_height = draw_text_block(canvas, block, font_path, dpi, x, y)
            if x < 0 or y < 0 or x + block_width > width or y + block_height > height:
                raise ValueError(
                    f"Rendered block in {task_id!r} falls outside the A4 page; adjust x_mm, y_mm, or width_mm"
                )
            gap_mm = float(block.get("gap_after_mm", 4))
            cursor_y = max(cursor_y, y + block_height + mm_to_px(gap_mm, dpi))

    if not gt_parts:
        raise ValueError(f"Document {task_id!r} has no text included in gt")
    degradation = str(document.get("degradation", default_degradation))
    if degradation not in {"none", "light", "medium"}:
        raise ValueError("degradation must be none, light, or medium")
    canvas = apply_degradation(canvas, degradation)

    output_path = out_dir / f"{task_id}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    actual_ratio = handwritten_characters / rendered_characters if rendered_characters else 0.0
    return {
        "task_id": task_id,
        "image": str(output_path.resolve()),
        "image_sha256": sha256(output_path),
        "gt": "\n".join(gt_parts),
        "source_dataset": str(document.get("source_dataset", "synthetic_a4_mixed")),
        "source_split": str(document.get("source_split", "train")),
        "handwriting_ratio": round(actual_ratio, 4),
        "style_id": document.get("style_id") or (Path(page_hand_font).stem if page_hand_font else None),
        "print_font": Path(page_print_font).name if page_print_font else None,
        "hand_font": Path(page_hand_font).name if page_hand_font else None,
        "generator": "a4_compositor_v1",
        "seed": seed,
        "dpi": dpi,
        "page_size_mm": [210, 297],
        "degradation": degradation,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}")
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL with page blocks and text")
    parser.add_argument("--out-dir", required=True, help="Output directory for PNG pages")
    parser.add_argument("--manifest", help="Output manifest path; defaults to out-dir/manifest.jsonl")
    parser.add_argument("--print-font", action="append", default=[],
                        help="Cyrillic print font path; repeat to provide variants")
    parser.add_argument("--hand-font", action="append", default=[],
                        help="Cyrillic handwriting font path; repeat to provide variants")
    parser.add_argument("--dpi", type=int, default=300, help="A4 raster resolution (default: 300)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hand-ratio-min", type=float, default=0.05,
                        help="Minimum handwriting fraction for rows without handwriting_ratio")
    parser.add_argument("--hand-ratio-max", type=float, default=0.6,
                        help="Maximum handwriting fraction for rows without handwriting_ratio")
    parser.add_argument("--degradation", choices=["none", "light", "medium"], default="none")
    parser.add_argument("--limit", type=int, help="Render only the first N rows")
    args = parser.parse_args()

    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    if not 0 <= args.hand_ratio_min <= args.hand_ratio_max <= 1:
        parser.error("hand-ratio bounds must satisfy 0 <= min <= max <= 1")
    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else out_dir / "manifest.jsonl"
    rows = read_jsonl(input_path)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    if not rows:
        parser.error("input contains no documents")

    records = []
    for row in rows:
        records.append(render_document(
            row,
            input_path.parent,
            out_dir,
            args.dpi,
            args.print_font,
            args.hand_font,
            args.seed,
            (args.hand_ratio_min, args.hand_ratio_max),
            args.degradation,
        ))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_name(manifest_path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary_path.replace(manifest_path)
    print(f"Rendered pages: {len(records)}")
    print(f"Images: {out_dir}")
    print(f"Manifest: {manifest_path}")
    print("Handwriting ratios: " + ", ".join(
        f"{row['task_id']}={row['handwriting_ratio']:.1%}" for row in records
    ))


if __name__ == "__main__":
    main()
