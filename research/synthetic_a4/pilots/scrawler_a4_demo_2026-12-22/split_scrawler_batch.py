#!/usr/bin/env python3
"""Split Scrawler's vertically stacked line output into per-line source folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps


def active_row_groups(image: Image.Image, threshold: int = 242, min_gap: int = 20) -> list[tuple[int, int]]:
    gray = ImageOps.grayscale(image)
    active_rows = []
    for y in range(gray.height):
        row = gray.crop((0, y, gray.width, y + 1))
        active_rows.append(row.getextrema()[0] < threshold)

    groups: list[tuple[int, int]] = []
    start = None
    last = None
    for y, active in enumerate(active_rows):
        if active:
            if start is None:
                start = y
            last = y
        elif start is not None and last is not None and y - last >= min_gap:
            groups.append((start, last))
            start = None
            last = None
    if start is not None and last is not None:
        groups.append((start, last))
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path, help="Scrawler output folder with line.png and strokes.json")
    parser.add_argument("--out-dir", required=True, type=Path, help="Root folder for per-line source folders")
    parser.add_argument("--names", required=True, help="Comma-separated output folder names, in Scrawler line order")
    args = parser.parse_args()
    names = [name.strip() for name in args.names.split(",") if name.strip()]

    image = Image.open(args.batch_dir / "line.png").convert("RGB")
    strokes = json.loads((args.batch_dir / "strokes.json").read_text(encoding="utf-8"))
    line_rows = strokes.get("lines", [])
    groups = active_row_groups(image)
    if not (len(names) == len(line_rows) == len(groups)):
        raise ValueError(f"Expected equal line counts; names={len(names)}, strokes={len(line_rows)}, image bands={len(groups)}")

    gray = ImageOps.grayscale(image)
    for name, line_row, (top, bottom) in zip(names, line_rows, groups):
        band = gray.crop((0, top, gray.width, bottom + 1))
        bbox = band.point(lambda value: 255 if value < 242 else 0).getbbox()
        if bbox is None:
            raise RuntimeError(f"No ink found for {name}")
        left, local_top, right, local_bottom = bbox
        pad_x, pad_y = 12, 8
        crop = image.crop((max(0, left-pad_x), max(0, top+local_top-pad_y),
                           min(image.width, right+pad_x), min(image.height, top+local_bottom+pad_y+1)))
        target_dir = args.out_dir / name
        target_dir.mkdir(parents=True, exist_ok=True)
        crop.save(target_dir / "line.png", optimize=True)
        single = {
            "reference_text": strokes.get("reference_text", ""),
            "spread": strokes.get("spread"),
            "lines": [line_row],
        }
        (target_dir / "strokes.json").write_text(json.dumps(single, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {line_row.get('text', '')}")


if __name__ == "__main__":
    main()
