#!/usr/bin/env python3
"""Smoke-test StackMix line assembly from two known handwritten fragments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_fragment(path: Path, crop: tuple[int, int, int, int], height: int = 64) -> np.ndarray:
    image = Image.open(path).convert("RGB").crop(crop)
    width = max(1, round(image.width * height / image.height))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stackmix-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--price-line", type=Path, required=True, help="Scrawler line image labelled 350000")
    parser.add_argument("--year-line", type=Path, required=True, help="Scrawler line image containing 2019 at the left")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"Output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    repo = args.stackmix_repo.expanduser().resolve()
    sys.path.insert(0, str(repo))
    from src.stackmix import StackMix

    fragments_dir = args.output_dir / "fragments"
    fragments_dir.mkdir()
    price = Image.open(args.price_line).convert("RGB")
    year = Image.open(args.year_line).convert("RGB")
    # These are numeric fields with clear spaces in the Scrawler reference images.
    price_array = load_fragment(args.price_line, (0, 0, price.width, price.height))
    year_array = load_fragment(args.year_line, (0, 0, 420, year.height))
    space_array = np.full((64, 18, 3), 255, dtype=np.uint8)
    fragments = [
        ("350000", "price_350000.png", price_array),
        (" ", "space.png", space_array),
        ("2019", "year_2019.png", year_array),
    ]
    rows = []
    for token, name, image in fragments:
        path = fragments_dir / name
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        rows.append({"text": token, "path": str(path.resolve()), "left_x": 0})

    data_dir = args.output_dir / "data"
    dataset_dir = data_dir / "digits"
    dataset_dir.mkdir(parents=True)
    with (dataset_dir / "stackmix.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["text", "path", "left_x"])
        writer.writeheader()
        writer.writerows(rows)

    stackmix = StackMix(mwe_tokens_dir=str(data_dir), data_dir=str(data_dir),
                        dataset_name="digits", image_h=64, p_background_smoothing=0.0)
    stackmix.load()
    text = "350000 2019"
    tokenizer = stackmix.tokenizers[6]
    spans = stackmix.get_spans(text, tokenizer)
    if not stackmix.check_spans(spans):
        raise RuntimeError(f"Smoke tokens are missing from StackMix bank: {spans}")
    generated = stackmix.run_stackmix(text, tokenizer=tokenizer)
    if generated is None:
        raise RuntimeError("StackMix did not return a generated line")

    output_image = args.output_dir / "stackmix_350000_2019.png"
    Image.fromarray(generated).save(output_image)
    (args.output_dir / "manifest.json").write_text(json.dumps({
        "text": text,
        "generator": "StackMix",
        "smoke_only": True,
        "source_fragments": [str(args.price_line), str(args.year_line)],
        "output_image": str(output_image.resolve()),
        "image_shape": list(generated.shape),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"StackMix tokens: {[span[0] for span in spans]}")
    print(f"Generated line: {output_image}")
    print(f"Shape: {generated.shape}")


if __name__ == "__main__":
    main()
