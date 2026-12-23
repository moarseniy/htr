#!/usr/bin/env python3
"""Prepare Russian line crops for ScrabbleGAN from School Notebooks and HWR200.

School Notebooks supplies labelled line crops. HWR200 is added as an unlabeled
line-image corpus for ScrabbleGAN's semi-supervised discriminator path.
"""

from __future__ import print_function

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
import json
import math
import random
import re
from pathlib import Path

import cv2
import lmdb
import numpy as np
from PIL import Image


SCHOOL_TEXT_CATEGORIES = {"pupil_text", "pupil_comment", "teacher_comment"}
HWR_SOURCES = ("FPR", "Originals", "Reuse")
HWR_MODALITIES = {"scans": "Сканы", "light": "ФотоСветлое", "dark": "ФотоТемное"}
DEFAULT_EXTRA_CHARS = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
DEFAULT_EXTRA_CHARS += "0123456789 №%.,;:!?-—–()[]«»/\\+="


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.stem)]


def polygon_points(segmentation):
    if not isinstance(segmentation, list) or not segmentation:
        return []
    poly = segmentation[0]
    if not isinstance(poly, list) or len(poly) < 4 or len(poly) % 2:
        return []
    return [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]


def word_record(annotation):
    text = (annotation.get("attributes") or {}).get("translation")
    pts = polygon_points(annotation.get("segmentation"))
    if not isinstance(text, str) or not text.strip() or not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {
        "x": (min(xs) + max(xs)) / 2.0,
        "y": (min(ys) + max(ys)) / 2.0,
        "box": (min(xs), min(ys), max(xs), max(ys)),
        "text": " ".join(text.split()),
    }


def polyline_distance(x, y, points):
    best = float("inf")
    if len(points) == 1:
        return math.hypot(x - points[0][0], y - points[0][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        denom = dx * dx + dy * dy
        t = 0.0 if denom == 0 else ((x - x0) * dx + (y - y0) * dy) / denom
        t = max(0.0, min(1.0, t))
        best = min(best, math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)))
    return best


def normalize_label(text):
    text = " ".join(text.split())
    text = re.sub(r"\s+([,.;:!?%\)\]»])", r"\1", text)
    text = re.sub(r"([\(\[«])\s+", r"\1", text)
    return text.strip()


def school_line_samples(root, split, max_pages=None, max_chars=120):
    annotation_path = root / ("annotations_%s.json" % split)
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in data.get("images", [])}
    categories = {item["id"]: item["name"] for item in data.get("categories", [])}
    annotations_by_image = defaultdict(list)
    for annotation in data.get("annotations", []):
        annotations_by_image[annotation["image_id"]].append(annotation)

    image_rows = sorted(data.get("images", []), key=lambda row: str(row["file_name"]))
    if max_pages is not None:
        image_rows = image_rows[:max_pages]

    stats = Counter()
    samples = []
    for image_row in image_rows:
        image_id = image_row["id"]
        image_path = root / "images" / image_row["file_name"]
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            stats["missing_page"] += 1
            continue

        line_points = []
        words = []
        for annotation in annotations_by_image.get(image_id, []):
            category = categories.get(annotation.get("category_id"))
            points = polygon_points(annotation.get("segmentation"))
            if category == "text_line" and len(points) >= 2:
                line_points.append(points)
            elif category in SCHOOL_TEXT_CATEGORIES:
                record = word_record(annotation)
                if record:
                    words.append(record)

        if not line_points or not words:
            stats["pages_without_line_geometry"] += 1
            continue

        indexed_lines = sorted(
            ((sum(y for _, y in points) / len(points), index, points)
             for index, points in enumerate(line_points)),
            key=lambda row: row[0],
        )
        line_ys = [row[0] for row in indexed_lines]
        assigned = [[] for _ in line_points]
        for word in words:
            insertion = int(np.searchsorted(line_ys, word["y"]))
            candidates = range(max(0, insertion - 6), min(len(indexed_lines), insertion + 7))
            best_distance, best_index = float("inf"), None
            for candidate in candidates:
                _, original_index, points = indexed_lines[candidate]
                distance = polyline_distance(word["x"], word["y"], points)
                if distance < best_distance:
                    best_distance, best_index = distance, original_index
            if best_index is None or best_distance > 80.0:
                stats["unassigned_words"] += 1
                continue
            assigned[best_index].append(word)

        for line_words in assigned:
            if not line_words:
                continue
            line_words.sort(key=lambda word: word["x"])
            label = normalize_label(" ".join(word["text"] for word in line_words))
            if not label or len(label) > max_chars:
                stats["bad_label"] += 1
                continue
            x0 = min(word["box"][0] for word in line_words)
            y0 = min(word["box"][1] for word in line_words)
            x1 = max(word["box"][2] for word in line_words)
            y1 = max(word["box"][3] for word in line_words)
            margin_x = max(4, int((y1 - y0) * 0.10))
            margin_y = max(4, int((y1 - y0) * 0.12))
            x0 = max(0, int(math.floor(x0 - margin_x)))
            x1 = min(gray.shape[1], int(math.ceil(x1 + margin_x)))
            y0 = max(0, int(math.floor(y0 - margin_y)))
            y1 = min(gray.shape[0], int(math.ceil(y1 + margin_y)))
            crop = clean_ink(gray[y0:y1, x0:x1])
            crop = resize_line(crop)
            if crop is None:
                stats["empty_crop"] += 1
                continue
            samples.append((encode_png(crop), label))
            stats["lines"] += 1

        stats["pages"] += 1
        if stats["pages"] % 100 == 0:
            print("School %s: pages=%d; lines=%d" % (split, stats["pages"], stats["lines"]), flush=True)
    return samples, stats


def clean_ink(gray):
    if gray is None or gray.size == 0:
        return None
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.ndim != 2:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu removes pale notebook rules while retaining the dark pen strokes.
    keep = gray < max(70, min(145, threshold))
    if int(keep.sum()) < 8:
        keep = gray < 200
    out = np.full(gray.shape, 255, dtype=np.uint8)
    out[keep] = gray[keep]
    return out


def resize_line(gray, target_height=32, max_width=2048):
    if gray is None or gray.size == 0:
        return None
    h, w = gray.shape
    if h < 3 or w < 3:
        return None
    scale = float(target_height) / h
    out_w = max(8, int(round(w * scale)))
    if out_w > max_width:
        scale = float(max_width) / w
        out_w = max_width
        target_height = max(8, int(round(h * scale)))
    image = Image.fromarray(gray)
    return np.asarray(image.resize((out_w, target_height), Image.BICUBIC), dtype=np.uint8)


def encode_png(gray):
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("OpenCV failed to encode a line crop")
    return encoded.tobytes()


def page_rule_bands(gray):
    """Find handwritten rows, using ruled baselines when the page has them."""
    h0, w0 = gray.shape
    bright = (gray > 80).astype(np.uint8)
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    if count > 1:
        page_index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        px, py, pw, ph, area = stats[page_index]
        if area > 0.20 * h0 * w0:
            gray = gray[py:py + ph, px:px + pw]

    h, w = gray.shape
    detect_scale = min(1.0, 1200.0 / max(h, w))
    detect_gray = gray
    if detect_scale < 1.0:
        detect_gray = cv2.resize(
            gray, (max(1, int(round(w * detect_scale))), max(1, int(round(h * detect_scale)))),
            interpolation=cv2.INTER_AREA,
        )
    detect_h, detect_w = detect_gray.shape
    edges = cv2.Canny(detect_gray, 50, 150, apertureSize=3)
    min_len = max(80, int(detect_w * 0.30))
    hough = cv2.HoughLinesP(
        edges, 1, np.pi / 1800.0, threshold=max(45, int(detect_w * 0.04)),
        minLineLength=min_len, maxLineGap=max(20, int(detect_w * 0.04)),
    )
    groups = []
    segments = []
    if hough is not None:
        for line in hough[:, 0, :]:
            x0, y0, x1, y1 = [float(v) / detect_scale for v in line]
            length = math.hypot(x1 - x0, y1 - y0)
            angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
            if length >= min_len and abs(angle) <= 12.0:
                segments.append(((y0 + y1) / 2.0, length, angle))
    segments.sort(key=lambda row: row[0])
    for y, length, angle in segments:
        if not groups or abs(y - np.median([item[0] for item in groups[-1]])) > 8.0:
            groups.append([])
        groups[-1].append((y, length, angle))

    candidates = []
    for group in groups:
        center = float(np.median([item[0] for item in group]))
        longest = max(item[1] for item in group)
        if len(group) >= 3 or longest >= 0.65 * w:
            if 0.02 * h < center < 0.98 * h:
                candidates.append((center, sum(item[1] for item in group), len(group)))

    # Collapse duplicate Hough clusters around the same ruling and handwriting stroke.
    if len(candidates) >= 3:
        candidates.sort(key=lambda row: row[0])
        diffs = [candidates[i + 1][0] - candidates[i][0]
                 for i in range(len(candidates) - 1)
                 if 18.0 <= candidates[i + 1][0] - candidates[i][0] <= 180.0]
        spacing = float(np.median(diffs)) if diffs else 32.0
        deduped = []
        for candidate in candidates:
            if deduped and candidate[0] - deduped[-1][0] < max(14.0, spacing * 0.40):
                if candidate[1] > deduped[-1][1]:
                    deduped[-1] = candidate
            else:
                deduped.append(candidate)
        candidates = deduped

    if len(candidates) >= 3:
        centers = [row[0] for row in candidates]
        bands = []
        for i, center in enumerate(centers):
            prev_gap = centers[i] - centers[i - 1] if i else centers[1] - center
            next_gap = centers[i + 1] - center if i + 1 < len(centers) else prev_gap
            half = max(10.0, min(prev_gap, next_gap) * 0.46)
            y0, y1 = max(0, int(center - half)), min(h, int(center + half))
            binary = cv2.threshold(gray[y0:y1], 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
            ncomp, _, comp_stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            boxes = []
            for idx in range(1, ncomp):
                x, yy, ww, hh, area = comp_stats[idx]
                if area >= 8 and ww >= 3 and hh >= 3:
                    boxes.append((x, x + ww))
            if boxes:
                x0 = max(0, min(box[0] for box in boxes) - 5)
                x1 = min(w, max(box[1] for box in boxes) + 5)
                if x1 - x0 >= 24:
                    bands.append((y0, y1, x0, x1))
        if bands:
            return gray, bands

    # Fallback for unruled pages: close row-wise ink gaps and project to y.
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    row_counts = (binary > 0).sum(axis=1).astype(np.float32)
    smooth = np.convolve(row_counts, np.asarray([1, 2, 3, 2, 1], dtype=np.float32) / 9.0, mode="same")
    active = smooth > max(5.0, w * 0.012)
    raw = []
    start = None
    for y, is_active in enumerate(list(active) + [False]):
        if is_active and start is None:
            start = y
        elif not is_active and start is not None:
            raw.append((start, y))
            start = None

    gap = max(14, int(h * 0.012))
    merged = []
    for y0, y1 in raw:
        if merged and y0 - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))

    bands = []
    for y0, y1 in merged:
        height = y1 - y0
        if height < max(10, int(h * 0.008)) or height > max(170, int(h * 0.10)):
            continue
        band = binary[y0:y1]
        xs = np.where((band > 0).sum(axis=0) > max(2, int(height * 0.02)))[0]
        if len(xs) >= 20:
            bands.append((y0, y1, max(0, int(xs[0]) - 5), min(w, int(xs[-1]) + 6)))
    return gray, bands


def hwr_documents(root, seed=20261223, split="train"):
    documents = []
    for source in HWR_SOURCES:
        base = root / "annotations" / source
        for ann_path in sorted(base.rglob("*.json"), key=natural_key):
            if ".ipynb_checkpoints" in ann_path.parts or "-checkpoint" in ann_path.name:
                continue
            source_id = ann_path.parent.name
            item_name = ann_path.stem
            image_dir = root / "hw_dataset" / source_id / item_name / HWR_MODALITIES["scans"]
            if image_dir.is_dir():
                documents.append((source, source_id, item_name, image_dir))

    ids = sorted({row[1] for row in documents}, key=lambda value: int(value) if value.isdigit() else value)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_train = int(len(ids) * 0.8)
    n_val = int(len(ids) * 0.1)
    if split == "train":
        selected_ids = set(ids[:n_train])
    elif split == "val":
        selected_ids = set(ids[n_train:n_train + n_val])
    else:
        selected_ids = set(ids[n_train + n_val:])
    return [row for row in documents if row[1] in selected_ids]


def process_hwr_page(task):
    writer_id, page_path = task
    gray = cv2.imread(str(page_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return writer_id, [], 0, 1
    page_gray, bands = page_rule_bands(gray)
    samples = []
    for y0, y1, x0, x1 in bands:
        crop = clean_ink(page_gray[y0:y1, x0:x1])
        crop = resize_line(crop)
        if crop is not None:
            samples.append((encode_png(crop), None))
    return writer_id, samples, len(bands), 0


def hwr_line_samples(root, seed=20261223, split="train", max_pages=None, workers=4):
    docs = hwr_documents(root, seed=seed, split=split)
    page_paths_by_writer = defaultdict(list)
    for _, source_id, _, image_dir in docs:
        page_paths_by_writer[source_id].extend(
            (source_id, p) for p in sorted(
                [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in
                 {".jpg", ".jpeg", ".png", ".tif", ".tiff"}],
                key=natural_key,
            )
        )
    page_paths = []
    if max_pages is None:
        for source_id in sorted(page_paths_by_writer):
            page_paths.extend(page_paths_by_writer[source_id])
    else:
        rng = random.Random(seed + 1)
        writer_ids = list(page_paths_by_writer)
        rng.shuffle(writer_ids)
        for paths in page_paths_by_writer.values():
            rng.shuffle(paths)
        while len(page_paths) < max_pages:
            added = False
            for source_id in writer_ids:
                if page_paths_by_writer[source_id]:
                    page_paths.append(page_paths_by_writer[source_id].pop())
                    added = True
                    if len(page_paths) >= max_pages:
                        break
            if not added:
                break

    samples_by_writer = defaultdict(list)
    stats = Counter()
    cv2.setNumThreads(1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            page_results = pool.map(process_hwr_page, page_paths)
            for page_index, (writer_id, samples, band_count, missing) in enumerate(page_results, 1):
                stats["pages"] += 1
                stats["missing_page"] += missing
                stats["bands_detected"] += band_count
                samples_by_writer[writer_id].extend(samples)
                stats["lines"] += len(samples)
                stats["empty_crop"] += band_count - len(samples)
                if page_index % 100 == 0:
                    print("HWR200 capped: pages=%d; lines=%d" %
                          (page_index, stats["lines"]), flush=True)
    else:
        for page_index, task in enumerate(page_paths, 1):
            writer_id, samples, band_count, missing = process_hwr_page(task)
            stats["pages"] += 1
            stats["missing_page"] += missing
            stats["bands_detected"] += band_count
            samples_by_writer[writer_id].extend(samples)
            stats["lines"] += len(samples)
            stats["empty_crop"] += band_count - len(samples)
            if page_index % 100 == 0:
                print("HWR200 capped: pages=%d; lines=%d" %
                      (page_index, stats["lines"]), flush=True)
    # Interleave writers so even a capped training smoke observes many hands.
    writer_ids = sorted(samples_by_writer, key=lambda value: int(value) if value.isdigit() else value)
    samples = []
    while True:
        added = False
        for writer_id in writer_ids:
            if samples_by_writer[writer_id]:
                samples.append(samples_by_writer[writer_id].pop())
                added = True
        if not added:
            break
    stats["writer_groups"] = len(writer_ids)
    return samples, stats


def hwr_line_samples_stream(root, seed=20261223, split="train", workers=4):
    """Yield all HWR200 train lines without retaining the entire corpus in RAM."""
    docs = hwr_documents(root, seed=seed, split=split)
    page_paths_by_writer = defaultdict(list)
    for _, source_id, _, image_dir in docs:
        page_paths_by_writer[source_id].extend(
            (source_id, p) for p in sorted(
                [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in
                 {".jpg", ".jpeg", ".png", ".tif", ".tiff"}],
                key=natural_key,
            )
        )
    page_paths = []
    for writer_id in sorted(page_paths_by_writer,
                            key=lambda value: int(value) if value.isdigit() else value):
        page_paths.extend(page_paths_by_writer[writer_id])
    stats = Counter()
    stats["writer_groups"] = len(page_paths_by_writer)
    cv2.setNumThreads(1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            page_results = pool.map(process_hwr_page, page_paths)
            for _, samples, band_count, missing in page_results:
                stats["pages"] += 1
                stats["missing_page"] += missing
                stats["bands_detected"] += band_count
                stats["lines"] += len(samples)
                stats["empty_crop"] += band_count - len(samples)
                if stats["pages"] % 100 == 0:
                    print("HWR200: pages=%d; lines=%d; writers=%d" %
                          (stats["pages"], stats["lines"], stats["writer_groups"]), flush=True)
                for sample in samples:
                    yield sample
    else:
        for task in page_paths:
            _, samples, band_count, missing = process_hwr_page(task)
            stats["pages"] += 1
            stats["missing_page"] += missing
            stats["bands_detected"] += band_count
            stats["lines"] += len(samples)
            stats["empty_crop"] += band_count - len(samples)
            if stats["pages"] % 100 == 0:
                print("HWR200: pages=%d; lines=%d; writers=%d" %
                      (stats["pages"], stats["lines"], stats["writer_groups"]), flush=True)
            for sample in samples:
                yield sample
    yield None, stats


def write_lmdb(path, samples, labeled):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Refusing to overwrite existing LMDB: %s" % path)
    env = lmdb.open(str(path), map_size=1 << 40, subdir=True, create=True)
    cache = {}
    count = 0
    stats = None
    for item in samples:
        if item[0] is None and isinstance(item[1], Counter):
            stats = item[1]
            continue
        image, label = item
        count += 1
        image_bytes = image if isinstance(image, bytes) else cv2.imencode(".png", image)[1].tobytes()
        cache["image-%09d" % count] = image_bytes
        if labeled:
            cache["label-%09d" % count] = label.encode("utf-8")
        if len(cache) >= 2000:
            with env.begin(write=True) as txn:
                for key, value in cache.items():
                    txn.put(key.encode("utf-8"), value)
            cache.clear()
    cache["num-samples"] = str(count).encode("utf-8")
    with env.begin(write=True) as txn:
        for key, value in cache.items():
            if isinstance(key, str):
                key = key.encode("utf-8")
            txn.put(key, value)
    env.sync()
    env.close()
    return count, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--school-root", default="/home/arseniy/data/school_notebooks_RU")
    parser.add_argument("--hwr200-root", default="/home/arseniy/data/HWR200")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--max-school-pages", type=int, default=None)
    parser.add_argument("--max-hwr200-pages", type=int, default=None)
    parser.add_argument("--max-chars", type=int, default=120)
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent HWR200 page workers (default: 4)")
    args = parser.parse_args()

    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    stats = {"seed": args.seed, "school": {}, "hwr200": {}}
    school_train, stats["school"]["train"] = school_line_samples(
        Path(args.school_root), "train", args.max_school_pages, args.max_chars)
    school_val, stats["school"]["val"] = school_line_samples(
        Path(args.school_root), "val", args.max_school_pages, args.max_chars)
    school_test, stats["school"]["test"] = school_line_samples(
        Path(args.school_root), "test", args.max_school_pages, args.max_chars)
    hwr_unlabeled = None
    if args.max_hwr200_pages is not None:
        hwr_unlabeled, stats["hwr200"]["train_unlabeled"] = hwr_line_samples(
            Path(args.hwr200_root), seed=args.seed, split="train",
            max_pages=args.max_hwr200_pages, workers=max(1, args.workers))
        if not hwr_unlabeled:
            raise RuntimeError("No HWR200 line samples were extracted")
    else:
        stats["hwr200"]["train_unlabeled"] = "streamed from all training writers"

    if not school_train:
        raise RuntimeError("No labelled School Notebooks lines were extracted")

    rng = random.Random(args.seed)
    for collection in (school_train, school_val, school_test):
        rng.shuffle(collection)
    if hwr_unlabeled is not None:
        rng.shuffle(hwr_unlabeled)

    # Include document-form punctuation and capitals even if they are rare in source labels.
    chars = set(args.extra_chars if hasattr(args, "extra_chars") else DEFAULT_EXTRA_CHARS)
    for _, text in school_train:
        chars.update(text)
    alphabet = "".join(sorted(chars))
    (output / "alphabet.txt").write_text(alphabet, encoding="utf-8")

    lexicon = sorted({text for _, text in school_train if text})
    (output / "lexicon_ru.txt").write_text("\n".join(lexicon) + "\n", encoding="utf-8")

    lmdb_dir = output / "lmdb"
    lmdb_dir.mkdir(exist_ok=True)
    for name, samples in (("school_train", school_train), ("school_val", school_val),
                          ("school_test", school_test)):
        if samples:
            count, _ = write_lmdb(lmdb_dir / name, samples, labeled=True)
            stats["school"][name + "_lmdb_samples"] = count
    del school_train, school_val, school_test
    if args.max_hwr200_pages is None:
        hwr_count, streamed_stats = write_lmdb(
            lmdb_dir / "hwr200_unlabeled",
            hwr_line_samples_stream(Path(args.hwr200_root), seed=args.seed,
                                    split="train", workers=max(1, args.workers)),
            labeled=False,
        )
        stats["hwr200"]["train_unlabeled_streamed"] = dict(streamed_stats or {})
    else:
        hwr_count, _ = write_lmdb(lmdb_dir / "hwr200_unlabeled", hwr_unlabeled, labeled=False)
    stats["hwr200"]["unlabeled_lmdb_samples"] = hwr_count
    stats["output"] = {
        "alphabet_chars": len(alphabet),
        "lexicon_lines": len(lexicon),
        "lmdb": str(lmdb_dir),
    }
    (output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
