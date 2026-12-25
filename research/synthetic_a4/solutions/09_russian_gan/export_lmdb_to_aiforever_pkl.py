#!/usr/bin/env python3
"""Export prepared ScrabbleGAN LMDB line crops to ai-forever/ScrabbleGAN pickle format."""

from __future__ import print_function

import argparse
from io import BytesIO
import pickle
from pathlib import Path
import random

import cv2
import lmdb
import numpy as np
from PIL import Image


def load_alphabet(path):
    raw = Path(path).read_text(encoding="utf-8").rstrip("\r\n")
    chars = list(dict.fromkeys(raw))
    if not chars:
        raise ValueError("Alphabet file is empty")
    return {"<BLANK>": 0, **{char: index + 1 for index, char in enumerate(chars)}}


def choose_indices(count, limit, seed):
    indices = list(range(1, count + 1))
    if limit and limit < count:
        random.Random(seed).shuffle(indices)
        indices = sorted(indices[:limit])
    return indices


def load_lmdb_records(lmdb_path, indices):
    env = lmdb.open(
        str(lmdb_path), readonly=True, lock=False, readahead=False,
        max_readers=1,
    )
    records = []
    with env.begin(write=False) as txn:
        for index in indices:
            image_bytes = txn.get(("image-%09d" % index).encode("utf-8"))
            if image_bytes is None:
                continue
            label_bytes = txn.get(("label-%09d" % index).encode("utf-8"))
            label = label_bytes.decode("utf-8") if label_bytes else None
            with Image.open(BytesIO(image_bytes)) as image:
                pixels = np.asarray(image.convert("L"), dtype=np.uint8)
            records.append((label, pixels))
    env.close()
    return records


def prepare_labeled(records, char_map, img_height, char_width):
    word_data = {}
    stats = {"kept": 0, "unknown_char": 0, "aspect_filtered": 0, "empty": 0}
    for label, pixels in records:
        if not label or any(char not in char_map for char in label):
            stats["unknown_char"] += 1
            continue
        height, width = pixels.shape
        if height <= 0 or width <= 0:
            stats["empty"] += 1
            continue
        normalized_width = width * float(img_height) / height
        char_w_ratio = normalized_width / len(label)
        if not (char_width / 3.0 <= char_w_ratio <= 3.0 * char_width):
            stats["aspect_filtered"] += 1
            continue

        target_width = max(1, char_width * len(label))
        pixels = cv2.resize(
            pixels, (target_width, img_height), interpolation=cv2.INTER_AREA
        )
        image = np.expand_dims(pixels, axis=-1)
        encoded = [char_map[char] for char in label]
        word_data[len(word_data)] = [encoded, image]
        stats["kept"] += 1
    return word_data, stats


def prepare_unlabeled(records, char_map):
    dummy_id = next(value for char, value in char_map.items() if char != "<BLANK>")
    word_data = {}
    for _, pixels in records:
        image = np.expand_dims(np.asarray(pixels, dtype=np.uint8), axis=-1)
        word_data[len(word_data)] = [[dummy_id], image]
    return word_data


def write_pickle(path, word_data, char_map):
    payload = {
        "word_data": word_data,
        "char_map": char_map,
        "num_chars": len(char_map),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Prepared ScrabbleGAN LMDB package")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--school-max-samples", type=int, default=4096,
                        help="0 means all School Notebooks training lines")
    parser.add_argument("--hwr-max-samples", type=int, default=4096,
                        help="0 means all HWR200 unlabeled lines")
    parser.add_argument("--img-height", type=int, default=32)
    parser.add_argument("--char-width", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    char_map = load_alphabet(data_dir / "alphabet.txt")

    school_path = data_dir / "lmdb" / "school_train"
    school_env = lmdb.open(str(school_path), readonly=True, lock=False, readahead=False)
    with school_env.begin(write=False) as txn:
        school_count = int(txn.get(b"num-samples").decode("utf-8"))
    school_env.close()
    school_indices = choose_indices(school_count, args.school_max_samples, args.seed)
    school_records = load_lmdb_records(school_path, school_indices)
    school_word_data, school_stats = prepare_labeled(
        school_records, char_map, args.img_height, args.char_width
    )
    school_out = output_dir / "school_train.pkl"
    write_pickle(school_out, school_word_data, char_map)

    hwr_path = data_dir / "lmdb" / "hwr200_unlabeled"
    hwr_env = lmdb.open(str(hwr_path), readonly=True, lock=False, readahead=False)
    with hwr_env.begin(write=False) as txn:
        hwr_count = int(txn.get(b"num-samples").decode("utf-8"))
    hwr_env.close()
    hwr_indices = choose_indices(hwr_count, args.hwr_max_samples, args.seed + 1)
    hwr_records = load_lmdb_records(hwr_path, hwr_indices)
    hwr_word_data = prepare_unlabeled(hwr_records, char_map)
    hwr_out = output_dir / "hwr200_unlabeled.pkl"
    write_pickle(hwr_out, hwr_word_data, char_map)

    print("alphabet chars (incl blank):", len(char_map))
    print("school lines:", school_count, "selected:", len(school_records), "stats:", school_stats)
    print("unlabeled HWR lines:", hwr_count, "selected:", len(hwr_records))
    print("wrote:", school_out)
    print("wrote:", hwr_out)


if __name__ == "__main__":
    main()
