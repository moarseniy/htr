#!/usr/bin/env python3
"""Combine the full prepared School Notebooks splits with a diverse HWR200 slice."""

from __future__ import print_function

import argparse
import json
from pathlib import Path
import shutil

from prepare_scrabblegan_data import hwr_line_samples, write_lmdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--school-data-dir", required=True,
                        help="Directory already prepared by prepare_scrabblegan_data.py")
    parser.add_argument("--hwr200-root", default="/home/arseniy/data/HWR200")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--max-hwr-pages", type=int, default=1000,
                        help="Stratified pages across the HWR200 train writer groups")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    source = Path(args.school_data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    for required in (source / "alphabet.txt", source / "lexicon_ru.txt",
                     source / "lmdb" / "school_train", source / "lmdb" / "school_val",
                     source / "lmdb" / "school_test"):
        if not required.exists():
            raise FileNotFoundError(required)
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing output directory: %s" % output)

    output.mkdir(parents=True)
    shutil.copy2(source / "alphabet.txt", output / "alphabet.txt")
    shutil.copy2(source / "lexicon_ru.txt", output / "lexicon_ru.txt")
    (output / "lmdb").mkdir()
    for name in ("school_train", "school_val", "school_test"):
        shutil.copytree(source / "lmdb" / name, output / "lmdb" / name)

    samples, stats = hwr_line_samples(
        Path(args.hwr200_root), seed=args.seed, split="train",
        max_pages=args.max_hwr_pages, workers=args.workers,
    )
    if not samples:
        raise RuntimeError("No HWR200 line crops were produced")
    count, _ = write_lmdb(output / "lmdb" / "hwr200_unlabeled", samples, labeled=False)
    summary = {
        "seed": args.seed,
        "school_data_dir": str(source),
        "hwr200_root": str(Path(args.hwr200_root).expanduser().resolve()),
        "hwr200": dict(stats),
        "hwr200_lmdb_samples": count,
        "lmdb": str(output / "lmdb"),
    }
    (output / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
