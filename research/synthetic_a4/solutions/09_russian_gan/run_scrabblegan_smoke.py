#!/usr/bin/env python3
"""Run a small GPU ScrabbleGAN smoke on prepared School Notebooks + HWR200 lines.

The upstream Amazon clone hard-codes its dataset catalog and imports a removed
SciPy helper. This wrapper adds temporary in-process dataset entries and a
compatibility shim; it does not edit the cloned repository.
"""

from __future__ import print_function

import argparse
from pathlib import Path
import runpy
import sys

from PIL import Image
import numpy as np
import scipy.misc


def compat_imresize(array, size, interp="bicubic"):
    methods = {
        "nearest": Image.NEAREST,
        "bilinear": Image.BILINEAR,
        "bicubic": Image.BICUBIC,
    }
    image = Image.fromarray(np.asarray(array))
    if isinstance(size, float):
        out_size = (max(1, int(image.width * size)), max(1, int(image.height * size)))
    else:
        out_size = (int(size[1]), int(size[0]))
    return np.asarray(image.resize(out_size, methods.get(interp, Image.BICUBIC)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default="/home/arseniy/htr-synthetic/convolutional-handwriting-gan")
    parser.add_argument("--data-dir", default="runs/scrabblegan-smoke-data-v4")
    parser.add_argument("--checkpoints-dir", default="runs/scrabblegan-pilot-training/checkpoints")
    parser.add_argument("--name", default="scrabblegan_ru_pilot")
    parser.add_argument("--max-dataset-size", type=int, default=64)
    parser.add_argument("--niter", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    repo = Path(args.repo_root).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve()
    school_lmdb = data_dir / "lmdb" / "school_train"
    hwr_lmdb = data_dir / "lmdb" / "hwr200_unlabeled"
    alphabet_path = data_dir / "alphabet.txt"
    lexicon_path = data_dir / "lexicon_ru.txt"
    for required in (repo / "train_semi_supervised.py", school_lmdb, hwr_lmdb,
                     alphabet_path, lexicon_path):
        if not required.exists():
            raise FileNotFoundError(required)

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    scipy.misc.imresize = compat_imresize

    import data.alphabets as alphabets
    import data.dataset_catalog as catalog

    alphabet = alphabet_path.read_text(encoding="utf-8")
    alphabets.alphabetRussian = alphabet
    catalog.datasets["SchoolNotebookRU"] = str(school_lmdb)
    catalog.datasets["HWR200"] = str(hwr_lmdb)
    catalog.alphabet_dict["SchoolNotebookRU"] = "alphabetRussian"
    catalog.lex_dict["SchoolNotebookRU"] = str(lexicon_path)

    argv = [
        str(repo / "train_semi_supervised.py"),
        "--dataname", "SchoolNotebookRU",
        "--unlabeled_dataname", "HWR200",
        "--disjoint",
        "--name", args.name,
        "--checkpoints_dir", str(Path(args.checkpoints_dir).expanduser().resolve()),
        "--gpu_ids", str(args.gpu_id),
        "--batch_size", str(args.batch_size),
        "--num_threads", "0",
        "--num_workers", "0",
        "--max_dataset_size", str(args.max_dataset_size),
        "--G_ch", str(args.channels),
        "--D_ch", str(args.channels),
        "--resolution", "16",
        "--niter", str(args.niter),
        "--niter_decay", "0",
        "--num_critic_train", "1",
        "--display_id", "-1",
        "--display_freq", "10000",
        "--print_freq", "1",
        "--save_latest_freq", "10000",
        "--save_epoch_freq", "1",
        "--no_html",
    ]
    sys.argv = argv
    runpy.run_path(str(repo / "train_semi_supervised.py"), run_name="__main__")


if __name__ == "__main__":
    main()
