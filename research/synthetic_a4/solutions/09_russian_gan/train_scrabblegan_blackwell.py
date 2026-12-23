#!/usr/bin/env python3
"""Full semi-supervised ScrabbleGAN training wrapper for a Blackwell host.

School Notebooks supplies labelled lines. HWR200 supplies unlabeled lines for
the discriminator. Dataset aliases are injected in-process; the upstream clone
is not edited.
"""

from __future__ import print_function

import argparse
from pathlib import Path
import runpy
import sys
import types

from PIL import Image
import numpy as np


def compat_imresize(array, size, interp="bicubic"):
    methods = {
        "nearest": Image.NEAREST,
        "bilinear": Image.BILINEAR,
        "bicubic": Image.BICUBIC,
    }
    image = Image.fromarray(np.asarray(array))
    if isinstance(size, float):
        target = (max(1, int(image.width * size)), max(1, int(image.height * size)))
    else:
        target = (int(size[1]), int(size[0]))
    return np.asarray(image.resize(target, methods.get(interp, Image.BICUBIC)))


def add_scipy_compat():
    try:
        import scipy.misc as scipy_misc
    except ImportError:
        scipy_misc = types.ModuleType("scipy.misc")
        sys.modules["scipy.misc"] = scipy_misc
    scipy_misc.imresize = compat_imresize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default="/home/arseniy/htr-synthetic/convolutional-handwriting-gan")
    parser.add_argument("--data-dir", required=True, help="Prepared LMDB directory")
    parser.add_argument("--checkpoints-dir", required=True)
    parser.add_argument("--name", default="scrabblegan_ru_school_hwr200_v1")
    parser.add_argument("--gpu-ids", default="0", help="Comma-separated visible GPU IDs, e.g. 0,1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--max-dataset-size", type=int, default=None,
                        help="Optional cap for a short pilot; omit to use every prepared line")
    parser.add_argument("--niter", type=int, default=100,
                        help="Number of full passes over the training set")
    parser.add_argument("--niter-decay", type=int, default=0)
    parser.add_argument("--num-critic-train", type=int, default=4)
    parser.add_argument("--save-epoch-freq", type=int, default=5)
    parser.add_argument("--print-freq", type=int, default=100)
    parser.add_argument("--continue-train", action="store_true")
    parser.add_argument("--epoch-count", type=int, default=1)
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
    add_scipy_compat()

    import data.alphabets as alphabets
    import data.dataset_catalog as catalog

    alphabets.alphabetRussian = alphabet_path.read_text(encoding="utf-8")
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
        "--gpu_ids", args.gpu_ids,
        "--batch_size", str(args.batch_size),
        "--G_ch", str(args.channels),
        "--D_ch", str(args.channels),
        "--resolution", "16",
        "--num_threads", "4",
        "--num_workers", "4",
        "--niter", str(args.niter),
        "--niter_decay", str(args.niter_decay),
        "--num_critic_train", str(args.num_critic_train),
        "--epoch_count", str(args.epoch_count),
        "--print_freq", str(args.print_freq),
        "--save_latest_freq", "5000",
        "--save_epoch_freq", str(args.save_epoch_freq),
        "--display_id", "-1",
        "--display_freq", "100000",
        "--no_html",
    ]
    if args.max_dataset_size is not None:
        argv.extend(["--max_dataset_size", str(args.max_dataset_size)])
    if args.continue_train:
        argv.append("--continue_train")
    sys.argv = argv
    runpy.run_path(str(repo / "train_semi_supervised.py"), run_name="__main__")


if __name__ == "__main__":
    main()
