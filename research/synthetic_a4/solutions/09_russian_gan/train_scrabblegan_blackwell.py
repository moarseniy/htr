#!/usr/bin/env python3
"""Full semi-supervised ScrabbleGAN training wrapper for a Blackwell host.

School Notebooks supplies labelled lines. HWR200 supplies unlabeled lines for
the discriminator. Dataset aliases are injected in-process; the upstream clone
is not edited.
"""

from __future__ import print_function

import argparse
from io import BytesIO
import math
from pathlib import Path
import random
import runpy
import sys
import types

from PIL import Image
import numpy as np
import torch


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


def install_width_bucket_loader(multiplier):
    """Group similarly wide LMDB lines in each batch to reduce padding."""
    import data
    from torch.utils.data import DataLoader

    loader_class = data.CustomDatasetDataLoader
    original_init = loader_class.__init__

    class WidthBucketBatchSampler:
        def __init__(self, widths, indices, batch_size, bucket_multiplier, shuffle):
            self.widths = widths
            self.indices = list(indices)
            self.sample_count = len(self.indices)
            self.batch_size = batch_size
            self.bucket_size = max(batch_size, batch_size * bucket_multiplier)
            self.shuffle = shuffle

        def __iter__(self):
            indices = list(self.indices)
            if self.shuffle:
                random.shuffle(indices)

            batches = []
            for start in range(0, self.sample_count, self.bucket_size):
                bucket = indices[start:start + self.bucket_size]
                bucket.sort(key=self.widths.__getitem__)
                usable = len(bucket) - (len(bucket) % self.batch_size)
                batches.extend(
                    bucket[offset:offset + self.batch_size]
                    for offset in range(0, usable, self.batch_size)
                )

            if self.shuffle:
                random.shuffle(batches)
            yield from batches

        def __len__(self):
            return self.sample_count // self.batch_size

    def bucketed_init(self, opt):
        original_init(self, opt)
        dataset = self.dataset
        if not hasattr(dataset, "env") or not hasattr(dataset, "collate_fn"):
            return

        max_dataset_size = float(opt.max_dataset_size)
        dataset_size = len(dataset)
        sample_count = dataset_size
        if math.isfinite(max_dataset_size):
            sample_count = min(dataset_size, int(max_dataset_size))

        widths = []
        with dataset.env.begin(write=False) as txn:
            for index in range(1, dataset_size + 1):
                encoded = txn.get(("image-%09d" % index).encode("utf-8"))
                if encoded is None:
                    widths.append(1)
                    continue
                with Image.open(BytesIO(encoded)) as image:
                    widths.append(image.width)

        indices = list(range(dataset_size))
        if not opt.serial_batches:
            random.shuffle(indices)
        indices = indices[:sample_count]

        batch_size = int(opt.batch_size * opt.num_accumulations)
        sampler = WidthBucketBatchSampler(
            widths,
            indices,
            batch_size,
            multiplier,
            shuffle=not opt.serial_batches,
        )
        self.dataloader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=int(opt.num_threads),
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )
        if widths:
            ordered = sorted(widths)
            p50 = ordered[len(ordered) // 2]
            p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
            print("Width buckets: %d samples, batch=%d, width p50=%d p90=%d" %
                  (sample_count, batch_size, p50, p90), flush=True)

    loader_class.__init__ = bucketed_init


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
    parser.add_argument("--save-latest-freq", type=int, default=1600,
                        help="Save a latest checkpoint every N processed samples")
    parser.add_argument("--print-freq", type=int, default=100)
    parser.add_argument("--no-grad-balance", action="store_true",
                        help="Disable ScrabbleGAN's adaptive OCR/adversarial gradient balancing")
    parser.add_argument("--gb-alpha", type=float, default=1.0,
                        help="Weight of the OCR loss; used directly when --no-grad-balance is set")
    parser.add_argument("--clip-grad", type=float, default=0.0,
                        help="Optional gradient norm clipping for the upstream model")
    parser.add_argument("--width-bucket-multiplier", type=int, default=64,
                        help="Sort each randomized bucket by image width before batching")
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
    install_width_bucket_loader(args.width_bucket_multiplier)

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
        "--gb_alpha", str(args.gb_alpha),
        "--num_critic_train", str(args.num_critic_train),
        "--epoch_count", str(args.epoch_count),
        "--print_freq", str(args.print_freq),
        "--save_latest_freq", str(args.save_latest_freq),
        "--save_epoch_freq", str(args.save_epoch_freq),
        "--display_id", "-1",
        "--display_freq", "100000",
        "--no_html",
    ]
    if args.no_grad_balance:
        argv.append("--no_grad_balance")
    if args.clip_grad > 0:
        argv.extend(["--clip_grad", str(args.clip_grad)])
    if args.max_dataset_size is not None:
        argv.extend(["--max_dataset_size", str(args.max_dataset_size)])
    if args.continue_train:
        argv.append("--continue_train")
    sys.argv = argv
    runpy.run_path(str(repo / "train_semi_supervised.py"), run_name="__main__")


if __name__ == "__main__":
    main()
