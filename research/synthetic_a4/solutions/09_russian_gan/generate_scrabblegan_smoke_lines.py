#!/usr/bin/env python3
"""Generate document-body lines with the Amazon ScrabbleGAN smoke checkpoint.

One sampled z is held fixed across all lines in each document. A fresh z is
sampled for the next document.
"""

from __future__ import print_function

import argparse
import json
from pathlib import Path
import runpy
import sys

from PIL import Image
import numpy as np
import scipy.misc
import torch


DOC_TEXTS = {
    "contract": (
        "продавец передал покупателю автомобиль вместе с документами и ключами "
        "покупатель осмотрел транспортное средство претензий к состоянию не имеет "
        "оплата произведена полностью в день подписания договора стороны подтверждают "
        "добровольность сделки и обязуются выполнить согласованные условия в установленный срок"
    ),
    "application": (
        "прошу выдать мне копию договора и справку о регистрации транспортного средства "
        "документы необходимы для оформления страховки сведения о владельце и автомобиле "
        "указаны в приложении прошу рассмотреть заявление в установленный срок и "
        "направить ответ по указанному адресу"
    ),
}


def compat_imresize(array, size, interp="bicubic"):
    methods = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}
    image = Image.fromarray(np.asarray(array))
    if isinstance(size, float):
        target = (max(1, int(image.width * size)), max(1, int(image.height * size)))
    else:
        target = (int(size[1]), int(size[0]))
    return np.asarray(image.resize(target, methods.get(interp, Image.BICUBIC)))


def wrap_words(text, width):
    lines, current = [], []
    for word in text.split():
        if current and len(" ".join(current + [word])) > width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default="/home/arseniy/htr-synthetic/convolutional-handwriting-gan")
    parser.add_argument("--data-dir", default="runs/scrabblegan-smoke-data-v4")
    parser.add_argument("--checkpoints-dir", default="runs/scrabblegan-pilot-training/checkpoints")
    parser.add_argument("--name", default="scrabblegan_ru_pilot")
    parser.add_argument("--output-dir", default="runs/scrabblegan-lines-v4")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--line-width", type=int, default=58)
    parser.add_argument("--channels", type=int, default=16,
                        help="Must match G_ch/D_ch used when training")
    args = parser.parse_args()

    repo = Path(args.repo_root).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    scipy.misc.imresize = compat_imresize

    import data.alphabets as alphabets
    import data.dataset_catalog as catalog
    from options.test_options import TestOptions
    from models import create_model

    alphabet_path = data_dir / "alphabet.txt"
    lexicon_path = data_dir / "lexicon_ru.txt"
    school_lmdb = data_dir / "lmdb" / "school_train"
    alphabet = alphabet_path.read_text(encoding="utf-8")
    alphabets.alphabetRussian = alphabet
    catalog.datasets["SchoolNotebookRU"] = str(school_lmdb)
    catalog.alphabet_dict["SchoolNotebookRU"] = "alphabetRussian"
    catalog.lex_dict["SchoolNotebookRU"] = str(lexicon_path)

    sys.argv = [
        str(repo / "test.py"),
        "--dataname", "SchoolNotebookRU",
        "--name", args.name,
        "--checkpoints_dir", str(Path(args.checkpoints_dir).expanduser().resolve()),
        "--gpu_ids", "0",
        "--epoch", "latest",
        "--G_ch", str(args.channels),
        "--D_ch", str(args.channels),
        "--resolution", "16",
        "--num_threads", "0",
    ]
    opt = TestOptions().parse()
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"seed": args.seed, "documents": {}}
    supported = set(alphabet)

    for doc_index, (doc_name, text) in enumerate(DOC_TEXTS.items()):
        lines = wrap_words(text, args.line_width)
        unsupported = sorted(set(text) - supported)
        if unsupported:
            raise ValueError("Unsupported characters for %s: %r" % (doc_name, unsupported))
        style_seed = args.seed + doc_index
        torch.manual_seed(style_seed)
        torch.cuda.manual_seed_all(style_seed)
        z = torch.randn(1, opt.dim_z, device=model.device)
        doc_dir = output / doc_name
        doc_dir.mkdir(exist_ok=True)
        for line_index, line in enumerate(lines, 1):
            with torch.no_grad():
                model.forward([line.encode("utf-8")], z=z)
            image = model.fake.detach().cpu().squeeze(0).squeeze(0).numpy()
            pixels = np.clip((image + 1.0) * 127.5, 0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="L").save(doc_dir / ("line_%02d.png" % line_index))
        metadata["documents"][doc_name] = {
            "word_count": len(text.split()),
            "style_seed": style_seed,
            "lines": lines,
        }

    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved line samples to", output)


if __name__ == "__main__":
    main()
