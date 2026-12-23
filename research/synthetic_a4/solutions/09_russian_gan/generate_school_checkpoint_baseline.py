#!/usr/bin/env python3
"""Generate lines from the public School Notebooks ScrabbleGAN checkpoint.

The checkpoint's generator uses a small architecture variant not present in the
Amazon clone. This wrapper instantiates that exact G architecture and loads only
its weights; z is fixed per document and changed between documents.
"""

from __future__ import print_function

import argparse
import json
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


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


def checkpoint_arch(original, ch=64, attention="64", ksize="333333", dilation="111111"):
    arch = original(ch, attention, ksize, dilation)
    # Shape inferred from the public epoch-31 checkpoint's G state_dict.
    arch[128] = {
        "in_channels": [512, 512, 256, 128, 128],
        "out_channels": [512, 256, 128, 128, 64],
        "upsample": [2, 2, 2, 2, 2],
        "resolution": [8, 16, 32, 64, 128],
        "attention": {8: False, 16: False, 32: False, 64: False, 128: False},
        "kernel1": [3, 3, 3, 3, 3],
        "kernel2": [3, 3, 3, 3, 1],
    }
    return arch


def wrap_words(text, width=58):
    output, line = [], []
    for word in text.split():
        if line and len(" ".join(line + [word])) > width:
            output.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        output.append(" ".join(line))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle = Path("runs/scrabblegan-school-checkpoint-bundle")
    parser.add_argument("--fork-root", default=str(bundle / "compatible-fork"))
    parser.add_argument("--checkpoint", default=str(bundle / "assets" / "model_checkpoint_epoch_31.pth.tar"))
    parser.add_argument("--char-map", default=str(bundle / "assets" / "char_map.pkl"))
    parser.add_argument("--output-dir", default="runs/scrabblegan-school-checkpoint-baseline")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--line-width", type=int, default=58)
    args = parser.parse_args()

    fork = Path(args.fork_root).expanduser().resolve()
    sys.path.insert(0, str(fork))
    from models.model_utils import BigGAN
    from models.model_utils import layers
    from utils.data_utils import WordMap

    with open(args.char_map, "rb") as source:
        payload = pickle.load(source)
    char_map = payload.get("char_map", payload)
    n_classes = max(int(value) for value in char_map.values()) + 1

    old_arch = BigGAN.G_arch
    BigGAN.G_arch = lambda ch=64, attention="64", ksize="333333", dilation="111111": \
        checkpoint_arch(old_arch, ch, attention, ksize, dilation)
    generator = BigGAN.Generator(
        G_ch=32, dim_z=128, resolution=128, n_classes=n_classes,
        G_shared=False, hier=True, bn_linear="SN", skip_init=True,
        num_G_SVs=1, num_G_SV_itrs=1,
    )
    generator.output_layer[2] = generator.which_conv(generator.arch["out_channels"][-1], 3)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    g_state = {key[2:]: value for key, value in checkpoint["model"].items()
               if key.startswith("G.")}
    generator.load_state_dict(g_state, strict=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    generator.to(device).eval()
    word_map = WordMap(char_map)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"checkpoint_epoch": checkpoint.get("epoch"), "documents": {}}

    for doc_index, (name, body) in enumerate(DOC_TEXTS.items()):
        lines = wrap_words(body, args.line_width)
        unsupported = sorted(set(body) - set(char_map))
        if unsupported:
            raise ValueError("Unsupported characters for %s: %r" % (name, unsupported))
        style_seed = args.seed + doc_index
        random.seed(style_seed)
        torch.manual_seed(style_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(style_seed)
        z = torch.randn(1, 128, device=device)
        doc_dir = output / name
        doc_dir.mkdir(exist_ok=True)
        for line_index, line in enumerate(lines, 1):
            encoded, _ = word_map.encode([line])
            one_hot = F.one_hot(encoded, n_classes)
            with torch.no_grad():
                image = generator(z, one_hot.to(device).float())[0]
            rgb = ((image.detach().cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            gray = cv2_gray(rgb)
            Image.fromarray(gray, mode="L").save(doc_dir / ("line_%02d.png" % line_index))
        metadata["documents"][name] = {
            "word_count": len(body.split()),
            "style_seed": style_seed,
            "lines": lines,
        }

    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved checkpoint baseline to", output, "device", device, "classes", n_classes)


def cv2_gray(rgb):
    # The checkpoint emits three almost-gray channels; averaging keeps the pen strokes.
    return np.clip(rgb.astype(np.float32).mean(axis=2), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    main()
