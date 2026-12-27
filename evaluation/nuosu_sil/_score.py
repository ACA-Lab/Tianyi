"""Render the Nuosu SIL syllabary and compare generated glyph distributions."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from cleanfid.fid import fid_from_feats, get_files_features
from cleanfid.inception_torchscript import InceptionV3W
from PIL import Image, ImageDraw, ImageFont

from evaluation.clean_fid.metrics import kid_subset_scores, prepare_inception

FONT_URL = "https://software.sil.org/downloads/r/nuosu/NuosuSIL-2.300.zip"
FONT_ARCHIVE_SHA256 = "28f1c3f507dcc31ed0d6e8d46dadbc90c0bd8427423601b9baa114b41df4640a"


def render_reference(directory, font):
    directory.mkdir(exist_ok=True)
    paths = []
    for codepoint in range(0xA000, 0xA48D):
        char = chr(codepoint)
        canvas = Image.new("L", (64, 64), 255)
        draw = ImageDraw.Draw(canvas)
        left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
        x = round((64 - (right - left)) / 2 - left)
        y = round((64 - (bottom - top)) / 2 - top)
        draw.text((x, y), char, font=font, fill=0)
        path = directory / f"ref-{codepoint - 0xA000:04d}-U+{codepoint:04X}.png"
        canvas.convert("RGB").save(path)
        paths.append(str(path))
    return paths


def load_font():
    with urlopen(FONT_URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != FONT_ARCHIVE_SHA256:
        raise ValueError("Nuosu SIL 2.300 archive SHA256 changed")
    with ZipFile(BytesIO(data)) as archive:
        font = archive.read("NuosuSIL-2.300/NuosuSIL-Regular.ttf")
    return ImageFont.truetype(BytesIO(font), 56)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())["evaluation"]
    output = Path("/outputs")
    refs = render_reference(output / "reference", load_font())
    generated = [str(output / "generated" / f"{i:04d}.png") for i in range(100)]
    prepare_inception()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    device = torch.device("cpu")
    model = InceptionV3W("/tmp", download=False, resize_inside=False).eval()
    ref, gen = (
        get_files_features(
            files,
            model,
            num_workers=args.workers,
            batch_size=protocol["batch_size"],
            device=device,
            mode="clean",
        )
        for files in (refs, generated)
    )
    kid = kid_subset_scores(
        gen,
        ref,
        subset_size=protocol["subset_size"],
        num_subsets=protocol["num_subsets"],
        seed=protocol["kid_seed"],
    )
    result = {
        "cleanfid_kid_poly3_subset50_mean": float(kid.mean()),
        "kid_subset_std": float(kid.std(ddof=1)),
        "cleanfid_fid": float(fid_from_feats(gen, ref)),
        "reference_count": len(ref),
        "generated_count": len(gen),
    }
    np.savez_compressed(output / "inception_features.npz", reference=ref, generated=gen)
    np.save(output / "kid_subset_values.npy", kid)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
