"""Prepare the 50 archived VDEBench-derived document word-fill inputs."""

import ast
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATASET = (
    "https://huggingface.co/datasets/hongzhuyi/VDEBench/resolve/"
    "e8ad086aeee79b18b2cec99d88231b5cbbb2b231/compatibility"
)
AUTHOR_GLYPH = (
    "https://raw.githubusercontent.com/AMAP-ML/FluxText/"
    "d406544eed05a4a705693ff8e50b02382879fc79/eval/t3_dataset.py"
)
FONT_SHA256 = "876af2cd4854644e7f3e7feb2f688997fdb3343c6df6693611209c9dfb47ccec"
LABELS = ["Prompt Compliance", "Visual Naturalness", "Physical & Detail Integrity"]
ROLES = (
    "1. glyph_image: Rendered target text used as the first model condition.; "
    "2. mask_image: Editable text-region mask used as the second model condition.; "
    "3. source_image: Original document image used as the third model condition."
)


def load_renderer(session):
    response = session.get(AUTHOR_GLYPH, timeout=45)
    response.raise_for_status()
    tree = ast.parse(response.content)
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"insert_spaces", "draw_glyph2"}
    ]
    namespace = {"cv2": cv2, "np": np, "Image": Image, "ImageDraw": ImageDraw}
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), AUTHOR_GLYPH, "exec"),
        namespace,
    )
    return namespace["draw_glyph2"]


def download_image(session, spec, path):
    start = spec["offset"]
    end = start + spec["length"] - 1
    url = f"{DATASET}/assets-{spec['shard']:03}.tar?download=true&source_offset={start}"
    with session.get(
        url, headers={"Range": f"bytes={start}-{end}"}, timeout=90, stream=True
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers["Content-Range"].split("/")[0] != f"bytes {start}-{end}"
        ):
            raise ValueError(
                f"VDEBench did not return the requested range for {path.name}"
            )
        data = response.content
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"VDEBench source bytes differ for {path.name}")
    path.write_bytes(data)


def prepare(count, output):
    font_path = Path(
        hf_hub_download(
            "modelscope/AnyText",
            "font/Arial_Unicode.ttf",
            repo_type="space",
            revision="9ec377d93f0b8ee69daa3b8b3649a1674b6fdf72",
        )
    )
    if hashlib.sha256(font_path.read_bytes()).hexdigest() != FONT_SHA256:
        raise ValueError("The font differs from the archived glyph renderer input")
    font = ImageFont.truetype(str(font_path), size=60)
    cases = json.loads((ROOT / "cases.json").read_text())[:count]
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, (output / "requests.jsonl").open("w") as stream:
        draw_glyph = load_renderer(session)
        for case in cases:
            sample_id = case["id"]
            source = inputs / f"{sample_id}-source.png"
            mask = inputs / f"{sample_id}-mask.png"
            glyph = inputs / f"{sample_id}-glyph.png"
            download_image(session, case["source"], source)
            download_image(session, case["mask"], mask)
            with Image.open(source) as image, Image.open(mask) as region:
                contours, _ = cv2.findContours(
                    np.asarray(region.convert("L")),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                if len(contours) != 1:
                    raise ValueError(f"Expected a single text region for {sample_id}")
                pixels = draw_glyph(
                    font,
                    case["target"],
                    contours[0],
                    scale=1,
                    width=image.width,
                    height=image.height,
                )
            Image.fromarray((1 - pixels[:, :, 0].astype(np.uint8)) * 255).save(glyph)
            if hashlib.sha256(glyph.read_bytes()).hexdigest() != case["glyph_sha256"]:
                raise ValueError(f"Glyph pixel data differs for {sample_id}")
            request = {
                "sample_id": sample_id,
                "edit_type": "replace",
                "image": [str(glyph), str(mask), str(source)],
                "prompt": case["prompt"],
                "model_prompt": case["model_prompt"],
                "seed": case["seed"],
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            stream.write(json.dumps(request, ensure_ascii=False) + "\n")
    text = (
        (ROOT / "judge_prompt.txt")
        .read_text()
        .replace("<role_order_description>", ROLES)
    )
    (output / "rubrics.json").write_text(
        json.dumps({"replace": {"labels": LABELS, "text": text}})
    )


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
