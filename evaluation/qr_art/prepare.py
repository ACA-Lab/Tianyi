"""Generate the deterministic version-7 QR fixtures and their requests."""

import argparse
import hashlib
import json
from pathlib import Path

import qrcode
from PIL import Image

SD21 = "qrcode_controlnet_sd21"
SD15 = "qrcode_controlnet_sd15"


def billboard_inputs():
    for position in range(100):
        token = hashlib.sha256(f"M000511-qrart-v1:{position:03d}".encode()).hexdigest()[
            :32
        ]
        yield (
            f"qr_{position:03d}.png",
            42 + position,
            f"https://example.org/q/{position:03d}/{token}",
        )


def no_init_inputs():
    for index in range(1, 11):
        payload = f"https://example.org/qrcode-eval/M000512/item/{index:02d}?code=K{index:02d}-QR-2026"
        yield f"qr_{index:02d}.png", 512000 + index - 1, payload


def prepare(output, model=SD21):
    if model == SD21:
        inputs, prompt = billboard_inputs(), "a billboard in NYC with a qrcode"
        box_size, size, optimize = 8, 512, 0
    else:
        inputs, prompt = (
            no_init_inputs(),
            (
                "A scannable black and white QR code, perfectly square modules, quiet white border, "
                "flat front view, subtle artistic winter texture only inside dark modules"
            ),
        )
        box_size, size, optimize = 20, 768, 20
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    fixtures = []
    with (output / "requests.jsonl").open("w") as requests:
        for name, seed, payload in inputs:
            qr = qrcode.QRCode(
                version=7,
                error_correction=qrcode.constants.ERROR_CORRECT_H,
                box_size=box_size,
                border=4,
            )
            qr.add_data(payload, optimize=optimize)
            qr.make(fit=False)
            image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
            image.resize((size, size), Image.Resampling.LANCZOS).save(conditions / name)
            request = {
                "image": f"/outputs/conditions/{name}",
                "output": f"/outputs/generated/{name}",
                "prompt": prompt,
                "seed": seed,
            }
            requests.write(json.dumps(request) + "\n")
            fixtures.append({"file": name, "seed": seed, "payload": payload})
    (output / "fixtures.json").write_text(json.dumps(fixtures, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(SD21, SD15), default=SD21)
    prepare(Path("/outputs"), parser.parse_args().model)
