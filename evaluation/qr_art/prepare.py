"""Generate 100 deterministic version-7 QR fixtures and their requests."""

import hashlib
import json
from pathlib import Path

import qrcode
from PIL import Image

COUNT = 100
PROMPT = "a billboard in NYC with a qrcode"


def prepare(output):
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    fixtures = []
    with (output / "requests.jsonl").open("w") as requests:
        for position in range(COUNT):
            token = hashlib.sha256(
                f"M000511-qrart-v1:{position:03d}".encode()
            ).hexdigest()[:32]
            payload = f"https://example.org/q/{position:03d}/{token}"
            qr = qrcode.QRCode(
                version=7,
                error_correction=qrcode.constants.ERROR_CORRECT_H,
                box_size=8,
                border=4,
            )
            qr.add_data(payload, optimize=0)
            qr.make(fit=False)
            image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
            name = f"qr_{position:03d}.png"
            image.resize((512, 512), Image.Resampling.LANCZOS).save(conditions / name)
            request = {
                "image": f"/outputs/conditions/{name}",
                "output": f"/outputs/generated/{name}",
                "prompt": PROMPT,
                "seed": 42 + position,
            }
            requests.write(json.dumps(request) + "\n")
            fixtures.append({"file": name, "seed": 42 + position, "payload": payload})
    (output / "fixtures.json").write_text(json.dumps(fixtures, indent=2) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))
