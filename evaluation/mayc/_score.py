"""Compare Bored Apes DDPM samples with the frozen MAYC reference set."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image

from evaluation.clean_fid.metrics import prepare_inception, score_folders

DATASET = "huggingnft/mutant-ape-yacht-club"
REVISION = "8495090e5604bf7070abe230cb59090e24ab25ae"


def prepare_references(folder):
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    query = urlencode(
        dict(dataset=DATASET, revision=REVISION, config="default", split="train")
    )
    with urlopen(
        f"https://datasets-server.huggingface.co/first-rows?{query}", timeout=60
    ) as response:
        rows = {row["row_idx"]: row["row"] for row in json.load(response)["rows"]}

    def fetch(reference):
        index = reference["row_idx"]
        token = reference["token_id"]
        row = rows[index]
        if row["id"] != token:
            raise ValueError(
                f"MAYC row {index} has token {row['id']}, expected {token}"
            )
        target = folder / f"row-{index:03d}-token-{token}.png"
        expected = reference["prepared_sha256"]
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected
        ):
            return
        with urlopen(row["image"]["src"], timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != reference["source_sha256"]:
            raise ValueError(f"MAYC source image changed for token {token}")
        with Image.open(BytesIO(raw)) as image:
            image.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC).save(
                target
            )
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"MAYC preprocessing changed for token {token}")

    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(fetch, manifest))
    return len(manifest)


def main(device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    options = json.loads(parser.parse_args().config.read_text())["evaluation"]
    output = Path("/outputs")
    generated = output / "generated"
    reference = output / "references"
    generated_count = len(list(generated.glob("*.png")))
    if generated_count != 100:
        raise ValueError(f"Expected 100 Bored Apes samples, found {generated_count}")
    reference_count = prepare_references(reference)
    prepare_inception()
    fid, kid = score_folders(
        generated,
        reference,
        batch_size=options["batch_size"],
        kid_seed=options["kid_seed"],
        device=device or options["device"],
        use_dataparallel=device is None,
    )
    result = {
        "fid": fid,
        "kid": kid,
        "reference_count": reference_count,
        "generated_count": generated_count,
        "dataset_revision": REVISION,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
