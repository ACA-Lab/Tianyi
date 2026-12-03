"""Download the official WindowSeat datasets and reproduce their directory layout."""

import json
from pathlib import Path

import torch
from windowseat_reproducibility import (
    REGISTRY_EVAL,
    format_sir2_500,
    unzip_nature,
    unzip_real,
    unzip_sir2_500,
)

ARCHIVES = (
    (
        "nature_zip",
        "nature_dataset.zip",
        "https://drive.usercontent.google.com/download?id=1YWkm80jWsjX6XwLTHOsa8zK3pSRalyCg&confirm=t",
        "fd87cfdcd839386e182fcad0f7af78c5c5286405b526302a4a45b83b4db58916",
    ),
    (
        "real_zip",
        "real20_420.zip",
        "https://github.com/mingcv/YTMT-Strategy/releases/download/data/real20_420.zip",
        "75c626243eaf58ffb5175be8dc3f5be78664e01efcdb54955c3581ef5ca41c84",
    ),
    (
        "sir2_500_zip",
        "SIR2_500.zip",
        "https://www.dropbox.com/scl/fi/qgg1whla1jb3a9cgis18l/SIR2.zip?rlkey=kmhrc2uk63be2s9hzr43gc3hm&e=2&st=cfsh8sol&dl=1",
        "5b5e2ccb64f01da57ec5706f5a3a3a0e2608cecf8004ccd8ad8f09c81665cbc6",
    ),
)

SPLITS = (
    ("Nature (20)", "nature", 20),
    ("Real (20)", "real", 20),
    ("SIR2-500 SolidObject (200)", "sir2_500_SolidObject", 200),
    ("SIR2-500 Postcard (199)", "sir2_500_Postcard", 199),
    ("SIR2-500 Wildscene (101)", "sir2_500_Wildscene", 101),
)


def prepare(output):
    dataset = output / "datasets"
    dataset.mkdir(parents=True, exist_ok=True)
    paths = REGISTRY_EVAL["paths"]
    for key, filename, url, digest in ARCHIVES:
        path = dataset / filename
        if not path.exists():
            torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
        paths[key] = str(path)
    unzip_nature()
    unzip_real()
    unzip_sir2_500()
    format_sir2_500()
    requests = [
        {
            "name": name,
            "count": count,
            "input": paths[f"{key}_input"],
            "reference": paths[f"{key}_gt"],
            "output": str(output / "predictions" / key),
        }
        for name, key, count in SPLITS
    ]
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
