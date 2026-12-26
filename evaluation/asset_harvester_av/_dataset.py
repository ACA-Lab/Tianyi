"""Download the fixed NVIDIA AV object used for Asset Harvester evaluation."""

import json
from urllib.request import urlretrieve

REVISION = "fc581868172b284ca50a1fa70825e73769791713"
DATA_URL = f"https://raw.githubusercontent.com/NVIDIA/asset-harvester/{REVISION}/data_samples/rectified_AV_objects"
SAMPLE = "VRU_pedestrians/0d7b602f2da8c364"


def download_views(data_root):
    for role in ("input_views", "reserved_views"):
        directory = data_root / SAMPLE / role
        directory.mkdir(parents=True, exist_ok=True)
        source = f"{DATA_URL}/{SAMPLE}/{role}"
        camera = directory / "camera.json"
        urlretrieve(f"{source}/camera.json", camera)
        metadata = json.loads(camera.read_text())
        for filename in metadata["frame_filenames"] + metadata["mask_filenames"]:
            urlretrieve(f"{source}/{filename}", directory / filename)
    (data_root / "sample_paths.json").write_text(
        json.dumps({"samples": [SAMPLE]}) + "\n"
    )
