"""Read the frozen test captions and download only the selected reference motions."""

import json
from pathlib import Path
from zipfile import ZipFile

import requests
from huggingface_hub import hf_hub_download, hf_hub_url

from evaluation.zip_members import download_member

DATASET = {
    "repo_id": "lxxiao/272-dim-HumanML3D",
    "revision": "a8787eaac0b2247e26f1e58ef824cd8c0c3351fc",
    "repo_type": "dataset",
}
MEMBERS = Path(__file__).with_name("members.json")


def prepare(root):
    members = json.loads(MEMBERS.read_text())
    captions = hf_hub_download(**DATASET, filename="texts.zip")
    request_list = []
    with ZipFile(captions) as archive:
        for position, member in enumerate(members):
            model_id = member["id"]
            text = archive.read(f"texts/{model_id}.txt").decode()
            prompt = next(
                caption.strip()
                for caption, _, start, end in (
                    line.split("#") for line in text.splitlines()
                )
                if caption.strip() and float(start) == float(end) == 0
            )
            request_list.append(
                {"id": model_id, "prompt": prompt, "seed": 42 + position}
            )

    url = hf_hub_url(**DATASET, filename="motion_data.zip")
    root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for member in members:
            download_member(
                session, url, f"{member['id']}.npy", member, root / "reference"
            )
    path = root / "requests.json"
    path.write_text(json.dumps(request_list, indent=2) + "\n")
    return path
