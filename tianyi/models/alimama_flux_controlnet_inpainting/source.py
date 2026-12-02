"""Cache the pinned author modules in the caller's Torch cache."""

import json
from pathlib import Path

from torch.hub import download_url_to_file, get_dir


def fetch_source(repo_id, revision, files):
    root = Path(get_dir()) / "github" / repo_id / revision
    root.mkdir(parents=True, exist_ok=True)
    for filename, sha256 in files.items():
        path = root / filename
        if not path.is_file():
            url = f"https://raw.githubusercontent.com/{repo_id}/{revision}/{filename}"
            download_url_to_file(url, str(path), hash_prefix=sha256)
    return root


if __name__ == "__main__":
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    print(fetch_source(**config["author"]))
