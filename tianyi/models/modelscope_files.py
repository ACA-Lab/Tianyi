"""Fetch the named files from an immutable ModelScope revision into the Torch cache."""

from pathlib import Path
from urllib.parse import urlencode

from torch.hub import download_url_to_file, get_dir


def download_files(repo_id, revision, files):
    directory = Path(get_dir()) / "modelscope" / repo_id / revision
    for name, sha256 in files.items():
        local = directory / name
        if not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            query = urlencode({"Revision": revision, "FilePath": name})
            url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo?{query}"
            download_url_to_file(url, str(local), hash_prefix=sha256)
    return directory
