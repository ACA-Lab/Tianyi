"""Fetch the frozen VIGOR Seattle tile and its matching official DSM."""

import hashlib
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, hf_hub_url
from remotezip import RemoteZip

TILE = "satellite_47.55863314490528_-122.28787035570775"
SATELLITE_SHA256 = "187ec5c4627259b89742f8b472660bf0350f19819949319ed18bbeddf1e2c57b"
DSM_SHA256 = "b402d46a415c3eadef2e2d4578d3a76a482303db9d4ec681a6fb90c2a655525f"


def save_checked(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected Seattle fixture: {path.name}")
    path.write_bytes(data)


def main():
    directory = Path("/outputs/fixture")
    directory.mkdir(exist_ok=True)
    tile = hf_hub_download(
        "An-Xiao/MIG-RS-Bench",
        f"images/VIGOR/Seattle/satellite/{TILE}.png",
        repo_type="dataset",
        revision="facee528779ec708a64439a8e7088d7863f0012c",
    )
    save_checked(directory / "satellite.png", Path(tile).read_bytes(), SATELLITE_SHA256)
    url = hf_hub_url(
        "qian43/VIGOR_SAT3DGEN_add_skymask_DSM_satdepth",
        "Seattle_DSM.zip",
        repo_type="dataset",
        revision="37d4ddf300eee77d5d8e54ca3cf1bdfc2dcee744",
    )
    with (
        requests.Session() as session,
        RemoteZip(url, session=session, timeout=90) as archive,
    ):
        dsm = archive.read(f"Seattle_DSM/{TILE}_dsm.npz")
    save_checked(directory / "dsm.npz", dsm, DSM_SHA256)


if __name__ == "__main__":
    main()
