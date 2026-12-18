"""Prepare the synthetic portrait and eight seconds of LibriSpeech audio."""

import io
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from torch.hub import download_url_to_file, get_dir


def portrait():
    path = hf_hub_download(
        "willalexm/synthetic-identity-faces",
        "data/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="871946d0dfd1fb9a1ff82df644d3729386fb68a8",
    )
    rows = pq.read_table(
        path,
        columns=["image"],
        filters=[("identity", "=", "id0888"), ("is_base", "=", True)],
    )
    return rows["image"][0].as_py()["bytes"]


def speech():
    archive = Path(get_dir()) / "datasets/librispeech-test-clean.tar.gz"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(
            "https://www.openslr.org/resources/12/test-clean.tar.gz",
            str(archive),
            hash_prefix="39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
        )
    with tarfile.open(archive) as data:
        clip = data.extractfile(
            "LibriSpeech/test-clean/2094/142345/2094-142345-0001.flac"
        )
        return sf.read(io.BytesIO(clip.read()), frames=128000, dtype="int16")


if __name__ == "__main__":
    Path("/outputs/portrait.png").write_bytes(portrait())
    samples, rate = speech()
    sf.write("/outputs/driving.wav", samples, rate, subtype="PCM_16")
