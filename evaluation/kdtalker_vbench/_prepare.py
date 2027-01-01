"""Prepare the synthetic portrait and eight seconds of LibriSpeech audio."""

import io
import os
import shutil
import tarfile
from pathlib import Path


def portrait():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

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
    import soundfile as sf
    from torch.hub import download_url_to_file, get_dir

    archive = Path(get_dir()) / "datasets/librispeech-test-clean.tar.gz"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(
            "https://www.openslr.org/resources/12/test-clean.tar.gz",
            str(archive),
        )
    with tarfile.open(archive) as data:
        clip = data.extractfile(
            "LibriSpeech/test-clean/2094/142345/2094-142345-0001.flac"
        )
        return sf.read(io.BytesIO(clip.read()), frames=128000, dtype="int16")


def prepare(output):
    source = os.environ.get("TIANYI_KDTALKER_INPUTS")
    if source:
        shutil.copyfile(Path(source) / "id0888.png", output / "portrait.png")
        shutil.copyfile(Path(source) / "2094-142345-0001.wav", output / "driving.wav")
        return

    import soundfile as sf

    (output / "portrait.png").write_bytes(portrait())
    samples, rate = speech()
    sf.write(str(output / "driving.wav"), samples, rate, subtype="PCM_16")


if __name__ == "__main__":
    prepare(Path("/outputs"))
