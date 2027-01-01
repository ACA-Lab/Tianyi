"""Prepare the synthetic portrait and eight seconds of LibriSpeech audio."""

import hashlib
import io
import os
import subprocess
import tarfile
from pathlib import Path

PORTRAIT_SHA256 = "5b42a9f94f4764872657213d866effa1416e12edc26363a09798d5e93bda3ce9"
AUDIO_SHA256 = "61fe7a23faff42ade8caec969a826f55de1e6684cbbf64124f5470a36983c2c7"
PCM_SHA256 = "4e6199e72eed95e31d9517a21127a16aad1ebc7156a7bc232c914faba7378b1f"


def checked(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"KDTalker SHA-256 mismatch for {name}")
    return data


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
            hash_prefix="39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
        )
    with tarfile.open(archive) as data:
        clip = data.extractfile(
            "LibriSpeech/test-clean/2094/142345/2094-142345-0001.flac"
        )
        return sf.read(io.BytesIO(clip.read()), frames=128000, dtype="int16")


def prepare(output, *, muxi_runner=None):
    """Use the archived pair when supplied, or extract the same two inputs."""
    source = os.environ.get("TIANYI_KDTALKER_INPUTS")
    if source:
        root = Path(source)
        image = (root / "id0888.png").read_bytes()
        audio = (root / "2094-142345-0001.wav").read_bytes()
        checked(image, PORTRAIT_SHA256, "id0888.png")
        checked(audio, AUDIO_SHA256, "2094-142345-0001.wav")
        (output / "portrait.png").write_bytes(image)
        (output / "driving.wav").write_bytes(audio)
    elif muxi_runner:
        subprocess.run(
            [
                muxi_runner,
                "--cpu",
                "-m",
                "evaluation.kdtalker_vbench._prepare_MUXIC500",
            ],
            env={
                **os.environ,
                "TIANYI_OUTPUT_DIR": str(output),
                "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/reactivegwm:/opt/tianyi/humo/deps",
            },
            check=True,
        )
    else:
        import soundfile as sf

        image = checked(portrait(), PORTRAIT_SHA256, "id0888.png")
        samples, rate = speech()
        if rate != 16000 or samples.shape != (128000,):
            raise ValueError("Expected eight seconds of mono audio at 16 kHz")
        # The WAV header depends on the encoder. Compare the decoded samples.
        checked(samples.astype("<i2").tobytes(), PCM_SHA256, "2094-142345-0001 PCM")
        (output / "portrait.png").write_bytes(image)
        sf.write(str(output / "driving.wav"), samples, rate, subtype="PCM_16")


if __name__ == "__main__":
    prepare(Path("/outputs"))
