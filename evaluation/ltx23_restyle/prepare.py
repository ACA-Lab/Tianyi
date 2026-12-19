"""Prepare the frozen YouTube-VOS clips and WikiArt styles."""

import hashlib
import json
import subprocess
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory

import gdown
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.ltx23_restyle.fixtures import prompt_for, read_fixtures

YOUTUBE_VOS_ID = "1bw8KcpzfrT08HYbuROZmY0bp4TkYl4_g"
YOUTUBE_VOS_SHA256 = "3c847cd8f64ec6219db88671681303e84537e5478d53a88534592761ba74eb03"
WIKIART_REVISION = "d559852d2b232e0fcf195e775866964f0564f2b5"


def prepare_references(directory, fixtures):
    source = hf_hub_download(
        "huggan/wikiart",
        "data/train-00000-of-00072.parquet",
        revision=WIKIART_REVISION,
        repo_type="dataset",
    )
    selected = {
        fixture["wikiart_row"]: position for position, fixture in enumerate(fixtures)
    }
    row = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=16, columns=["image"]):
        for record in batch.column("image"):
            if row in selected:
                position = selected[row]
                destination = directory / f"{position:03d}.jpg"
                # The dataset viewer re-encoded the images before the A100 run.
                with Image.open(BytesIO(record.as_py()["bytes"])) as image:
                    image.save(destination, "JPEG")
                if (
                    hashlib.sha256(destination.read_bytes()).hexdigest()
                    != fixtures[position]["reference_sha256"]
                ):
                    raise ValueError(f"WikiArt reference differs at row {row}")
            row += 1


def prepare_videos(directory, fixtures):
    cache = Path.home() / ".cache/torch/youtube-vos"
    cache.mkdir(parents=True, exist_ok=True)
    source = gdown.cached_download(
        f"https://drive.google.com/uc?id={YOUTUBE_VOS_ID}",
        path=str(cache / "valid-2019.tar"),
        hash=f"sha256:{YOUTUBE_VOS_SHA256}",
    )
    wanted = {fixture["sequence"] for fixture in fixtures}
    frames = defaultdict(list)
    with open_tar(source, "r:") as archive:
        for member in archive:
            parts = member.name.split("/")
            if (
                member.isfile()
                and len(parts) == 4
                and parts[:2] == ["valid", "JPEGImages"]
                and parts[2] in wanted
                and parts[3].endswith(".jpg")
            ):
                frames[parts[2]].append(member)

        for position, fixture in enumerate(fixtures):
            selected = sorted(
                frames[fixture["sequence"]],
                key=lambda member: int(Path(member.name).stem),
            )[:25]
            if len(selected) != 25:
                raise ValueError(f"Incomplete source sequence {fixture['sequence']}")
            with TemporaryDirectory(prefix="ytvos-") as name:
                temp = Path(name)
                for index, member in enumerate(selected):
                    with archive.extractfile(member) as frame:
                        (temp / f"{index:05d}.jpg").write_bytes(frame.read())
                target = directory / f"{position:03d}.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-framerate",
                        "6",
                        "-i",
                        str(temp / "%05d.jpg"),
                        "-vf",
                        "scale=576:320:force_original_aspect_ratio=increase,crop=576:320,"
                        "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
                        "tpad=stop_mode=clone:stop_duration=1",
                        "-frames:v",
                        "97",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        "-threads",
                        str(fixture.get("encoder_threads", 2)),
                        str(target),
                    ],
                    check=True,
                )
            if (
                hashlib.sha256(target.read_bytes()).hexdigest()
                != fixture["video_sha256"]
            ):
                raise ValueError(f"YouTube-VOS clip differs for {fixture['sequence']}")


def main():
    work = Path("/outputs")
    fixtures = read_fixtures()
    sources = work / "sources"
    references = work / "references"
    sources.mkdir(exist_ok=True)
    references.mkdir(exist_ok=True)
    prepare_references(references, fixtures)
    prepare_videos(sources, fixtures)

    with (work / "requests.jsonl").open("w") as stream:
        for position, fixture in enumerate(fixtures):
            request = {
                "video": str(sources / f"{position:03d}.mp4"),
                "reference": str(references / f"{position:03d}.jpg"),
                "prompt": prompt_for(fixture),
                "seed": 42 + position,
                "output": str(work / "videos" / f"{position:03d}.mp4"),
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    main()
