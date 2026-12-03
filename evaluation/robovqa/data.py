"""Fetch the pinned RoboVQA questions and extract their videos."""

import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download


def prepare(config, directory):
    dataset = config["dataset"]
    questions = json.loads(
        Path(hf_hub_download(**dataset, filename=config["questions"])).read_text()
    )
    names = {PurePosixPath(row["video"]).name for row in questions}
    videos = directory / "clips"
    videos.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(**dataset, filename=config["videos"])
    saved = set()
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.parent.name != "clips"
                or path.name not in names
            ):
                continue
            with (
                stream.extractfile(member) as source,
                (videos / path.name).open("wb") as target,
            ):
                shutil.copyfileobj(source, target)
            saved.add(path.name)
    if saved != names:
        raise ValueError(f"Missing RoboVQA videos: {sorted(names - saved)}")
    return questions, videos
