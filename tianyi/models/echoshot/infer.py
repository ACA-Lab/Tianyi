"""Generate a three-shot EchoShot video from a text prompt."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests


def prepare_source(source, work):
    revision = source["revision"]
    prefix = f"EchoShot-{revision}"
    archive = work / "source.tar.gz"
    urlretrieve(
        f"https://codeload.github.com/{source['repo']}/tar.gz/{revision}", archive
    )
    subprocess.run(
        [
            "tar",
            "-xzf",
            archive,
            "-C",
            work,
            "--strip-components=1",
            f"{prefix}/generate.py",
            f"{prefix}/models",
            f"{prefix}/utils",
        ],
        check=True,
    )
    entry = work / "generate.py"
    # The frozen run disables remote prompt extension.
    entry.write_text(
        entry.read_text().replace(
            "from utils.prompt_extend import call_with_messages\n", ""
        )
    )
    return entry


def main(*, source_dir=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    wan = snapshot_download(**config["wan"])

    with TemporaryDirectory(prefix="echoshot-") as directory:
        work = Path(directory)
        entry = (
            prepare_source(config["source"], work)
            if source_dir is None
            else source_dir / "generate.py"
        )
        generated = work / "videos"
        options = [
            arg
            for name, value in config["sampling"].items()
            for arg in (f"--{name}", str(value))
        ]
        for request in requests:
            prompt = "".join(f"[{shot}]{request['prompt']}" for shot in (1, 2, 3))
            subprocess.run(
                [
                    sys.executable,
                    entry,
                    *options,
                    "--prompt",
                    prompt,
                    "--base_seed",
                    str(request["seed"]),
                    "--echoshot_model",
                    checkpoint,
                    "--wan_model",
                    wan,
                    "--out_dir",
                    generated,
                ],
                cwd=entry.parent,
                check=True,
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(next(generated.glob("output_seed*.mp4")), output)


if __name__ == "__main__":
    main()
