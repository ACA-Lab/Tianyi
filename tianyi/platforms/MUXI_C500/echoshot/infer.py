"""Generate three-shot EchoShot videos on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.echoshot.infer import main as generate


def main():
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    generate(source_dir=Path("/opt/tianyi/echoshot"))


if __name__ == "__main__":
    main()
