"""Run the RAVEN author CLI with its on-disk video outputs."""

import runpy

from common.logging import Logger


def keep_local_videos(self, videos, **kwargs):
    """Accept the completed files when the trial has no logging plugins."""
    for path in videos.values():
        if not path.is_file():
            raise FileNotFoundError(path)


if __name__ == "__main__":
    Logger.log_video = keep_local_videos
    runpy.run_module("common.launch", run_name="__main__")
