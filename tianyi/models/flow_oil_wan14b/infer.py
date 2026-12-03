"""Generate oil-style video with the Wan2.1 T2V 14B adapter."""

import json
from itertools import groupby
from pathlib import Path

from tianyi.models.remade_wan_t2v import generate_requests
from tianyi.models.video_diffusion import read_requests


def main():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    requests = read_requests(__doc__)
    # The first two archived seeds used four CPU threads and uncached T5.
    for initial, rows in groupby(requests, key=lambda row: row["seed"] in (42, 43)):
        options = dict(
            config, threads=4 if initial else 12, cache_negative_prompt=not initial
        )
        generate_requests(options, list(rows))


if __name__ == "__main__":
    main()
