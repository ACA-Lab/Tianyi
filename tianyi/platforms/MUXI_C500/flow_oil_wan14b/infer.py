"""Generate a 480p Flow Oil video with Wan2.1 on two MetaX C500 cards."""

import json
from itertools import groupby
from pathlib import Path

from tianyi.models.remade_wan_t2v import generate_requests
from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).resolve().parents[3] / "models/flow_oil_wan14b/config.json"


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    config["sampling"]["size"] = [832, 480]
    for initial, rows in groupby(requests, key=lambda row: row["seed"] in (42, 43)):
        options = dict(
            config, threads=4 if initial else 12, cache_negative_prompt=not initial
        )
        generate_requests(options, list(rows))


if __name__ == "__main__":
    main()
