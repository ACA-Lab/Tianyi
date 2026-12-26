"""Evaluate SD3.5 Large on the published PartiPrompts list."""

import csv
from io import TextIOWrapper
from urllib.request import urlopen

from evaluation._clipscore_MUXIC500 import benchmark

URL = "https://raw.githubusercontent.com/google-research/parti/5a657978134374ce28973948331b319adef164bd/PartiPrompts.tsv"


def prompts():
    with urlopen(URL) as response, TextIOWrapper(response, encoding="utf-8") as table:
        return [row["Prompt"] for row in csv.DictReader(table, delimiter="\t")]


if __name__ == "__main__":
    benchmark("evaluation.partiprompts.evaluate_MUXIC500", "partiprompts", prompts, 595)
