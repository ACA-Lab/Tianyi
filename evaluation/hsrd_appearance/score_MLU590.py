"""Score the HSRD appearance pair with the archived CPU renderer and CLIP."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

from ._render_MLU590 import render
from ._score import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lhm_1b", "lhm_1b_hf"), default="lhm_1b_hf")
    args = parser.parse_args()
    output = Path("/outputs")
    result = score(
        output / "canonical.ply",
        output,
        Path(os.environ["LHM_SOURCE"]),
        device="cpu",
        render_views=partial(render, native_checkpoint=args.model == "lhm_1b"),
    )
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
