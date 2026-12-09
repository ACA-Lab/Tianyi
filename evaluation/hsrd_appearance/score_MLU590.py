"""Score the HSRD appearance pair with the archived CPU renderer and CLIP."""

import json
import os
from pathlib import Path

from ._render_MLU590 import render
from ._score import score


def main():
    output = Path("/outputs")
    result = score(
        output / "canonical.ply",
        output,
        Path(os.environ["LHM_SOURCE"]),
        device="cpu",
        render_views=render,
    )
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
