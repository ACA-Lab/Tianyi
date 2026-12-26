"""Score TRELLIS meshes generated in the shared MLU590 container."""

import json
from pathlib import Path

from evaluation.gso_trellis_text.evaluate import references, score

if __name__ == "__main__":
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    output = Path("/outputs")
    references(fixtures, output / "reference")
    score(fixtures, output)
