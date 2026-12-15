"""Score the edited LOVEU videos with the pinned CLIP model on MetaX C500."""

import json
from pathlib import Path

from evaluation.loveu_tgve._benchmark import score

if __name__ == "__main__":
    config = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    clip = config["clip"]
    clip["pretrained_model_name_or_path"] = clip.pop("repo_id")
    score(config)
