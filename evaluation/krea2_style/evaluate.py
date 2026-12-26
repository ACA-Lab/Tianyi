"""Score Krea 2 style-conditioned text adherence on the first 100 GenEval prompts."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from evaluation.geneval.evaluate import evaluate

REFERENCE_URL = (
    "https://huggingface.co/ostris/Krea2OstrisEdit/resolve/"
    "f7c8fb245171282be356f9fb00e9710dc1830042/images/style_ref_clean.png"
)
REFERENCE_SHA256 = "dd36b3495e36eb94460f9d6d403ea6b9926244ab3f940074a9a214f92e68fc69"
PROMPT_SUFFIX = ", same painted style as the reference image"


def prepare_reference(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with urlopen(REFERENCE_URL, timeout=60) as response:
        image = response.read()
    if hashlib.sha256(image).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The Krea 2 author reference differs from the pinned image")
    reference = "style_ref_clean.png"
    (directory / reference).write_bytes(image)
    return Path("/outputs") / reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/krea2_style_reference")
    )
    args = parser.parse_args()
    directory = args.output_dir / "geneval100"
    metrics = evaluate(
        "krea2_style_reference",
        directory,
        fixed_reference=prepare_reference(directory),
        prompt_suffix=PROMPT_SUFFIX,
    )
    print(f"GenEval (100 images): {metrics['geneval_overall']:.5f} · {directory}")


if __name__ == "__main__":
    main()
