"""Rank text captions for an image with SigLIP2 on MetaX C500."""

import argparse
import json
from pathlib import Path

from tianyi.models.siglip2_advanced_vision.infer import encode_images, encode_text, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text", nargs="+", required=True)
    args = parser.parse_args()

    processor, model = load()
    image = encode_images(processor, model, [args.image])
    text = encode_text(processor, model, args.text)
    scores = (image @ text.T)[0].tolist()
    print(
        json.dumps(
            [
                {"text": caption, "cosine": score}
                for caption, score in zip(args.text, scores, strict=True)
            ]
        )
    )


if __name__ == "__main__":
    main()
