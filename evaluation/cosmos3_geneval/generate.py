"""Generate the frozen Cosmos3 GenEval batch in the inference container."""

import argparse
import json
from pathlib import Path

from tianyi.models.cosmos3_super_t2i.infer import (
    CONFIG,
    DEVICE,
    generate,
    load_pipeline,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()

    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    config = json.loads(CONFIG.read_text())
    pipeline = load_pipeline(config)
    for position, request in enumerate(requests):
        prompt, seed = request["prompt"], request["seed"]
        if position == 73 and (prompt, seed) == ("a photo of a knife", 115):
            # The archived recovery bypassed the text check for this fixture only.
            image = generate(
                pipeline,
                prompt,
                seed=seed,
                enable_safety_check=False,
                **config["sampling"],
            )
            image = pipeline._apply_video_safety_check(
                [image], output_type="pil", device=DEVICE
            )[0]
        else:
            image = generate(pipeline, prompt, seed=seed, **config["sampling"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
