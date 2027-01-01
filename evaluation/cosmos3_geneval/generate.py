"""Generate the frozen Cosmos3 GenEval batch in the inference container."""

import argparse
import json
from pathlib import Path

from tianyi.models.cosmos3_super_t2i.infer import (
    CONFIG,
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
    for request in requests:
        prompt, seed = request["prompt"], request["seed"]
        image = generate(pipeline, prompt, seed=seed, **config["sampling"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
