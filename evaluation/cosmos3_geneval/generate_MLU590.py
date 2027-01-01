"""Render the 99 shared GenEval inputs with the Cosmos3 Super evaluation settings."""

import json
from pathlib import Path

from tianyi.platforms.MLU_590.cosmos3_super_t2i.infer import (
    CONFIG,
    generate,
    load_pipeline,
)


def main():
    requests = Path("/outputs/requests.jsonl").read_text().splitlines()
    config = json.loads(CONFIG.read_text())
    pipeline = load_pipeline(config)
    for line in requests:
        request = json.loads(line)
        prompt, seed = request["prompt"], request["seed"]
        image = generate(pipeline, prompt, seed=seed, **config["sampling"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
