"""Generate the fixed class batches on MLU590 and score pool3 features on CPU."""

import json
from pathlib import Path

from evaluation.imm_imagenetv2.evaluate import (
    FIXTURES,
    generate_set,
    prepare_references,
    score,
)
from tianyi.platforms.MLU_590.luma_imm.infer import generate, load_model

if __name__ == "__main__":
    output = Path("/outputs")
    rows = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
    reference = prepare_references(output, rows)
    generated = output / "generated"
    generate_set(generated, rows, load_model, generate)
    score(output, reference, generated, len(rows), "cpu")
