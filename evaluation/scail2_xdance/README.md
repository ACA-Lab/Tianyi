# SCAIL-2 on X-Dance

The C500 evaluator downloads 15 frozen reference and driving-video pairs
from X-Dance. It generates 33 frames at 512 × 896 and 16 fps and scores
VBench-I2V DINO subject consistency on CPU.
[X-Dance dataset](https://huggingface.co/datasets/MCG-NJU/X-Dance)

```sh
python3 -m evaluation.scail2_xdance.evaluate_MUXIC500
```

Use `--score-only` to score videos from an existing evaluation output
directory.
