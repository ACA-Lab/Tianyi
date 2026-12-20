# Complex Lineart on MetaX C500

Complex Lineart turns text into detailed line drawings. The first run
downloads the [Diffusers components](https://huggingface.co/Conflictx/Complex-Lineart/tree/dde442f43c4a71c0d0c1ca943f2d26c7b721d445)
from Hugging Face.

## Inference

Build the [shared C500 image](../README.md#setup)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/complex_lineart/run.sh \
  --prompt 'a clock tower on a hillside' --seed 42 \
  --output /outputs/complex_lineart/tower.png
```

The runner adds `ComplexLA style,` to the prompt and uses the
[author's recommended resolution](https://huggingface.co/Conflictx/Complex-Lineart/blob/dde442f43c4a71c0d0c1ca943f2d26c7b721d445/README.md)
of 768 × 768. It generates in FP16 with 50 PNDM steps and guidance 7.5.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt using CPU seeds 42–594 and averages the six category accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model complex_lineart --full
```

Results are saved in `outputs/complex_lineart/geneval553_muxic500/`.
Add `--score-only` to reuse the 553 images. For a
[matched A100 comparison](../../../../evaluation/geneval/README.md#complex-lineart-on-a100-and-c500),
use the 768 × 768 configuration on both platforms.
