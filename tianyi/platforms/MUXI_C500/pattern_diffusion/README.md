# Pattern Diffusion on MetaX C500

[Pattern Diffusion](https://huggingface.co/Arrexel/pattern-diffusion/tree/89dbf0d25ec8621d880bfa07edf8275cb1e176d6)
generates 512 × 512 patterns from text. It uses the [A100 FP16 pipeline](../../../models/pattern_diffusion/config.json)
with 50 DDIM steps, guidance 7.5 and a CPU generator. C500 uses math attention
in the UNet and accumulates CLIP residuals in FP32. Each CLIP LayerNorm takes
FP16 inputs, computes in FP32 and returns FP16.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The first run downloads the model
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/pattern_diffusion/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
with seeds 42–141. Both platforms scored 0.05625 across the two categories.
Four images received different judgments.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pattern_diffusion
```
