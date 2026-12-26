# ChemPunk on MetaX C500

[ChemPunk](https://huggingface.co/Conflictx/Chempunk/tree/55a685530db700b13eb979cea68dda32a6e82cb6)
adds a learned style token to
[Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).
The [A100 settings](../../../models/chem_punk/config.json)
use FP16 weights, four DDIM steps and guidance 7.5 at 512 × 512.
C500 uses a causal mask for CLIP attention and adds the bias to selected
UNet convolution outputs in FP32 before rounding to FP16.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card’s render node. The
launcher downloads the base model and the embedding. Include `ChemPunk`
in the prompt to activate the style.

```sh
bash tianyi/platforms/MUXI_C500/chem_punk/run.sh \
  --prompt 'a small castle on a hill, ChemPunk, detailed illustration' \
  --seed 42 --output /outputs/castle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
official prompts and device seeds 42–141. None of these prompts contains
`ChemPunk`, so the score measures object generation with the style inactive.
Both platforms scored 0.10625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chem_punk
```
