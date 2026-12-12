# Toy Box Flux v2 on MetaX C500

[Toy Box Flux v2](https://huggingface.co/renderartist/toyboxflux/tree/bd130738659a807465f27d09cbd1718a27c9d8e0)
depicts objects as small 3D toys. It uses the
[FLUX.1-dev base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)
from ModelScope and the LoRA from Hugging Face.

## Inference

Build the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE`
to the allocated card's render node. Run from the repository root.
The [sampling settings](config.json) use FlowMatch Euler with 20 steps,
guidance 3.5 and LoRA strength 0.8. The BF16 pipeline uses model CPU
offload and produces one 512 × 512 image.

```sh
bash tianyi/platforms/MUXI_C500/renderartist_flux_toy_box/run.sh \
  --prompt 't0yb0x, simple toy design, detailed toy design, 3D render, a blue toy train with yellow wheels' \
  --seed 42 --output /outputs/renderartist_flux_toy_box/example.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/) on the first 100 prompts with device seeds
42–141. The trigger words in the example apply only to that image.
GenEval uses the original prompts for generation and scoring. The A100
comparison also applies the LoRA at 0.8. The A100 launcher defaults to 1.0.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model renderartist_flux_toy_box
```
