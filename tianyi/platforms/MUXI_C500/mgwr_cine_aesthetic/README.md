# Cine Aesthetic on MetaX C500

[Cine Aesthetic](https://huggingface.co/mgwr/Cine-Aesthetic/tree/5295cc0ff8bb6f05a2ede74be4750adfaafc10ac)
is a cinematic style LoRA for FLUX.1-dev. The pipeline adds the author's
`mgwr/cine` trigger and applies the LoRA at strength 0.8.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node and run from
the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md). The first
run downloads the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)
from ModelScope and the LoRA from Hugging Face. The [sampling settings](config.json)
match the A100 run with BF16, model CPU offload, 512 × 512 images,
20 steps and guidance 3.5.

```sh
bash tianyi/platforms/MUXI_C500/mgwr_cine_aesthetic/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/mgwr_cine_aesthetic/bench.png
```

## Evaluation

Generate one image per prompt for the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md) with device seeds
42–141. To reproduce this run on A100, also set the adapter weight to
0.8 and prefix each input with `mgwr/cine, `. GenEval scores the original
prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mgwr_cine_aesthetic
```
