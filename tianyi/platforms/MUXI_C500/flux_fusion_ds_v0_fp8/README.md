# FLUX Fusion DS v0 FP8 on MetaX C500

FLUX Fusion DS merges FLUX.1-schnell and FLUX.1-dev for text-to-image
generation. The [author](https://huggingface.co/Anibaaal/Flux-Fusion-DS-merge-gguf-nf4-fp4-fp8-fp16/blob/94fdba188396c46afd25e0ea8eb803f7b4b9fb4d/README.md)
recommends 4–8 steps. This example uses eight FlowMatch Euler steps at
1536 × 1536 with guidance 3.5.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to the assigned card. The first run downloads the FP8 checkpoint from
Hugging Face and the [FLUX.1-dev configuration, tokenizers and T5 weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope. The transformer and text encoders run in FP16. The VAE
decodes in FP32.

```sh
bash tianyi/platforms/MUXI_C500/flux_fusion_ds_v0_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/flux_fusion_ds_v0_fp8/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_fusion_ds_v0_fp8
```
