# FLUX Dark Fantasy Illustration v2 on MetaX C500

Dark Fantasy Illustration v2 adds a dark-fantasy painting style to FLUX.1-dev. Both platforms use the LoRA at scale 1.2, FP16 inference with model CPU offload, and FP32 VAE decoding. Sampling uses 1024 × 1024 images, 28 Flow Match Euler steps, guidance 3.5, a 512-token limit, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Dark Fantasy adapter](https://huggingface.co/nerijs/dark-fantasy-illustration-flux/tree/f683fc8437128a8c09c10d85ebc33e6c119470c8)

```sh
bash tianyi/platforms/MUXI_C500/nerijs_flux_dark_fantasy/run.sh \
  --prompt 'a ruined tower under a red moon' --seed 42 --output /outputs/tower.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.94375** on C500 and **0.9125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nerijs_flux_dark_fantasy
```
