# FLUX Ton618 Tarot Cards on MetaX C500

Ton618 Tarot Cards applies a tarot illustration style to FLUX.1-dev. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, and a 256-token limit. The C500 entry keeps the seed and GPU generator arguments and uses the Philox first draw from the C500 acceptance run.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and adapter on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Ton618 Tarot Cards adapter](https://huggingface.co/prithivMLmods/Ton618-Tarot-Cards-Flux-LoRA/tree/f10e3197a2de8581ab3917dea9954b4248931bfd)

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_ton618_tarot/run.sh \
  --prompt 'a tarot card depicting a fox beneath the moon' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.9875** on C500 and **0.99375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_tarot
```
