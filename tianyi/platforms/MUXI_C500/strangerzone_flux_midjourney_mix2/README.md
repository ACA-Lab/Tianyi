# FLUX Midjourney Mix2 on MetaX C500

Midjourney Mix2 is a FLUX.1-dev LoRA for stylized text-to-image generation. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, and a 256-token limit. The C500 entry uses the same seed and GPU generator arguments as A100 and preserves the first Philox draw used for C500 acceptance.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and adapter on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Midjourney Mix2 adapter](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix2-LoRA/tree/6b6aaf586f83fd2093519fb62015a771c7aff240)

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_midjourney_mix2/run.sh \
  --prompt 'a moonlit greenhouse with hanging lanterns' --seed 42 --output /outputs/greenhouse.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.99375** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_midjourney_mix2
```
