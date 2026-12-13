# FLUX Product Ad Backdrop on MetaX C500

[Product Ad Backdrop](https://huggingface.co/prithivMLmods/Flux-Product-Ad-Backdrop)
is a LoRA for product photography. It uses
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
with BF16 weights and model CPU offload.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated render node. From the repository
root, run the following command with the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_product_ad_backdrop/run.sh \
  --prompt 'Product Ad, an amber glass bottle on a stone pedestal' \
  --seed 42 --output /outputs/bottle.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged, with CPU seeds 42 through 141. The runner generates
one 768 × 1024 image per prompt in 28 steps at guidance 3.5. The detector
runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_product_ad_backdrop
```
