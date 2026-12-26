# FLUX Fashion Hut Modeling on MetaX C500

[Fashion Hut Modeling](https://huggingface.co/prithivMLmods/Fashion-Hut-Modeling-LoRA)
is a LoRA for fashion photography. It runs on
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
with BF16 weights and model CPU offload.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated C500 render node. From the
repository root, run the following command with the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_fashion_hut/run.sh \
  --prompt 'Modeling of a denim jacket in a sunlit studio' \
  --seed 42 --output /outputs/denim.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged, with CPU seeds 42 through 141. Each image is 1024 × 1024
and takes 28 steps at guidance 3.5. The detector runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_fashion_hut
```
