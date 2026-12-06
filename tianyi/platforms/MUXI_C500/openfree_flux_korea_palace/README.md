# FLUX Korea Palace LoRA on MetaX C500

The Korea Palace adapter runs on FLUX.1-dev to generate images from text. C500 shares the A100 loader and uses BF16, model CPU offload, 512 × 512 pixels, 20 steps, guidance 3.5, and a 256-token T5 limit. The C500 sampler follows the archived CUDA Philox draw order for the initial latents. [Korea Palace adapter](https://huggingface.co/openfree/flux-lora-korea-palace/tree/9b6a824f5f1b62f97ad4ade0d3a285057b0f2b6c) · [FLUX.1-dev weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned base from ModelScope and the adapter from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_korea_palace/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Both platforms scored **0.91875** on the same 100 GenEval prompts. Each correctly classified 79 of 80 single-object images and 17 of 20 two-object images. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_korea_palace
```
