# 360 Diffusion LoRA on MetaX C500

360 Diffusion LoRA adds panorama generation to Stable Diffusion 1.5. The runner downloads the pinned Stable Diffusion checkpoint and LoRA on first use. The archived settings use FP16, 512 × 512 images, 50 PNDM steps, CFG 7.5, CLIP skip 2, and CPU seeds. [Stable Diffusion 1.5 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [360 Diffusion weights](https://huggingface.co/ProGamerGov/360-Diffusion-LoRA-sd-v1-5/tree/7e572bfa4b8590327ce6afca2dd41fa054ee7025)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/panorama_360_diffusion_lora/run.sh \
  --prompt "360 panorama, a stone courtyard surrounded by trees" \
  --seed 42 --output /outputs/360-diffusion.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.50000** and A100 scored **0.50625**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model panorama_360_diffusion_lora
```
