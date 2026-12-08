# Qwen 360 Diffusion on MetaX C500

Qwen 360 Diffusion adds equirectangular panorama generation to Qwen-Image. The runner downloads the pinned base model and v1 LoRA on first use. It uses BF16, a CPU seed, 12 FlowMatch Euler steps, and true CFG 4 for 1024 × 512 images. [Qwen-Image weights](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Qwen 360 Diffusion weights](https://huggingface.co/ProGamerGov/qwen-360-diffusion/tree/f63e5de60bd27b7d9af9c64f8c591381775ea9aa)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/qwen_360_diffusion/run.sh \
  --prompt "360-degree panorama of a lakeside forest at sunrise" \
  --seed 42 --output /outputs/qwen-360.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.86875** and A100 scored **0.89375**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_360_diffusion
```
