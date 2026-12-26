# FLUX Toy Box v2 on MLU590

[FLUX Toy Box v2](https://huggingface.co/renderartist/toyboxflux/tree/bd130738659a807465f27d09cbd1718a27c9d8e0) draws packaged toys. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the LoRA. The adapter strength is 0.8, midway through the author's recommended range.

## Inference

Run from the repository root. The MLU590 computes in BF16. Model CPU offload moves each component to the device when needed. Sampling uses 20 FlowMatch Euler steps, guidance 3.5 and 512 × 512 output.

```sh
bash tianyi/platforms/MLU_590/renderartist_flux_toy_box/run.sh --prompt 't0yb0x, simple toy design, detailed toy design, 3D render, a blue toy train' --seed 42 --output /outputs/renderartist_flux_toy_box.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) uses the first 100 prompts unchanged and device seeds 42–141. MLU590 draws the initial BF16 noise with Philox to approximate the A100 generator. GenEval scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model renderartist_flux_toy_box
```
