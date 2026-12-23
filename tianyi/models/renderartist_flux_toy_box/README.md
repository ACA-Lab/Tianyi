# FLUX Toy Box v2 on A100

[This LoRA](https://huggingface.co/renderartist/toyboxflux/tree/bd130738659a807465f27d09cbd1718a27c9d8e0)
draws packaged toys. The example uses the `t0yb0x` trigger.

## Inference

The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
and applies the LoRA at strength 0.8. Sampling uses BF16, 512 × 512 pixels,
20 steps and guidance 3.5. Idle components move to host memory.

```bash
bash tianyi/models/renderartist_flux_toy_box/run.sh \
    --prompt 't0yb0x, simple toy design, detailed toy design, 3D render, a blue toy train' --seed 42 --output /outputs/renderartist_flux_toy_box.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and
device seeds 42–141. The score averages single-object and two-object accuracy.

```bash
python3 evaluation/geneval/evaluate.py --model renderartist_flux_toy_box
```
