# Z-Image-Turbo Children’s Drawings on Ascend 910B

The [Children’s Drawings LoRA](https://huggingface.co/ostris/z_image_turbo_childrens_drawings) runs at scale 1 on [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). It takes 8 steps at 512 × 512.

```bash
tianyi/platforms/Ascend_910B/z_image_turbo_childrens_drawings/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.19375** on 910B and **0.2** on A100.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_childrens_drawings
```
