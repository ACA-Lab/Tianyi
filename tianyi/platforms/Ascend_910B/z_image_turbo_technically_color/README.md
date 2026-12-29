# Technically Color Z-Image-Turbo on Ascend 910B

The [Technically Color LoRA](https://huggingface.co/renderartist/Technically-Color-Z-Image-Turbo) runs at scale 1 with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). It takes 8 steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/z_image_turbo_technically_color/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.85**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_technically_color
```
