# Z-Image Alexandra Chando on Ascend 910B

The first run downloads [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and the [Alexandra Chando LoRA](https://huggingface.co/nphSi/Z-Image-Lora/tree/f452fa0701d02571d7fb1edbcd7654a4e0244676). The adapter runs at scale 1 for 9 steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/z_image_alexandra_chando/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/) scored **0.95** on both 910B and A100 (80/80 single-object and 18/20 two-object prompts).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_alexandra_chando
```
