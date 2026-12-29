# Z-Image-Turbo training adapter v2 on Ascend 910B

The [v2 training adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter) runs with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) at 512 × 512, 24 steps and guidance 2.5.

```bash
bash tianyi/platforms/Ascend_910B/z_image_turbo_training_adapter/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.94375**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_training_adapter
```
