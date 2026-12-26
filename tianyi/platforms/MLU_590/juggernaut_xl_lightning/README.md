# Juggernaut XL Lightning on MLU590

[Juggernaut XL Lightning](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/tree/9c35e7ca1112b7e567ae7b24400b83935909916d) is a distilled SDXL model for photorealistic images.
The [preset](../../../models/juggernaut_xl_lightning/config.json) uses the author's single-step DPM++ scheduler
with Karras sigmas. It runs 6 steps at 1024 × 1024 with guidance 1.8.

## Inference

The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/juggernaut_xl_lightning/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_xl_lightning
```
