# Technically Color on MLU590

[Technically Color](https://huggingface.co/renderartist/Technically-Color-Z-Image-Turbo) is a color styling LoRA for Z-Image-Turbo. The launcher downloads the BF16 base model and adapter from the [shared configuration](../../../models/z_image_turbo_technically_color/config.json). It applies the LoRA at weight 1 and moves each component onto the MLU when needed.

## Inference

The sampler uses eight steps at 512 × 512 with guidance disabled. A CPU generator supplies the initial noise.

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_technically_color/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/technically_color/bench.png
```

## GenEval

The [GenEval runner](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141. The CPU evaluator averages the single-object and two-object scores. The mean was **0.850** on MLU590 and **0.875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_technically_color
```
