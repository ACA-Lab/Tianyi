# DMD2 on MLU590

[DMD2](https://huggingface.co/tianweiy/DMD2) distills SDXL into a four-step text-to-image model. The launcher downloads the [same SDXL base and LoRA as A100](../../../models/dmd2/config.json), fuses the LoRA at scale 1 and generates 1024 × 1024 images in FP16.

## Inference

The LCM scheduler uses timesteps 999, 749, 499 and 249 with guidance set to 0. Both platforms draw noise from a seeded CPU generator.

```sh
bash tianyi/platforms/MLU_590/dmd2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

The first 100 prompts use seeds 42–141. The MLU generates the images and the CPU detector scores them in the same container image. DMD2 passed 80 of 80 single-object prompts and 15 of 20 two-object prompts, giving a category mean of **0.875**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dmd2
```
