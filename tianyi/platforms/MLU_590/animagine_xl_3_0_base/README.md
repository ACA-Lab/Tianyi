# Animagine XL 3.0 Base on MLU590

[Animagine XL 3.0 Base](https://huggingface.co/cagliostrolab/animagine-xl-3.0-base/tree/ea805598f9b809f2f094299ac9b648ac24f36785) is an SDXL model for anime illustrations. The first run downloads the Diffusers components from Hugging Face.

## Inference

Run from the repository root using the shared MLU590 image. The [A100 configuration](../../../models/animagine_xl_3_0_base/config.json) sets 20 Euler ancestral steps, guidance 7 and a fixed negative prompt at 768 × 768. The FP16 pipeline uses the [shared noise tables](../chronoedit_14b/README.md#inference) for the initial latents and each sampling step.

```sh
bash tianyi/platforms/MLU_590/animagine_xl_3_0_base/run.sh \
    --prompt 'a lighthouse at dawn, anime illustration' --seed 42 --output /outputs/animagine_xl_3_0_base/lighthouse.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model animagine_xl_3_0_base
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU detector scored **0.80625** on MLU590 images and **0.81875** on A100 images.
