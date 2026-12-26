# Animagine XL 4.0 on MLU590

[Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0/tree/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96) is an SDXL model for anime illustrations. The first run downloads the Diffusers components from Hugging Face.

## Inference

Run from the repository root using the shared MLU590 image. The [A100 configuration](../../../models/animagine_xl_4_0/config.json) sets 20 Euler ancestral steps, guidance 7 and a fixed negative prompt at 768 × 768. The FP16 pipeline uses the [shared noise tables](../chronoedit_14b/README.md#inference) for the initial latents and each sampling step.

```sh
bash tianyi/platforms/MLU_590/animagine_xl_4_0/run.sh \
    --prompt 'a train crossing a mountain bridge at sunset, anime illustration' --seed 42 --output /outputs/animagine_xl_4_0/train.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model animagine_xl_4_0
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The archived scores were **0.65625** on MLU590 and **0.6375** on A100. The CPU detector used here scored 0.6625 on the same A100 images, changing one two-object decision.
