# Sammod on MLU590

[Sammod](https://huggingface.co/jinofcoolnes/sammod) is a Stable Diffusion text-to-image model. This runner uses the [A100 settings](../../../models/sammod/config.json) with 25 PNDM steps, guidance 7.5 and the negative prompt `blurry, deformed, text, watermark`.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the pinned Diffusers checkpoint from Hugging Face and loads it in FP16. Each prompt produces one 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/sammod/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU scorer averages the accuracies for 80 single-object and 20 two-object prompts. MLU590 scored **0.75** and A100 scored **0.73125**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sammod
```
