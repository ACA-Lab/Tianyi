# Mann-E Dreams on MLU590

[Mann-E Dreams](https://huggingface.co/mann-e/Mann-E_Dreams/tree/aeab11b103b9211559139b4039011f634722a758) is an SDXL model for generating images in a few denoising steps.
The [preset](../../../models/mann_e_dreams/config.json) uses the author's single-step DPM++ scheduler
with Karras sigmas. It runs 8 steps at 768 × 768 with guidance 3 and CLIP skip 1.

## Inference

The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/mann_e_dreams/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mann_e_dreams
```
