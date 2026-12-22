# Marvel What If Diffusion on MLU590

[Marvel What If Diffusion](https://huggingface.co/ItsJayQz/Marvel_WhatIf_Diffusion) generates comic-style illustrations from text. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/marvel_what_if_diffusion/config.json) with A100. It generates 512 × 512 images in FP16 with 50 PNDM steps and guidance 7.5.

## Inference

Both platforms generate the initial noise on CPU. Run from the repository root. The first launch downloads the model from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/marvel_what_if_diffusion/run.sh \
    --prompt 'a comic book illustration of a city at dusk' --seed 42 \
    --output /outputs/marvel_what_if_diffusion/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.52500** on MLU590 and **0.54375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model marvel_what_if_diffusion
```
