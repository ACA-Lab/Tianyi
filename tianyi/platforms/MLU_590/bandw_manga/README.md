# BandW Manga on MLU590

[BandW Manga](https://huggingface.co/alvdansen/BandW-Manga/tree/df3165d7a502f90668540ab1188a36e013cd5d0f) is an SDXL LoRA for black-and-white manga illustrations. The [A100 example](../../../models/bandw_manga/config.json) loads `BW-000014.safetensors` at scale 1. It uses 20 Euler steps and guidance 5 at 768 × 768.

## Inference

Run from the repository root in the shared MLU590 image. The first run downloads [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the LoRA from Hugging Face. The FP16 pipeline uses the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise and each Euler noise draw.

```sh
bash tianyi/platforms/MLU_590/bandw_manga/run.sh \
    --prompt 'a narrow alley in the rain' --seed 42 --output /outputs/bandw_manga/alley.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU detector scored **0.7625** on MLU590 images and **0.7875** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model bandw_manga
```
