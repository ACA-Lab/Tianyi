# FLUX Ghibli Art LoRA on MLU590

[Ghibli Art](https://huggingface.co/strangerzonehf/Flux-Ghibli-Art-LoRA/tree/630f917695e95761916fe3de995f79d80ead9994) adapts FLUX.1-dev for illustrated scenes. The [A100 settings](../../../models/strangerzone_flux_ghibli_art/config.json) use a 256-token T5 limit, 20 steps and guidance 3.5 at 512 × 512.

## Inference

Run from the repository root in the shared MLU590 image. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the LoRA from Hugging Face. The MLU runs each component in BF16. The host computes rotary frequencies in FP64 and prepares initial noise with the [shared A100 tables](../chronoedit_14b/README.md#inference).

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_ghibli_art/run.sh \
    --prompt 'a cottage beside a river' --seed 42 \
    --output /outputs/strangerzone_flux_ghibli_art/cottage.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU detector scored **0.8625** on MLU590 images and **0.8875** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_ghibli_art
```
