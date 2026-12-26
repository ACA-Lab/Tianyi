# FLUX.1 Schnell–Dev merged on MLU590

[FLUX.1 Schnell–Dev merged](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged/tree/10a47dc71831f3583e663f9c160713445347012e) is a text-to-image checkpoint that combines the two FLUX.1 variants. A100 and MLU590 run the same eight-step first pass at 1024 × 1024 with FlowMatch Euler, guidance 3.5 and a seeded CPU generator. The launcher downloads the merged transformer from Hugging Face and the FLUX.1-dev encoders and VAE from ModelScope. The VAE decodes in FP32.

## Inference

```sh
tianyi/platforms/MLU_590/flux_schnell_dev_merged/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_schnell_dev_merged
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. MLU590 scored **0.97500** (80/80 single-object and 19/20 two-object prompts). The same detector scored the A100 images at **0.95000**.
