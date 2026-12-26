# MeinaMix V10 on MLU590

MeinaMix V10 is a Stable Diffusion 1.5 checkpoint for anime illustrations. It includes a VAE. The first run downloads the [checkpoint](https://huggingface.co/Meina/MeinaMix/tree/ff1db1369784ead73c86d91c7d2b2d66fc5e7361), CLIP and the SD 1.5 configuration from the revisions in the [A100 config](../../../models/meina_mix_v10/config.json).

## Inference

Run from the repository root. The FP16 pipeline generates a 512 × 512 image with 20 KDPM2 ancestral steps and guidance 7.5. The MLU adapter builds the scheduler tables on the CPU and uses FP32 for normalization and GELU intermediates.

```sh
bash tianyi/platforms/MLU_590/meina_mix_v10/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/meina_mix_v10/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector scores the single-object and two-object groups separately. Their mean accuracy was **0.675** on MLU590 and **0.66875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model meina_mix_v10
```
