# HassanBlend 1.5.1.2 on MLU590

[HassanBlend 1.5.1.2](https://huggingface.co/hassanblend/HassanBlend1.5.1.2) is a Stable Diffusion checkpoint for photorealistic images. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/hassanblend_1_5_1_2/config.json) with A100. It generates 512 × 512 images with 25 PNDM steps and guidance 7.5. Both runners use the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) from the author’s text-to-image example.

## Inference

Run from the repository root. The first launch downloads the checkpoint and VAE from Hugging Face. To match the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/hassanblend_1_5_1_2/run.sh \
    --prompt 'a mountain village in early spring' --seed 42 \
    --output /outputs/hassanblend_1_5_1_2/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.69375** on MLU590 and **0.69375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model hassanblend_1_5_1_2
```
