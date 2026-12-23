# HassanBlend 1.5.1.2

[HassanBlend 1.5.1.2](https://huggingface.co/hassanblend/HassanBlend1.5.1.2/tree/c03dc82fb1bda6becfeffbfbf70a6268a08169f4) is a Stable Diffusion checkpoint for photorealistic images. The [author’s example](https://huggingface.co/hassanblend/HassanBlend1.5.1.2/blob/c03dc82fb1bda6becfeffbfbf70a6268a08169f4/app.py) uses 25 PNDM steps, guidance 7.5 and 512 × 512 output. Both runners use the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) from the author’s text-to-image example.

## Inference

```bash
bash tianyi/models/hassanblend_1_5_1_2/run.sh --prompt 'a mountain village in early spring' --seed 42 --output /outputs/hassanblend_1_5_1_2/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.69375** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model hassanblend_1_5_1_2
```
