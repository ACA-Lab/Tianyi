# Stable Diffusion v1.4 on A100

Stable Diffusion v1.4 generates images from text using the original CompVis checkpoint.

## Inference

The first run downloads the [weights](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/blob/f0bb45b49990512c454cf2c5670b0952ef2f9c71/sd-v1-4.ckpt) from Hugging Face.
The text encoder, UNet and VAE run in FP16.

```sh
bash tianyi/models/sd_v1_4_original/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 on the A100. The [preset](config.json) generates 512 × 512
images with 50 PLMS steps and guidance 7.5.

```sh
python3 evaluation/geneval/evaluate.py --model sd_v1_4_original
```
