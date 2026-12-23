# AmbientMix

AmbientMix is an anime illustration checkpoint based on Stable Diffusion 1.5. The author’s high-resolution preset starts at 512 × 768 with DPM++ 2M Karras, 20 steps, CFG 7 and CLIP skip 2. It enlarges the image 2.5× with 4x-UltraSharp and refines it for 10 steps at 0.5 denoise. [Model and recommended settings](https://huggingface.co/OedoSoldier/ambientmix/tree/5d9b3c9b7e015133f37666e9ab516be16a3b3681)

## Inference

The first run downloads the checkpoint, VAE, negative embeddings and upscaler from Hugging Face.

```sh
bash tianyi/models/ambientmix/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) scores the refined images for the first 100 prompts with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model ambientmix
```
