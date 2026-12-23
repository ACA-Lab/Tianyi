# TrinArt Characters 19.2M

TrinArt Characters 19.2M uses Stable Diffusion to generate anime character illustrations.

## Inference

The first run downloads the weights from Hugging Face.

```sh
bash tianyi/models/trinart_characters/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_characters/bench.png
```

The launcher loads the Diffusers components in FP16, including the bundled VAE. It uses 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b) · [Inference settings](config.json)

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model trinart_characters --full
```
