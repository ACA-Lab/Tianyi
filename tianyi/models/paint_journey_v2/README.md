# Paint Journey v2

Paint Journey v2 is a Stable Diffusion text-to-image model. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/models/paint_journey_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/paint_journey_v2/bench.png
```

The launcher loads the Diffusers components in FP16, including the bundled VAE. It uses 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/FredZhang7/paint-journey-v2/tree/267c3810ed59b61cde4db4f9a6fac78faec159f6) · [Inference settings](config.json)

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model paint_journey_v2 --full
```
