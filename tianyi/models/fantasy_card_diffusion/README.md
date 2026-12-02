# Fantasy Card Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/fantasy_card_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fantasy_card_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/volrath50/fantasy-card-diffusion/tree/a55f183e9ac8dfefb6b98b4ea4d0c5e2ca04ed17) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model fantasy_card_diffusion
```

The archived results give 76/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.75**. [GenEval protocol](../../../evaluation/geneval/README.md)
