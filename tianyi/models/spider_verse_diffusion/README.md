# Spider-Verse Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/spider_verse_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/spider_verse_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/spider-verse-diffusion/tree/c983e255871e529819475eae9d8458b26f31486d) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model spider_verse_diffusion
```

The archived results give 76/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.675**. [GenEval protocol](../../../evaluation/geneval/README.md)
