# MidJourney PaperCut

Generate a single image on an A100.

```sh
bash tianyi/models/midjourney_papercut/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_papercut/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/ShadoWxShinigamI/MidJourney-PaperCut/tree/1cd36e9ffccedf8be2746e2f41d8fc7531280a7d) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model midjourney_papercut
```

The archived results give 68/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.5**. [GenEval protocol](../../../evaluation/geneval/README.md)
