# DreamShaper 8

Generate a single image on an A100.

```sh
bash tianyi/models/dreamshaper_8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_8/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DEISMultistepScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Lykon/dreamshaper-8/tree/a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model dreamshaper_8
```

The archived results give 80/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.775**. [GenEval protocol](../../../evaluation/geneval/README.md)
