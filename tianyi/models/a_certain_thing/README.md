# A Certain Thing

Generate a single image on an A100.

```sh
bash tianyi/models/a_certain_thing/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/a_certain_thing/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/JosephusCheung/ACertainThing/tree/f29dbc8b2737fa20287a7ded5c47973619b5c012) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model a_certain_thing
```

The archived results give 79/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
