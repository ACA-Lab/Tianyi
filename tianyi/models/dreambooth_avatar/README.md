# DreamBooth Avatar

Generate a single image on an A100.

```sh
bash tianyi/models/dreambooth_avatar/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreambooth_avatar/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/lambda/dreambooth-avatar/tree/b737195bb22fc810d54d0ea0c48069a071fe3ff5) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model dreambooth_avatar
```

The archived results give 78/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
