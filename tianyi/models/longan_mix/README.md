# LonganMix

Generate a single image on an A100.

```sh
bash tianyi/models/longan_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/longan_mix/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Hemlok/LonganMix/tree/c25a6485de91149a00f5f159618c8882056f5576) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model longan_mix
```

The archived results give 74/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.5625**. [GenEval protocol](../../../evaluation/geneval/README.md)
