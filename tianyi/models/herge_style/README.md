# Hergé Style

Generate an image on one A100.

```sh
bash tianyi/models/herge_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/herge_style/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/sd-dreambooth-library/herge-style/tree/33888ec1b1cb44429533e2ce41a9c927c94dff20) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model herge_style
```

The archived detector scored 79/80 for single objects and 10/20 for two objects. The mean category accuracy is **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
