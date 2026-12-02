# Paint Journey v2

Generate a single image on an A100.

```sh
bash tianyi/models/paint_journey_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/paint_journey_v2/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/FredZhang7/paint-journey-v2/tree/267c3810ed59b61cde4db4f9a6fac78faec159f6) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model paint_journey_v2
```

The archived results give 79/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.61875**. [GenEval protocol](../../../evaluation/geneval/README.md)
