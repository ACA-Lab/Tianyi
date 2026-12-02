# HassanBlend 1.5.1.2

Generate a single image on an A100.

```sh
bash tianyi/models/hassanblend_1_5_1_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hassanblend_1_5_1_2/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/hassanblend/HassanBlend1.5.1.2/tree/c03dc82fb1bda6becfeffbfbf70a6268a08169f4) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model hassanblend_1_5_1_2
```

The archived results give 75/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.61875**. [GenEval protocol](../../../evaluation/geneval/README.md)
