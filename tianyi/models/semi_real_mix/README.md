# SemiRealMix

Generate a single image on an A100.

```sh
bash tianyi/models/semi_real_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/semi_real_mix/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/robotjung/SemiRealMix/tree/d968b1ded834616c12db0b857a4c359e72d7a9bc) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model semi_real_mix
```

The archived results give 78/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.7125**. [GenEval protocol](../../../evaluation/geneval/README.md)
