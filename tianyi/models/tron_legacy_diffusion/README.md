# Tron Legacy Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/tron_legacy_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tron_legacy_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/dallinmackay/Tron-Legacy-diffusion/tree/bd23ff9056fdda0615ed8346632353a2b0282699) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model tron_legacy_diffusion
```

The archived results give 76/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.6**. [GenEval protocol](../../../evaluation/geneval/README.md)
