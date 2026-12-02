# Dark Victorian Artstyle

Generate a single image on an A100.

```sh
bash tianyi/models/dark_victorian_artstyle/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dark_victorian_artstyle/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/proxima/darkvictorian_artstyle/tree/fd76bfd89bf0d063915f7d12548376139570bff2) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model dark_victorian_artstyle
```

The archived results give 74/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
