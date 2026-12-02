# El Risitas

Generate a single image on an A100.

```sh
bash tianyi/models/el_risitas/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/el_risitas/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Fictiverse/ElRisitas/tree/8f6cd5561f256004f016445e41199b6e7b57332c) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model el_risitas
```

The archived results give 73/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.55625**. [GenEval protocol](../../../evaluation/geneval/README.md)
