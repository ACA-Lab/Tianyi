# SamDoesArt v3

Generate a single image on an A100.

```sh
bash tianyi/models/samdoesart_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/samdoesart_v3/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Sandro-Halpo/SamDoesArt-V3/tree/e8829d4fbb6857a53962fc0082e6924a20beef0e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model samdoesart_v3
```

The archived results give 41/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.35625**. [GenEval protocol](../../../evaluation/geneval/README.md)
