# DucHaiten AIart

Generate a single image on an A100.

```sh
bash tianyi/models/duchaiten_aiart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/duchaiten_aiart/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/DucHaiten/DucHaitenAIart/tree/6610784a2ca1a19fc06479ce13853e4a7a3f2687) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model duchaiten_aiart
```

The archived results give 78/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
