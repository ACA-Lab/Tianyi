# Baka Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/baka_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/baka_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 25 steps, guidance scale 7.5, DDIMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/Hosioka/Baka-Diffusion/tree/9fa76a562407d69b833795ae55c53feb940eb2ff) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model baka_diffusion
```

The archived results give 77/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.70625**. [GenEval protocol](../../../evaluation/geneval/README.md)
