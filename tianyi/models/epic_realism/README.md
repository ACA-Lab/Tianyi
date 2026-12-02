# epiCRealism

Generate a single image on an A100.

```sh
bash tianyi/models/epic_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/epic_realism/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/emilianJR/epiCRealism/tree/6522cf856b8c8e14638a0aaa7bd89b1b098aed17) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model epic_realism
```

The archived results give 79/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
