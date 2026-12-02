# Ligne Claire Anime Diffusion

Generate an image on one A100.

```bash
bash tianyi/models/ligne_claire_anime_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ligne_claire_anime_diffusion/bench.png
```

The archived run used the author's FP16 single-file checkpoint with a separate CLIP text encoder, 50 DDIM steps, guidance scale 7.5 and a CPU random generator. Outputs are 512 × 512. The SD 1.5 YAML, encoder and tokenizer are fetched from public revisions with the same file contents used in the run. [Checkpoint](https://huggingface.co/breakcore2/ligne_claire_anime_diffusion/tree/0e89c2e14030f1afdc77b208e35aaf4a597238d9) · [Component revisions and sampling settings](config.json)

Run all 100 GenEval prompts and score the images.

```bash
python3 evaluation/geneval/evaluate.py --model ligne_claire_anime_diffusion
```

The archived run passed 71 of 80 single-object prompts and 10 of 20 two-object prompts. The mean of the two category accuracies is **0.69375**. [GenEval protocol](../../../evaluation/geneval/README.md)
