# DateMix

DateMix is a merged Stable Diffusion 1.5 checkpoint for illustration.
Both platforms load the checkpoint's CLIP encoder, U-Net and VAE. The
shared settings use 512 × 512 images, FP16, 50 DDIM steps, guidance 7,
the penultimate CLIP layer and a seeded CPU generator.
[Model release](https://huggingface.co/Hemlok/DateMix/tree/99635b6d35ce4c7f502bd6964cbdc0b142cac33a) · [Generation settings](config.json)

```bash
bash tianyi/models/datemix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/datemix/bench.png
```

Run all 100 GenEval prompts from the repository root. Using the shared
scorer, the A100 run scored **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model datemix
```
