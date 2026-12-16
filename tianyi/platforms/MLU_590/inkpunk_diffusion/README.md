# Inkpunk Diffusion on MLU590

Inkpunk Diffusion is a Stable Diffusion fine-tune for ink-style illustrations.
The MLU runs the text encoder, UNet and VAE in FP16. The
[A100 settings](../../../models/inkpunk_diffusion/config.json) specify
20 PNDM steps and guidance 7.5. The CPU uses Philox to approximate
the initial CUDA noise for each seed.

## Inference

Run from the repository root. The first run downloads the
[weights](https://huggingface.co/Envvi/Inkpunk-Diffusion/tree/b491aaca6d312daf751e76dbf2b3eedf8cb91c7b) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/inkpunk_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/inkpunk_diffusion/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model inkpunk_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.
MLU590 scored **0.59375** and A100 scored **0.5875**.
