# Cats Musical Diffusion on MLU590

[Cats Musical Diffusion](https://huggingface.co/dallinmackay/Cats-Musical-diffusion/tree/90d20ad3c7697c8181644e057843a25ea9dcf513)
is a Stable Diffusion 1.5 fine-tune trained on stills from the 2019 musical.
Start the prompt with `ctsmscl` to apply its style.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/cats_musical_diffusion/config.json) sets
512 × 512 output, 45 Euler steps and guidance 5.0. MLU590 uses Philox to generate
the initial noise from the same seed as the A100 run.

```bash
bash tianyi/platforms/MLU_590/cats_musical_diffusion/run.sh \
    --prompt 'ctsmscl, a theatre performer in a blue coat' \
    --seed 42 --output /outputs/performer.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model cats_musical_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The score averages the accuracy on 80 single-object
prompts and 20 two-object prompts, with equal weight for each group.
