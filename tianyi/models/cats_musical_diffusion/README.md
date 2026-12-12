# Cats Musical Diffusion

[Cats Musical Diffusion](https://huggingface.co/dallinmackay/Cats-Musical-diffusion/tree/90d20ad3c7697c8181644e057843a25ea9dcf513)
is a Stable Diffusion 1.5 fine-tune trained on stills from the 2019 musical.
Start the prompt with `ctsmscl` to request that style.

## Inference

Run from the repository root. The launcher fetches the published Diffusers
weights and bundled VAE from Hugging Face. The [configuration](config.json)
uses FP16, 512 × 512 output and a CUDA generator. It follows the author's
example with 45 Euler steps and guidance 5.0.

```sh
bash tianyi/models/cats_musical_diffusion/run.sh \
    --prompt 'ctsmscl, a theatre performer in a blue coat' \
    --seed 42 --output /outputs/cats_musical_diffusion/performer.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model cats_musical_diffusion
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector used for the cross-platform
comparison accepted 76/80 single-object images and 6/20 two-object images.
The mean of the two accuracies is **0.625**.
