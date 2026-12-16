# Stable Diffusion 3.5 Medium on MLU590

[Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/b940f670f0eda2d07fbb75229e779da1ad11eb80) generates images from text. The [A100 configuration](../../../models/stable_diffusion_3_5_medium/config.json) uses 40 FlowMatch Euler steps, guidance 4.5 and a maximum sequence length of 512.

## Inference

Accept the model terms on Hugging Face and sign in before the first download. Run from the repository root with the shared MLU590 image and [cached A100 tables](../chronoedit_14b/README.md#inference).

One MLU holds the BF16 pipeline. Joint attention processes eight heads at a time. The VAE decoder rounds the group mean and inverse standard deviation to BF16 before applying the FP32 scale and bias.

```sh
bash tianyi/platforms/MLU_590/stable_diffusion_3_5_medium/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_3_5_medium/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images at 1024 × 1024 with seeds 42–141. The CPU detector scored **0.89375** on MLU590 images and **0.91875** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_3_5_medium
```
