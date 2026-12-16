# FLUX-Krea-BLAZE

[MintLab's FLUX-Krea-BLAZE](https://huggingface.co/MintLab/FLUX-Krea-BLAZE) is a text-to-image model. Its eight-step [ComfyUI workflow](workflow.json) runs four UniPC steps at 960 × 544, doubles the image with Lanczos and finishes at 1920 × 1088. Both stages use guidance 2.

## Inference

The first run downloads the transformer and text encoders from Hugging Face and the VAE from ModelScope. [config.json](config.json) lists the revisions.

```sh
bash tianyi/models/flux_krea_blaze/run.sh \
    --prompt 'A red bicycle beside a canal' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

The first 100 [GenEval](../../../evaluation/geneval/README.md) prompts scored **0.91875** on A100.

```sh
python3 evaluation/geneval/evaluate.py --model flux_krea_blaze
```
