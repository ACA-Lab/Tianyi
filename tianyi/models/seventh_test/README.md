# 7th Test

[7th Test](https://huggingface.co/syaimu/7th_test/tree/8ad38905b6e2a7b9aea080ff04548ab96dd859dd)
is a Stable Diffusion checkpoint for anime illustrations.

## Inference

```bash
bash tianyi/models/seventh_test/run.sh \
    --prompt 'a mountain railway at sunset, anime landscape, warm colors' \
    --seed 42 --output /outputs/railway.png
```

The first run downloads the Diffusers weights from Hugging Face. The
[configuration](config.json) uses the author’s DPM++ 2M Karras settings
with 25 steps, guidance 7 and a weighted negative prompt. The CPU supplies
the initial noise for 512 × 512 images. A100 runs the text encoder and
UNet in FP16 and decodes the image in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate.py --model seventh_test
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. This configuration scored **0.76875** on A100, with
79/80 single-object and 11/20 two-object prompts correct.
