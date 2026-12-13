# Gf_style2

[Gf_style2](https://huggingface.co/xiaolxl/Gf_style2/tree/0ba97a9f34fd7eac063e6075dd7579fbf7a19620)
is a Stable Diffusion model for illustrations inspired by traditional Chinese
costumes and game characters. The checkpoint includes its own VAE.

## Inference

Run from the repository root with the A100 CUDA 12.4 Python 3.10 image.

```bash
bash tianyi/models/gf_style2/run.sh \
    --prompt 'a scholar beside a lotus pond' --seed 42 --output /outputs/scholar.png
```

The [configuration](config.json) uses 30 DPM++ SDE Karras steps at 768 × 768,
guidance 5 and the negative prompt from the model card. CLIP takes the first
75 tokens of the negative prompt. The VAE decodes in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate.py --model gf_style2
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The portrait example's subject tags are omitted so that
each prompt specifies which objects to draw.
