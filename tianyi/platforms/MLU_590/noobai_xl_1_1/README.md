# NoobAI XL 1.1 on MLU590

[NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1/tree/814a274af2b8097c0828819d561ec74c7d0c6cea)
is an SDXL model for anime illustrations. The launcher downloads the
[Diffusers components](../../../models/noobai_xl_1_1/config.json) from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/noobai_xl_1_1/run.sh \
    --prompt 'a hilltop observatory under a starry sky' \
    --seed 42 --output /outputs/observatory.png
```

The model runs on MLU590 with Euler a, 30 steps, guidance 6 and an
832 × 1216 canvas. The CPU supplies the initial and per-step noise.
The VAE decodes in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model noobai_xl_1_1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 and an empty negative prompt.

Both launchers use the same sampling settings. The MLU590 detector scored
the A100 images at 0.65625 and the MLU590 images at 0.6625, a relative
difference of 0.95%.
