# NoobAI XL 1.1 on MLU590

[NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1/tree/814a274af2b8097c0828819d561ec74c7d0c6cea)
is an SDXL model for anime illustrations. The launcher downloads the
[Diffusers components](config.json) from Hugging Face.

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

The A100 comparison used the [Euler a configuration](config.json) above.
The default A100 launcher uses an older 512 × 512 preset. With both sets of
images scored on the same MLU590, GenEval averaged 0.65625 on A100 images
and 0.6625 on MLU590 images (0.95% relative difference).
