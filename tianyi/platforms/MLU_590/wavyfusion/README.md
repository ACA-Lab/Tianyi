# WavyFusion on MLU590

[WavyFusion](https://huggingface.co/wavymulder/wavyfusion/tree/32abe8d6dd1f6eede50f76cbd9487037edbd7c08)
is a Stable Diffusion model for stylized images. Keep the hyphen in
the trigger phrase `wa-vy style` so the prompt refers to the fine-tune.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/wavyfusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/wavyfusion/run.sh \
    --prompt 'wa-vy style, a glass greenhouse filled with tropical plants' \
    --seed 42 --output /outputs/greenhouse.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model wavyfusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
