# Photorealistic Fuen v1 on MLU590

[Photorealistic Fuen v1](https://huggingface.co/claudfuen/photorealistic-fuen-v1/tree/24c8c97eec311b2cd5097b5be56e93dcc3a8f40a)
is a Stable Diffusion checkpoint for photographic scenes.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/photorealistic_fuen_v1/config.json) sets
512 × 512 output, 50 DDIM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/photorealistic_fuen_v1/run.sh \
    --prompt 'a photograph of a vineyard in the early morning mist' \
    --seed 42 --output /outputs/vineyard.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model photorealistic_fuen_v1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
