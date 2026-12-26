# Anything v4.5 on MLU590

[Anything v4.5](https://huggingface.co/ckpt/anything-v4.5/tree/68d1da2982aa16fd052a5d43be13e08c0efc32b5)
is a Stable Diffusion checkpoint for anime-style illustrations.
The runner loads its Diffusers weights and bundled VAE together.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/anything_v4_5/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/anything_v4_5/run.sh \
    --prompt 'a mountain village beside a lake, autumn leaves, anime landscape' \
    --seed 42 --output /outputs/village.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v4_5
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
