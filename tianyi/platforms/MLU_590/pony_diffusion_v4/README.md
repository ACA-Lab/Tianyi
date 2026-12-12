# Pony Diffusion v4 on MLU590

[Pony Diffusion v4](https://huggingface.co/AstraliteHeart/pony-diffusion-v4/tree/4156bc09b1f63d583ece5869c1e9f66a6a1ec771)
uses Stable Diffusion 1.5 to draw ponies and other cartoon animals.
Describe the scene with comma-separated tags.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/pony_diffusion_v4/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/pony_diffusion_v4/run.sh \
    --prompt 'safe, pony, yellow raincoat, autumn forest, puddles, rain' \
    --seed 42 --output /outputs/forest.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pony_diffusion_v4
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
