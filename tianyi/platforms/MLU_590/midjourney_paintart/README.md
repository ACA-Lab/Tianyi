# Midjourney v4 PaintArt on MLU590

[Midjourney v4 PaintArt](https://huggingface.co/ShadoWxShinigamI/Midjourney-v4-PaintArt/tree/a10c891136a5a489d2fb3e5f40a30225940dc0cf)
generates painted illustrations from text. The author recommends starting
the prompt with `mdjrny-pntrt illustration style` and describing the setting.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/midjourney_paintart/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/midjourney_paintart/run.sh \
    --prompt 'mdjrny-pntrt illustration style a sailboat at sunset, calm sea, pink clouds' \
    --seed 42 --output /outputs/sailboat.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model midjourney_paintart
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
