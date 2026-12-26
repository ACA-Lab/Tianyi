# LTX-2.3 Chinese Drama Canny on MLU590

This [LTX-2.3 adapter](https://huggingface.co/SyFeee/ltx2.3-chinese-drama-iclora-canny/tree/0f5c2d7963d6b8a6a2d0969b91cc89c703964bb1) uses Canny edges to guide scene layout and motion. Provide 89 ordered 1280 × 544 PNGs. The launcher downloads the pinned checkpoint, text encoder and LoRAs, then generates at 25 fps with 20 Euler steps and guidance 4.

## Inference

Example input · [89 edge maps](../../../models/ltx23_chinese_drama_canny/guides/)

```bash
tianyi/platforms/MLU_590/ltx23_chinese_drama_canny/run.sh \
  --guides /workspace/tianyi/models/ltx23_chinese_drama_canny/guides \
  --prompt 'A man walks along a stone courtyard in natural light.' \
  --seed 42 --output /outputs/drama.mp4
```

## Evaluation

```bash
python3 evaluation/ltx_canny_alignment/evaluate_MLU590.py --model ltx23_chinese_drama_canny
```

The evaluation downloads the walking clip and measures how closely the generated edges follow the guide within two pixels.
