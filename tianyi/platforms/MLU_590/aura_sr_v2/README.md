# AuraSR v2 on MLU590

AuraSR v2 enlarges an RGB image by 4×, blending overlapping tiles. The MLU590 launcher uses the author's FP32 inference module and downloads the [same checkpoint as A100](https://huggingface.co/fal/AuraSR-v2/tree/ff452185a7c8b51206dd62c21c292e7baad5c3a3).

Example input · [bench-128.png](../../../models/aura_sr_v2/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/aura_sr_v2/run.sh \
  --image /workspace/tianyi/models/aura_sr_v2/bench-128.png --seed 42 \
  --output /outputs/aura_sr.png
```

```sh
python3 evaluation/portrait_sr/evaluate_MLU590.py --model aura_sr_v2
```

The evaluator downloads 96 Wikimedia Commons portraits, downsamples each from 512 × 512 to 128 × 128 and scores the restored images with full-frame RGB PSNR. See [the evaluation protocol](../../../../evaluation/portrait_sr/README.md).
