# Photo Restore on MLU590

This FLUX.1 Kontext LoRA repairs old photos and restores color from a
description of the scene. It takes the full RGB photo as input. For
very large photos the VAE computes attention in blocks of 512 query
rows, keeping the full set of keys and values.

## Inference

The first run downloads the
[BF16 base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
and [Photo Restore weights](https://huggingface.co/prithivMLmods/Photo-Restore-i2i/tree/27c4224579da0c3e522511a5808bd895b61ff7d3).
Run from the repository root with the [A100 settings](../../../models/photo_restore_kontext/config.json)
of 20 steps, guidance 3.5 and 512 × 512 output.

Example input · [bench-blurred.png](../../../models/photo_restore_kontext/bench-blurred.png)

```bash
bash tianyi/platforms/MLU_590/photo_restore_kontext/run.sh \
  --image /workspace/tianyi/models/photo_restore_kontext/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/photo_restore_kontext/restored.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model photo_restore_kontext
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) uses the same 50
[restoration instructions](../../../models/photo_restore_kontext/imgedit_instructions.json)
as the generator. The mean was **2.19/5 (0.438)** on MLU590 and
**2.09/5 (0.418)** on A100. The two devices use their own random
generators with seeds 42–91.
