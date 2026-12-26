# LumiPic HDR on MLU590

LumiPic converts a standard photo to scene-linear HDR. It uses the
[step-1750 LoRA](https://huggingface.co/oumoumad/LumiPic/tree/d4156159367c56f067e69da71e5ffcdbfe2e1a47)
with [FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d).
Both platforms use BF16, 25 steps and guidance 3.0.

## Inference

The first run downloads both checkpoints. Keep the instruction as written.

Example input · [castle.jpg](../../../models/lumipic_hdr/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/lumipic_hdr/run.sh \
  --image /workspace/tianyi/models/lumipic_hdr/castle.jpg \
  --prompt 'Enhance the colors and preserve the highlights.' \
  --seed 42 --output /outputs/lumipic_hdr/photo.png
```

The [author's decoder](https://github.com/oumad/LumiPic/tree/e5f2083940dd7f3d10ec2442890f9e28c5be3a9d)
writes the HDR image to `photo.exr` and a Reinhard-tonemapped preview to
`photo.png` in the same directory.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model lumipic_hdr
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scores the 50 PNG
previews under the adjust rubric using seeds 42–91. The mean was **1.55/5
(0.310)** on MLU590 and **1.62/5 (0.324)** on A100.
