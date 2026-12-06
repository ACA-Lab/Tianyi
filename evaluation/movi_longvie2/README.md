# LongVie2 on MOVi-A

```bash
python3 evaluation/movi_longvie2/evaluate.py
```

The evaluation uses 15 scenes drawn with seed 42 from the 120-row
[RigidFormer MOVi-A test split](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi).
Each source clip supplies the first image and the estimated depth. The dataset's
object poses and meshes supply the corresponding trajectory control. The paired
setup measures reconstruction of the source dynamics. Training overlap is unknown.

The archived one-A100 run used BF16, 20 steps, 81 frames, 640 × 352 and 16 fps.
The scorer computes RGB SSIM and PSNR against bicubic-resized reference frames and
averages per scene. The archived scores are **0.9201370998340377 SSIM** and
**24.75271571026897 dB PSNR**. Use `--score-only` to score existing clips.
