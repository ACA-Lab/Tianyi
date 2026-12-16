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

## MetaX C500

Set `MUXI_RENDER_DEVICE` to one allocated render node and use the
[LongVie2 image and launcher](../../tianyi/platforms/MUXI_C500/longvie2/README.md).
The evaluator downloads the same MOVi-A scenes and
[Video Depth Anything Small](https://huggingface.co/depth-anything/Video-Depth-Anything-Small),
then prepares the depth and trajectory controls. It runs 20 steps per scene
with seeds 42–56, CFG 5 and shift 5.

```sh
python3 -m evaluation.movi_longvie2.evaluate_MUXIC500
```

The CPU scorer averages RGB SSIM and PSNR over 81 frames per scene, then
weights the 15 scenes equally. Use `--score-only` to rescore the saved clips
in `outputs/longvie2_muxic500/movi_a/`.
