# Wan-Move 14B on Ascend 910B

[Wan-Move](https://huggingface.co/Ruihang/Wan-Move-14B-480P) follows point tracks in the first frame. This example uses the [moving mug](../../../models/wan_move_14b/) to generate 81 frames at 640 × 368 and 16 fps.

```bash
tianyi/platforms/Ascend_910B/wan_move_14b/run.sh \
  --image /workspace/tianyi/models/wan_move_14b/moving-mug.png \
  --track /workspace/tianyi/models/wan_move_14b/moving-mug-tracks.npy \
  --visibility /workspace/tianyi/models/wan_move_14b/moving-mug-visible.npy \
  --prompt 'A mug slides to the right.' --output /outputs/wan_move.mp4
tianyi/platforms/Ascend_910B/wan_move_14b/run.sh --evaluate --work-dir /outputs/movebench
```

The [MoveBench](https://huggingface.co/datasets/Ruihang/MoveBench) evaluation downloads 15 clips and writes `psnr.json`. Mean PSNR was **15.874069 dB** on 910B and **15.831322 dB** on A100.
