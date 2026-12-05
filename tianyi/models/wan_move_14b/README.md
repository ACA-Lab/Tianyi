# Wan-Move 14B

Generate a video from a first frame, point trajectories, visibility arrays and a prompt. The single-A100 entry uses BF16, model offload, and 40 UniPC steps at 640 × 368. The 81-frame output runs at 16 fps. Track coordinates refer to pixels in the input image. [Model card](https://huggingface.co/Ruihang/Wan-Move-14B-480P)

```bash
GPU_ID=0 tianyi/models/wan_move_14b/run.sh \
  --image /outputs/reference.jpg --track /outputs/tracks.npy \
  --visibility /outputs/visibility.npy --prompt 'A boat crosses the water.' \
  --output /outputs/wan_move.mp4
```
