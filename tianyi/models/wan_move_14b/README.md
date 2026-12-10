# Wan-Move 14B

Generate a video from a first frame, point trajectories, visibility arrays and a prompt. The single-A100 entry uses BF16, model offload, and 40 UniPC steps at 640 × 368. The 81-frame output runs at 16 fps. Track coordinates refer to pixels in the input image. [Model card](https://huggingface.co/Ruihang/Wan-Move-14B-480P)

Example inputs · [moving-mug.png](moving-mug.png) · [moving-mug-tracks.npy](moving-mug-tracks.npy) · [moving-mug-visible.npy](moving-mug-visible.npy)

```bash
GPU_ID=0 tianyi/models/wan_move_14b/run.sh \
  --image /workspace/tianyi/models/wan_move_14b/moving-mug.png --track /workspace/tianyi/models/wan_move_14b/moving-mug-tracks.npy \
  --visibility /workspace/tianyi/models/wan_move_14b/moving-mug-visible.npy --prompt 'A mug slides to the right.' \
  --output /outputs/wan_move.mp4
```
