# StereoPilot on MetaX C500

StereoPilot generates the right-eye view for a left-camera video. It uses the same weights as the A100 runner. The BF16 parallel-stereo preset generates 81 frames at 832 × 480 and 16 fps with 30 UniPC steps and guidance scale 5. [StereoPilot checkpoint](https://huggingface.co/KlingTeam/StereoPilot/tree/f589e22a5e75d9dc0ece1c2d431881f0fec14994) · [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated card's render node. Put the input clip at `outputs/left.mp4`. The first run downloads the checkpoint and author code.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/stereopilot/run.sh \
  --video /outputs/left.mp4 --prompt "A forward-facing dashcam view" \
  --seed 42 --output /outputs/right.mp4
```

## Evaluation

```sh
python3 -m evaluation.stereopilot_vkitti2.evaluate_MUXIC500
```

The archived C500 run scored **0.2183182399** SIoU on 15 Virtual KITTI 2 clips. [Evaluation guide](../../../../evaluation/stereopilot_vkitti2/README.md)
