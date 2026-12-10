# Morphic Wan2.2 Frames-to-Video

Example inputs · [avatar.png](avatar.png) · [avatar-end.png](avatar-end.png)

```sh
GPU_ID=0,1,2,3 tianyi/models/morphic_frames_to_video/run.sh \
  --start /workspace/tianyi/models/morphic_frames_to_video/avatar.png --end /workspace/tianyi/models/morphic_frames_to_video/avatar-end.png --output /outputs/transition.mp4
```

The A100 route uses four GPUs with FSDP and Ulysses, loads the adapter on the high-noise expert, and generates 81 frames with 40 UniPC steps. [Model](https://huggingface.co/morphic/Wan2.2-frames-to-video) · [Author implementation](https://github.com/morphicfilms/frames-to-video)

```sh
GPU_ID=0,1,2,3 python3 evaluation/kubric_interpolation/evaluate.py
```

The archived mean interior-frame PSNR on the 15 frozen Kubric clips was **15.5869 dB**. The evaluator aligns 18 reference frames to the 81 generated frames by relative position and averages PSNR over the 16 interior frames per clip. [Dataset](https://huggingface.co/datasets/MotionCrafterevaluation/GeometryCrafter-benchmark)
