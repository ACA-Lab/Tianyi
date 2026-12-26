# Morphic Wan2.2 Frames-to-Video on MLU590

[Morphic](https://huggingface.co/morphic/Wan2.2-frames-to-video) generates a video between two input images. The first run downloads [Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) and loads the interpolation LoRA on its high-noise expert.

## Inference

The shared MLU590 image uses four cards with FSDP and Ulysses. The [A100 settings](../../../models/morphic_frames_to_video/config.json) produce 81 frames at 16 fps with 40 UniPC steps.

Example inputs · [avatar.png](../../../models/morphic_frames_to_video/avatar.png) · [avatar-end.png](../../../models/morphic_frames_to_video/avatar-end.png)

```sh
MLU_CARDS=0,1,2,3 bash tianyi/platforms/MLU_590/morphic_frames_to_video/run.sh \
  --start /workspace/tianyi/models/morphic_frames_to_video/avatar.png \
  --end /workspace/tianyi/models/morphic_frames_to_video/avatar-end.png \
  --output /outputs/transition.mp4
```

## Kubric interpolation

```sh
python3 evaluation/kubric_interpolation/evaluate_MLU590.py --model morphic_frames_to_video
```

The evaluator downloads 15 [Kubric clips](https://huggingface.co/datasets/MotionCrafterevaluation/GeometryCrafter-benchmark) and uses their endpoints with seeds 42–56. It matches frames by relative time and averages PSNR over the 16 interior frames of each clip. Results go to `outputs/morphic_frames_to_video/kubric15-mlu590/metrics.json`.
