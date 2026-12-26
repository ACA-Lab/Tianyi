# Wan-Move 14B on MLU590

[Wan-Move](https://huggingface.co/Ruihang/Wan-Move-14B-480P) animates an image from a prompt and point trajectories. It generates 81 frames at 640 × 368 and 16 fps with 40 UniPC steps. The BF16 transformer runs on one MLU590. Inactive modules move to host memory between stages.

## Inference

Put the first frame and both NumPy arrays in `outputs/`. Tracks use pixel coordinates in the original image. The visibility array marks which points are visible in each frame. Run from the repository root. The first run downloads the weights from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/wan_move_14b/run.sh \
  --image /outputs/reference.jpg --track /outputs/tracks.npy \
  --visibility /outputs/visibility.npy --prompt 'A boat crosses the water.' \
  --seed 42 --output /outputs/wan_move.mp4
```

## MoveBench

```bash
python3 evaluation/movebench_psnr/evaluate_MLU590.py --model wan_move_14b
```

The evaluator downloads the [English MoveBench archive](https://huggingface.co/datasets/Ruihang/MoveBench) and selects the same 15 single-track clips as the A100 run. It resizes each generated frame to 832 × 480, averages PSNR over 81 frame pairs per clip, then averages the 15 clip scores. Results go to `outputs/movebench15_mlu590/psnr.json`. Use `--score-only` to rescore existing videos.
