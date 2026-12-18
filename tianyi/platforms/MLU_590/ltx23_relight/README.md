# LTX-2.3 Relight on MLU590

[LTX-2.3 Relight](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Relight) changes the direction of sunlight in a video. A shaded ball in the upper-right corner shows the desired lighting direction. The [A100 workflow](../../../models/ltx23_relight/workflow.json) uses the distilled LoRA at 0.5 and Relight at 1. The transformer runs eight Euler ancestral CFG++ steps on MLU590 at CFG 1. The VAE runs on CPU.

## Inference

Place a 33-frame, 1280 × 704 guide clip at 24 fps in `outputs/with-ball.mp4`. The launcher mounts `outputs/` at `/outputs` and downloads the [pinned weights](../../../models/ltx23_relight/config.json) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/ltx23_relight/run.sh \
    --video /outputs/with-ball.mp4 --seed 50 \
    --prompt 'relight the video to match the light-direction ball. hard directional sunlight from the right' \
    --output /outputs/relit.mp4
```

## Evaluation

```sh
python3 evaluation/davis_relight/evaluate_MLU590.py --model ltx23_relight
```

The [DAVIS evaluation](../../../../evaluation/davis_relight) builds five guides and synthetic targets from the 2017 validation split. It uses seeds 42, 50, 58, 66 and 74. The CPU scorer averages frame scores within each clip, then averages the five clips.

| Platform | RGB PSNR (dB) | SSIM |
| --- | ---: | ---: |
| A100 | 17.387445 | 0.652745 |
| MLU590 | 17.529712 | 0.654141 |
