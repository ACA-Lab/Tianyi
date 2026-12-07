# CLEAR CogVideoX-2B on MLU590

[CLEAR](https://github.com/silent-commit/CLEAR/tree/3cd19a2cfbc76bc7b066f6132b688327da10007e/CLEAR-CogVideoX)
removes burned-in subtitles without a text mask. It uses CogVideoX-2B and
the author's LoRA to restore a 49-frame, 720 × 480 video clip in 50
CogVideoX DPM steps. The runner downloads both pinned checkpoints from Hugging Face.

Put a 49-frame, 24 fps clip in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MLU_590/clear_cogvideox/run.sh \
  --video /outputs/subtitles.mp4 --output /outputs/clean.mp4 --seed 42
```

The evaluation downloads DAVIS 2017, adds subtitles to 15 validation clips
and reports PSNR and SSIM for each subtitle region and the full frame.

```sh
python3 evaluation/davis_subtitle_removal/evaluate_MLU590.py --model clear_cogvideox
```
