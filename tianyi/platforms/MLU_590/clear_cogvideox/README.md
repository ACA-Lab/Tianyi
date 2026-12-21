# CLEAR CogVideoX-2B on MLU590

[CLEAR](https://github.com/silent-commit/CLEAR/tree/3cd19a2cfbc76bc7b066f6132b688327da10007e/CLEAR-CogVideoX)
removes burned-in subtitles without a text mask. It uses [CogVideoX-2B](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) and
the author's [LoRA](https://huggingface.co/charlesw09/CLEAR-mask-free-video-subtitle-removal-CogvideoX/tree/95f38e7d6014fe1e64c1dd7f57c0fc2d0bebee3a) to restore a 49-frame, 720 × 480 video clip in 50
CogVideoX DPM steps. The runner downloads both pinned checkpoints from Hugging Face.

## Inference

Save a 49-frame, 24 fps clip as `outputs/subtitles.mp4`. The command writes the cleaned video to `outputs/clean.mp4` and the decoded frames to `outputs/clean/`.

```sh
bash tianyi/platforms/MLU_590/clear_cogvideox/run.sh \
  --video /outputs/subtitles.mp4 --output /outputs/clean.mp4 --seed 42
```

## Evaluation

The [DAVIS evaluation](../../../../evaluation/davis_subtitle_removal/README.md) adds subtitles to 15 validation clips. It uses seeds 42–56 and measures PSNR and SSIM in the subtitle region and across the full frame.

```sh
python3 evaluation/davis_subtitle_removal/evaluate_MLU590.py --model clear_cogvideox
```

The evaluator saves `metrics.json` and `frames.jsonl` in `outputs/clear_cogvideox/davis-subtitle-removal-mlu590/`. Mean subtitle PSNR for the output videos was 11.458508 dB on MLU590 and 11.306767 dB on A100.
