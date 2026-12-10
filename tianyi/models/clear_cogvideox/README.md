# CLEAR CogVideoX-2b

M000341 removes burned-in subtitles with a rank-64 LoRA and a learned conditioning projection. The input is one 49-frame clip, processed at 720 × 480. CLEAR samples the VAE posterior and runs 50 DPM-Solver++ steps. It writes the decoder PNGs alongside the 24 fps output MP4. [CLEAR](https://github.com/silent-commit/CLEAR/tree/3cd19a2cfbc76bc7b066f6132b688327da10007e/CLEAR-CogVideoX) · [Checkpoint](https://huggingface.co/charlesw09/CLEAR-mask-free-video-subtitle-removal-CogvideoX)

Example input · [road-with-subtitles.mp4](road-with-subtitles.mp4)

```sh
bash tianyi/models/clear_cogvideox/run.sh --video /workspace/tianyi/models/clear_cogvideox/road-with-subtitles.mp4 --output /outputs/clean.mp4
python3 evaluation/davis_subtitle_removal/evaluate.py --model clear_cogvideox
```

The subtitle region of the output MP4 scored **11.306767 dB** mean PSNR on 15 DAVIS clips with synthetic captions. The subtitled input scored 9.437679 dB in the same regions. The run used one A100. [Evaluation](../../../evaluation/davis_subtitle_removal)
