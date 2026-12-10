# LTX-2.3 Uncompress

M001500 uses the Uncompress adapter with the LTX-2.3 22B dev checkpoint on one A100. The scored graph applies the target adapter twice at strength 1 and samples 50 Euler steps at CFG 4. Its tiled video VAE uses a 2 × 2 grid with overlap 6. The input is a directory of 17 ordered 576 × 320 RGB PNG frames at 24 fps. [Publisher's model](https://huggingface.co/oumoumad/LTX-2.3-22b-IC-LoRA-Uncompress) · [Sampling graph](../ltx_restoration.json)

Example input · [compressed-frames](compressed-frames/)

```sh
bash tianyi/models/ltx23_uncompress/run.sh --frames /workspace/tianyi/models/ltx23_uncompress/compressed-frames --output /outputs/restored.mp4
python3 evaluation/davis_video_restoration/evaluate.py --model ltx23_uncompress
```

Five paired DAVIS clips degraded with H.264 CRF 44 scored **0.358763** LPIPS-Alex, **21.869237 dB** RGB PSNR and **0.609431** SSIM. [Evaluation](../../../evaluation/davis_video_restoration)
