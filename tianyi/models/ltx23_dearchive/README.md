# LTX-2.3 DeArchive

M001502 uses the DeArchive adapter with the LTX-2.3 22B dev checkpoint on one A100. The scored graph applies the target adapter twice at strength 1 and samples 50 Euler steps at CFG 4. It uses a tiled GPU VAE with 256-pixel tiles and 64-pixel overlap. The input is a directory of 17 ordered 576 × 320 RGB PNG frames at 24 fps. [Publisher's model](https://huggingface.co/oumoumad/ltx-2.3-dearchive-lora) · [Sampling graph](../ltx_restoration.json)

Example input · [archive-frames](archive-frames/)

```sh
bash tianyi/models/ltx23_dearchive/run.sh --frames /workspace/tianyi/models/ltx23_dearchive/archive-frames --output /outputs/restored.mp4
python3 evaluation/davis_video_restoration/evaluate.py --model ltx23_dearchive
```

Five paired DAVIS clips with synthetic blur, contrast, grayscale and low-resolution degradation scored **17.870193 dB** RGB PSNR and **0.371835** SSIM. [Evaluation](../../../evaluation/davis_video_restoration)
