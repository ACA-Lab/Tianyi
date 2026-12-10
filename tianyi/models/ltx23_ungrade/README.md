# LTX-2.3 Ungrade

M001501 corrects warm color casts in video. The recorded ComfyUI graph connects the Ungrade adapter twice at strength 1 before sampling with LTX-2.3 22B dev. It uses 50 Euler steps, CFG 4, a CPU VAE and one A100. Supply 17 ordered 576 × 320 RGB PNG guides for a 24 fps clip. [Publisher's model](https://huggingface.co/oumoumad/LTX-2.3-22b-IC-LoRA-Ungrade) · [Sampling graph](../ltx_restoration.json)

Example input · [warm-frames](warm-frames/)

```sh
bash tianyi/models/ltx23_ungrade/run.sh --frames /workspace/tianyi/models/ltx23_ungrade/warm-frames --output /outputs/restored.mp4
python3 evaluation/davis_video_restoration/evaluate.py --model ltx23_ungrade
```

Paired correction of a synthetic orange grade scored **19.827410 dB** RGB PSNR and **0.722431** SSIM across five DAVIS clips. [Evaluation](../../../evaluation/davis_video_restoration)
