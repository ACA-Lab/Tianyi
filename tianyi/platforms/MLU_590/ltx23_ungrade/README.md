# LTX-2.3 Ungrade on MLU590

The [Ungrade adapter][model] removes warm color casts from video. The ComfyUI
graph runs LTX-2.3 22B with 50 Euler steps and CFG 4. It samples on MLU590
and runs the VAE on the CPU. Use one folder of 17 ordered 576 × 320 PNG guides
for a 24 fps clip.

## Inference

Example input · [warm-frames](../../../models/ltx23_ungrade/warm-frames/)

```bash
bash tianyi/platforms/MLU_590/ltx23_ungrade/run.sh \
  --frames /workspace/tianyi/models/ltx23_ungrade/warm-frames \
  --output /outputs/restored.mp4
```

## Evaluation

The evaluator downloads the DAVIS validation set and measures RGB PSNR and SSIM
on five clips with a synthetic warm grade.

```bash
python3 evaluation/davis_video_restoration/evaluate_MLU590.py --model ltx23_ungrade
```

[model]: https://huggingface.co/oumoumad/LTX-2.3-22b-IC-LoRA-Ungrade/tree/db19e1909fda6b60766cb88a5f7b7f377b5a9b57
