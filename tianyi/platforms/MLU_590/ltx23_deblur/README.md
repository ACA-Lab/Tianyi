# LTX-2.3 IC-LoRA Deblur on MLU590

[LTX-2.3 IC-LoRA Deblur](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Deblur/tree/a71618270729530aa7968d232965bdbc99fb6577) restores spatially defocused video using the blurred clip as a guide. The shared ComfyUI graph runs 50 Euler steps with CFG 4 and a tiled BF16 VAE decode. The runner downloads the pinned base, text encoder and LoRAs from Hugging Face. Accept the model terms and export `HF_TOKEN` before downloading.

## Inference

Example input · [blurred-frames](../../../models/ltx23_deblur/blurred-frames/)

```bash
tianyi/platforms/MLU_590/ltx23_deblur/run.sh \
  --guides /workspace/tianyi/models/ltx23_deblur/blurred-frames --seed 1106 \
  --prompt 'Remove spatial defocus while preserving the shot and motion.' \
  --output /outputs/deblurred.mp4
```

## Evaluation

```bash
python3 evaluation/bbb_deblur/evaluate_MLU590.py --model ltx23_deblur
```

The evaluator downloads *Big Buck Bunny* from the Blender Foundation, applies synthetic spatial defocus to five excerpts and reports RGB PSNR and SSIM. Across the five clips, MLU590 scored 28.665 dB PSNR and 0.8660 SSIM. A100 scored 28.653 dB and 0.8651 on the same frames. The blurred guides scored 29.065 dB and 0.8877. Temporal and content drift affected the frame comparisons in clips 1 and 3.
