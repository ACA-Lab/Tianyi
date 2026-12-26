# LTX 2.3 VR-Outpaint IC-LoRA

This adapter adds the [VR-Outpaint LoRA][lora] to LTX 2.3 Distilled 1.1.
The text-to-video workflow generates a 768 × 512 clip with 97 frames at
24 FPS and an audio track. It uses LoRA strength 1 and eight Euler
ancestral CFG++ steps. The runner downloads the pinned weights from Hugging Face.

```bash
tianyi/platforms/MLU_590/ltx23_vr_outpaint/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/video.mp4
```

The 15-prompt VBench evaluation covers text-to-video generation. The
workflow starts from an empty video latent and takes no panorama input.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_vr_outpaint
```

[lora]: https://huggingface.co/Muapi/vr-outpaint-ic-lora-ltx2.3-equirectangular-outpaint-lora
