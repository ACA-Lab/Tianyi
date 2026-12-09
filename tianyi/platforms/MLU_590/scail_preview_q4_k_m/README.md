# SCAIL Preview Q4_K_M

SCAIL Preview animates a reference image using a driving pose video. This
adapter uses the [Wan 2.1 14B GGUF checkpoint][weights] and the LightX2V
distillation LoRA. It generates 33 frames at 480 × 832 and 16 FPS with eight
DPM++ SDE steps. ComfyUI applies the shape-compatible LoRA tensors.

Put a reference image and a rendered SCAIL pose video under `outputs/`.
The runner downloads the pinned weights from Hugging Face.

```bash
tianyi/platforms/MLU_590/scail_preview_q4_k_m/run.sh \
  --image /outputs/reference.png --control /outputs/pose.mp4 \
  --prompt "A person dances" --seed 42 --output /outputs/scail-preview.mp4
```

The evaluation downloads 15 pinned [X-Dance pairs][dataset] and scores their
clips with the VBench-I2V DINO subject metric. It writes `scores.json` beside
the generated videos under `outputs/scail_preview_q4_k_m/`.

```bash
python3 evaluation/scail_preview_xdance/evaluate_MLU590.py --model scail_preview_q4_k_m
```

[weights]: https://huggingface.co/vantagewithai/SCAIL-Preview-GGUF
[dataset]: https://huggingface.co/datasets/MCG-NJU/X-Dance
