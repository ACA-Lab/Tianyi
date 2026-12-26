# SCAIL Preview Q4_K_M

SCAIL Preview animates a reference image using a driving pose video. This
adapter uses the [Wan 2.1 14B GGUF checkpoint][weights] and the LightX2V
distillation LoRA. It generates 33 frames at 480 × 832 and 16 FPS with eight
DPM++ SDE steps. ComfyUI applies the shape-compatible LoRA tensors.

The runner downloads the pinned weights from Hugging Face.

Example inputs · [sample-request.jsonl](../../../models/scail_preview_q4_k_m/sample-request.jsonl) · [full-person.jpg](../../../models/scail_preview_q4_k_m/full-person.jpg) · [dancer-pose.mp4](../../../models/scail_preview_q4_k_m/dancer-pose.mp4)

```bash
tianyi/platforms/MLU_590/scail_preview_q4_k_m/run.sh \
  --requests /workspace/tianyi/models/scail_preview_q4_k_m/sample-request.jsonl
```

The evaluation downloads 15 pinned [X-Dance pairs][dataset] and scores their
clips with the VBench-I2V DINO subject metric. It writes `scores.json` beside
the generated videos under `outputs/scail_preview_q4_k_m/`.

```bash
python3 evaluation/scail_preview_xdance/evaluate_MLU590.py --model scail_preview_q4_k_m
```

[weights]: https://huggingface.co/vantagewithai/SCAIL-Preview-GGUF
[dataset]: https://huggingface.co/datasets/MCG-NJU/X-Dance
