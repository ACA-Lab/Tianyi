# SCAIL-Preview Q4_K_M on MetaX C500

SCAIL-Preview animates a reference image using a pose video. The workflow
samples with eight DPM++ SDE steps and produces 33 frames at 480 × 832 and
16 fps. ComfyUI applies the shape-compatible tensors from the LightX2V
LoRA.

Run from the repository root with the shared C500 image and an allocated
render node.

Example inputs · [sample-request.jsonl](../../../models/scail_preview_q4_k_m/sample-request.jsonl) · [full-person.jpg](../../../models/scail_preview_q4_k_m/full-person.jpg) · [dancer-pose.mp4](../../../models/scail_preview_q4_k_m/dancer-pose.mp4)

```sh
tianyi/platforms/MUXI_C500/scail_preview_q4_k_m/run.sh \
  --requests /workspace/tianyi/models/scail_preview_q4_k_m/sample-request.jsonl
```

The launcher downloads the pinned checkpoint, Wan 2.1 components, and LoRA
on first use. [Model weights](https://huggingface.co/vantagewithai/SCAIL-Preview-GGUF/tree/f94f521f007df8701f7f2d5e53f3fa424050b764)

```sh
python3 -m evaluation.scail_preview_xdance.evaluate_MUXIC500
```

The evaluator downloads 15 frozen reference and pose pairs from X-Dance,
generates one clip per pair, and scores DINO subject consistency on CPU.
[Evaluation](../../../../evaluation/scail_preview_xdance/README.md)
