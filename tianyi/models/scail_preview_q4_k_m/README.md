# SCAIL-Preview Q4_K_M

The archived A100 run generated 15 portrait clips at 480 × 832, 33 frames and 16 FPS. It used eight DPM++ SDE steps, seed 42 plus the fixture position, and five previous-frame slots. The runner downloads the [Q4_K_M checkpoint](https://huggingface.co/vantagewithai/SCAIL-Preview-GGUF), Wan 2.1 components and the LightX2V distillation LoRA. ComfyUI applies the shape-compatible LoRA tensors, as in the archived run.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [full-person.jpg](full-person.jpg) · [dancer-pose.mp4](dancer-pose.mp4)

```bash
tianyi/models/scail_preview_q4_k_m/run.sh --requests /workspace/tianyi/models/scail_preview_q4_k_m/sample-request.jsonl
```

```bash
scripts/run_a100.sh a100-cu117-vbench-cpu python -m evaluation.scail_preview_xdance.evaluate --prepare-only
scripts/run_a100.sh a100-cu117-vbench python -m evaluation.scail_preview_xdance.evaluate
```

The evaluator downloads the 15 pinned [X-Dance reference and pose pairs](https://huggingface.co/datasets/MCG-NJU/X-Dance). The archived **0.9261085495104393** is the mean VBench-I2V DINO subject consistency score. It measures reference appearance and consistency between generated frames.
