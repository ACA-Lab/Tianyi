# SCAIL-2 Q6_K

Animate a reference image from an RGB driving video. The workflow uses SAM 3.1 to track the subject and build the SCAIL-2 masks. The archived A100 run generated 33 frames at 512 × 896 and 16 FPS in six Euler steps. The runner downloads the [SCAIL-2 Q6_K checkpoint](https://huggingface.co/realrebelai/SCAIL-2_GGUF), SAM 3.1, the Wan 2.1 components and the LightX2V LoRA. ComfyUI applies the compatible LoRA tensors at strength 0.8.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [full-person.jpg](full-person.jpg) · [full-person-motion.mp4](full-person-motion.mp4)

```bash
tianyi/models/scail2_q6_k/run.sh --requests /workspace/tianyi/models/scail2_q6_k/sample-request.jsonl
```

```bash
scripts/run_a100.sh a100-cu117-vbench-cpu python -m evaluation.scail2_xdance.evaluate --prepare-only
scripts/run_a100.sh a100-cu117-vbench python -m evaluation.scail2_xdance.evaluate
```

The evaluator downloads 15 archived pairs from the pinned [X-Dance release](https://huggingface.co/datasets/MCG-NJU/X-Dance). The pairs come from five reference images and 12 driving videos. The archived **0.9085328490907947** is the mean VBench-I2V DINO subject consistency score, which measures reference appearance and consistency between generated frames.
