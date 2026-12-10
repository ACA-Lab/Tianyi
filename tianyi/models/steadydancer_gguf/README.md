# SteadyDancer Q6_K

Animate a reference image from a pose clip on one A100. The launcher downloads the pinned GGUF and Wan components from Hugging Face and serves the WanVideoWrapper workflow through ComfyUI.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [full-person.jpg](full-person.jpg) · [dancer-pose.mp4](dancer-pose.mp4)

```bash
GPU_ID=0 bash tianyi/models/steadydancer_gguf/run.sh --requests /workspace/tianyi/models/steadydancer_gguf/sample-request.jsonl
```

Each JSON line supplies `image`, `pose`, `prompt`, `frames`, `seed`, and `output`. The workflow uses the supplied pose for both conditioning branches.

```bash
GPU_ID=0 python3 -m evaluation.steadydancer_xdance.evaluate
```

[Released GGUF](https://huggingface.co/MCG-NJU/SteadyDancer-GGUF) · [X-Dance evaluation](../../../evaluation/steadydancer_xdance/)
