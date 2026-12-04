# SteadyDancer Q6_K

Animate a reference image from a pose clip on one A100. The launcher downloads the pinned GGUF and Wan components from Hugging Face and serves the WanVideoWrapper workflow through ComfyUI.

```bash
GPU_ID=0 bash tianyi/models/steadydancer_gguf/run.sh --requests /outputs/requests.jsonl
```

Each JSON line supplies `image`, `pose`, `prompt`, `frames`, `seed`, and `output`. The workflow uses the supplied pose for both conditioning branches.

```bash
GPU_ID=0 python3 -m evaluation.steadydancer_xdance.evaluate
```

[Released GGUF](https://huggingface.co/MCG-NJU/SteadyDancer-GGUF) · [X-Dance evaluation](../../../evaluation/steadydancer_xdance/)
