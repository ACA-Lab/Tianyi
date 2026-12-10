# UniAnimate-DiT

Animate a reference image from a pose sequence on one A100. The launcher uses the author's DiffSynth pipeline and downloads the pinned UniAnimate adapter and Wan 2.1 I2V components from Hugging Face.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [full-person.jpg](full-person.jpg) · [pose-jpg](pose-jpg/)

```bash
GPU_ID=0 bash tianyi/models/unianimate_dit/run.sh --requests /workspace/tianyi/models/unianimate_dit/sample-request.jsonl
```

Each request line supplies `image`, `pose`, `prompt`, `negative_prompt`, `seed`, and `output`. The pose directory contains `0000.jpg` through `0080.jpg`.

```bash
GPU_ID=0 python3 -m evaluation.unianimate_davis.evaluate
```

[Author implementation](https://github.com/ali-vilab/UniAnimate-DiT) · [DAVIS evaluation](../../../evaluation/unianimate_davis/)
