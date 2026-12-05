# JiT-B FD-SIM

[Model card](https://huggingface.co/shy0423/JiT-B-FD-SIM-bs1024) · [FD-Loss](https://github.com/Jiawei-Yang/FD-Loss)

Generate 256×256 images with one Euler step on one A100.

```bash
tianyi/models/jit_b_fd_sim/run.sh --class-labels 0 10 --seed 42
```

The launcher uses the shared A100 CUDA 12.4 image and downloads the evaluated
checkpoint from Hugging Face. The checkpoint currently returns HTTP 401 without authentication. Set `HF_TOKEN` if you have access, or place the evaluated
checkpoint under the repository and pass `--checkpoint /workspace/path/to/checkpoint.pth`.

[ImageNet100 evaluation](../../../evaluation/imagenet100/)
