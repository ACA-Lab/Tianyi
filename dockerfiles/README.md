# NVIDIA A100

The A100 image includes Python 3.8, PyTorch 2.4.1, CUDA 12.4, Diffusers 0.30.3 and Transformers 4.46.3.

```bash
docker pull ghcr.io/aca-lab/tianyi:a100-cu124
docker run --rm --gpus all ghcr.io/aca-lab/tianyi:a100-cu124 \
  python3 -c 'import torch; print(torch.cuda.get_device_name(0), torch.version.cuda)'
```

To build locally from the repository root:

```bash
docker build -f dockerfiles/Dockerfile_a100_cu124 -t tianyi:a100-cu124 dockerfiles/
```

[Model index](../docs/a100/models.csv) · [Recorded runtime versions](../docs/a100/runtime-profiles.csv)
