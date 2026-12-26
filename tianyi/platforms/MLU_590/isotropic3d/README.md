# Isotropic3D on MLU590

[Isotropic3D](https://github.com/pkunliu/Isotropic3D) fits a radiance field to one
image and renders a 120-view turntable. The launcher downloads the
[diffusion checkpoint](https://huggingface.co/pkunliu/Isotropic3D) and
[OpenCLIP encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K)
from Hugging Face.

## Inference

Build the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The sampler uses the shared A100 sine table.
If the cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an
A100 and copy `$HF_HOME/tianyi/a100-sincos` to the MLU host under the same cache path.

Example input · [mug.png](../../../models/isotropic3d/mug.png)

```sh
bash tianyi/platforms/MLU_590/isotropic3d/run.sh \
  --image /workspace/tianyi/models/isotropic3d/mug.png --seed 42
```

The default run takes 10,000 optimization steps on one MLU and writes
`outputs/isotropic3d/turntable.mp4`. The renderer tiles ray traversal and
uses a PyTorch hash grid in place of the CUDA kernels.

## Evaluation

```sh
python3 evaluation/isotropic3d_gso/evaluate_MLU590.py --model isotropic3d
```

The [GSO evaluation](../../../../evaluation/isotropic3d_gso/README.md) uses
1,000 steps and seed 42. It compares eight frames against two held-out
views of one object. The KID proxy measures the distance between image feature distributions.
