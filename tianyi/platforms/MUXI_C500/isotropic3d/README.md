# Isotropic3D on MetaX C500

[Isotropic3D](https://github.com/pkunliu/Isotropic3D) optimizes a 3D scene from a
single image and renders a 120-view turntable. The runner downloads the
[diffusion checkpoint](https://huggingface.co/pkunliu/Isotropic3D) and
[OpenCLIP encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K)
from Hugging Face.

## Inference

Build the image on a C500 host with `mx-official:20261029-env51`. It provides
the MACA builds of tiny-cuda-nn and nerfacc.

```sh
docker build -f dockerfiles/Dockerfile_isotropic3d_MUXIC500 -t tianyi:isotropic3d-muxic500 dockerfiles
```

For diffusion noise, reuse the [A100 lookup table](../pyramid_flow_sd3/README.md#inference).
Place `a100-trig.npz` in `outputs/` and set `MUXI_RENDER_DEVICE` to the assigned
render node. Run from the repository root with your image at `example.png`.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/isotropic3d/run.sh --image /workspace/example.png --seed 42
```

The default 10,000-step run writes `outputs/isotropic3d/turntable.mp4` and
prints the checkpoint path.

## Evaluation

The [GSO evaluation](../../../../evaluation/isotropic3d_gso/README.md#metax-c500)
uses the same 1,000-step schedule as the A100 evaluation.

```sh
python3 -m evaluation.isotropic3d_gso.evaluate_MUXIC500
```
