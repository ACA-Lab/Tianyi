# DreamCube on MLU590

[DreamCube](https://github.com/Yukun-Huang/DreamCube) takes a front RGB image, radial depth in meters and six prompts. It produces RGB and Z-depth for all six faces of a cube. The launcher downloads the author's [sanity-testing checkpoint](https://huggingface.co/KevinHuang/DreamCube/tree/c322e6db838567ac2fc6586d25c7fd381e7f1885).

## Inference

Write one prompt per line in front, right, back, left, up, down order. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example inputs · [room-rgb.jpg](../../../models/dreamcube/room-rgb.jpg) · [room-radial.exr](../../../models/dreamcube/room-radial.exr) · [room-prompts.txt](../../../models/dreamcube/room-prompts.txt)

```sh
bash tianyi/platforms/MLU_590/dreamcube/run.sh \
  --front /workspace/tianyi/models/dreamcube/room-rgb.jpg \
  --depth /workspace/tianyi/models/dreamcube/room-radial.exr \
  --prompts /workspace/tianyi/models/dreamcube/room-prompts.txt \
  --output /outputs/cubemap.npz
```

The [shared sampler](../../../models/dreamcube/infer.py) uses 512-pixel faces, 50 DDIM steps, guidance 7.5 and depth scale 0.6. Seed 42 fixes the initial diffusion noise. The VAE samples independently, so repeated runs can differ.

## Evaluation

```sh
python3 evaluation/holo360d_depth/evaluate_MLU590.py --model dreamcube
```

The [Holo360D evaluation](../../../../evaluation/holo360d_depth/README.md) downloads three panoramas from `Indoor_001` and scores the five unseen faces per panorama. Mean radial-depth AbsRel was **3.296099** on MLU590 and **3.291430** on A100 for this scene.
