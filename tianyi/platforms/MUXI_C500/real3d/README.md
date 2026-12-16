# Real3D on MetaX C500

[Real3D](https://github.com/hwjiang1510/Real3D) reconstructs a colored mesh
from one image. The [shared inference code](../../../models/real3d/infer.py)
uses the input alpha channel to center the foreground on a gray square.
It extracts a surface from a 128³ grid with CPU marching cubes.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the allocated render node and place a foreground
image at `outputs/input.png`. The runner downloads the
[checkpoint](https://huggingface.co/hwjiang/Real3D) and DINO configuration
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/real3d/run.sh \
  --image /outputs/input.png --seed 42 --output /outputs/real3d.obj
```

## Evaluation

The [GSO evaluation](../../../../evaluation/real3d_gso/README.md) compares
three reconstructed meshes with registered scans. Mean Chamfer-L1 was
0.051094 on C500 and 0.051148 on A100 with the same surface sampler.

```sh
python3 -m evaluation.real3d_gso.evaluate_MUXIC500 --model real3d
```
