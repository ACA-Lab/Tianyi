# IMAGDressing-v1

Example inputs · [avatar.png](avatar.png) · [example-shirt.png](example-shirt.png)

The example uses an illustrated person and a synthetic shirt.

```sh
tianyi/models/imagdressing/run.sh --image /workspace/tianyi/models/imagdressing/avatar.png /workspace/tianyi/models/imagdressing/example-shirt.png --output /outputs/dressed.png
python3 -m evaluation.viton_hd_edit.evaluate --model imagdressing
```

IMAGDressing derives an upper-body mask from the person image using human parsing and OpenPose, then runs its ControlNet inpainting pipeline at 512 × 640. The model uses the author's fixed prompt, 50 DDIM steps and guidance 5.0. The VITON-HD Judge receives the two source images, the edited result and the garment replacement instruction.

Run `M000651-edit-04` used one A100 and scored **2.91/5 (0.582)** over 50 unpaired VITON-HD examples. [Author code](https://github.com/muzishen/IMAGDressing/tree/2e8a2bdc1ef46a6c07e6e30f71d70d85d10558d2) · [Weights](https://huggingface.co/feishen29/IMAGDressing/tree/9f961daadf6ae13fbba5893e14d81acdf8d66627) · [VITON-HD data](../../../evaluation/viton_hd_edit/README.md)
