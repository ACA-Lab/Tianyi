# IMAGDressing-v1 on MetaX C500

[IMAGDressing](https://github.com/muzishen/IMAGDressing/tree/2e8a2bdc1ef46a6c07e6e30f71d70d85d10558d2)
uses human parsing and OpenPose to locate the upper body in a photo.
It then uses ControlNet to dress the person in the reference garment.
The pipeline generates 512 × 640 images with 50 DDIM steps, guidance 5
and image scale 1.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [avatar.png](../../../models/imagdressing/avatar.png) · [example-shirt.png](../../../models/imagdressing/example-shirt.png)

```sh
bash tianyi/platforms/MUXI_C500/imagdressing/run.sh \
  --image /workspace/tianyi/models/imagdressing/avatar.png \
          /workspace/tianyi/models/imagdressing/example-shirt.png \
  --seed 42 --output /outputs/dressed.png
```

The first run downloads [IMAGDressing](https://huggingface.co/feishen29/IMAGDressing),
[ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_inpaint)
and the [preprocessing weights](https://huggingface.co/yisol/IDM-VTON).

## Evaluation

The [VITON-HD evaluation](../../../../evaluation/viton_hd_edit/README.md)
uses 50 unpaired examples. The Judge sees the person, garment and generated
image in that order. C500 scored **0.588** and A100 scored **0.582**.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model imagdressing
```
