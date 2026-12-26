# InstantX Qwen-Image ControlNet Union on MetaX C500

[ControlNet Union](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union/tree/b13036f066d6dee7c20513e263d3d673055e9de8)
guides [Qwen-Image](https://modelscope.cn/models/Qwen/Qwen-Image) with a
control image. In the Canny benchmark, the edges guide the layout and
the caption describes the scene.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and select the render node assigned to your card. The first run downloads
ControlNet from Hugging Face and the base model from ModelScope.

Provide a Canny map with white edges on a black background. The
[A100 pipeline](../../../models/instantx_qwen_controlnet_union/infer.py)
resizes it to 512 × 512 using nearest-neighbor interpolation. Both platforms
use BF16 with sequential CPU offload, 20 steps, true CFG 4 and a ControlNet
scale of 0.9.

Example input · [canny.png](../../../models/instantx_qwen_controlnet_union/canny.png)

```sh
bash tianyi/platforms/MUXI_C500/instantx_qwen_controlnet_union/run.sh \
  --image /workspace/tianyi/models/instantx_qwen_controlnet_union/canny.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/union.png
```

## Evaluation

The [COCO Canny benchmark](../../../../evaluation/coco_control/README.md#instantx-qwen-image-controlnet-union)
measures how closely the generated edges match ten control maps.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model instantx_qwen_controlnet_union
```
