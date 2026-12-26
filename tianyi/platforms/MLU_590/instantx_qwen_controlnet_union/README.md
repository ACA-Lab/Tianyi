# InstantX Qwen-Image ControlNet Union on MLU590

InstantX ControlNet Union conditions Qwen-Image on a caption and a control
image. This launcher uses BF16 and loads each layer onto the MLU for its
forward pass. It downloads ControlNet from Hugging Face and the pinned
Qwen-Image files from ModelScope.
[ControlNet checkpoint](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union/tree/b13036f066d6dee7c20513e263d3d673055e9de8)

## Inference

Example input · [canny.png](../../../models/instantx_qwen_controlnet_union/canny.png)

```sh
bash tianyi/platforms/MLU_590/instantx_qwen_controlnet_union/run.sh \
  --image /workspace/tianyi/models/instantx_qwen_controlnet_union/canny.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/union.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate_MLU590.py --model instantx_qwen_controlnet_union
```

The ten COCO val2014 cases use 512 × 512 output, 20 steps, true CFG 4, and
ControlNet scale 0.9. The benchmark reports mean edge F1 at two-pixel tolerance.
[COCO conditioning evaluation](../../../../evaluation/coco_control/README.md)
