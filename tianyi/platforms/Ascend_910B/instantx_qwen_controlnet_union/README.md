# InstantX Qwen ControlNet Union on Ascend 910B

Save a Canny edge map as `outputs/edges.png`. The runner downloads [Qwen-Image](https://modelscope.cn/models/Qwen/Qwen-Image) and the [Union ControlNet](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union).

```bash
bash tianyi/platforms/Ascend_910B/instantx_qwen_controlnet_union/run.sh --image /outputs/edges.png --prompt 'A stone bridge over a stream.' --output /outputs/bridge.png
```

Measure edge F1 on 10 [COCO validation images](https://cocodataset.org/#download) with a two-pixel tolerance.

```bash
python3 -m evaluation.coco_control.evaluate_ascend910b --model instantx_qwen_controlnet_union
```
