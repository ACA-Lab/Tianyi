# InstantX Qwen-Image ControlNet Union

Generate from a caption and control image with [InstantX ControlNet Union](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union/tree/b13036f066d6dee7c20513e263d3d673055e9de8) and [Qwen-Image](https://modelscope.cn/models/Qwen/Qwen-Image). The launcher uses BF16 and sequential CPU offload.

Example input · [canny.png](canny.png)

```bash
bash tianyi/models/instantx_qwen_controlnet_union/run.sh --image /workspace/tianyi/models/instantx_qwen_controlnet_union/canny.png \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/union.png
```

```bash
python3 evaluation/coco_control/evaluate.py --model instantx_qwen_controlnet_union
```

The archived single-A100 run used 512 × 512 outputs, 20 steps, true CFG 4 and ControlNet scale 0.9. The benchmark takes indices 0, 10, …, 90 from the frozen COCO val2014 person-caption subset. It extracts Canny maps at thresholds 100 and 200, with nearest-neighbor resizing for inference. Mean edge F1 at two-pixel tolerance was **0.6645344792**. The score measures edge adherence on these ten selected images.
