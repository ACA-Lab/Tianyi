# ControlNet 1.1 SD 1.5 Canny

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_v11p_sd15_canny
```

The model receives the reference Canny map and original COCO caption. It generates a 512 × 512 image using the SD 1.5 EMA-only checkpoint, FP16, 20 UniPC steps, CFG 7 and CUDA noise seeded with 42 plus the original subset index. [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_canny/tree/115a470d547982438f70198e353a921996e2e819)

Run `M001169-canny25-20261128` evaluated 25 images on one A100. Its mean two-pixel-tolerant Canny edge F1 was **0.7310567554**. The metric measures spatial agreement with the conditioning edges. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
