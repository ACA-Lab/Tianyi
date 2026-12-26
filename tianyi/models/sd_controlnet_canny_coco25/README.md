# SD ControlNet Canny

The model receives the reference Canny map and original COCO caption. It generates a 512 × 512 image using the SD 1.5 EMA-only checkpoint, FP16, 20 UniPC steps, CFG 7 and CUDA noise seeded with 42 plus the original subset index. [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-canny/tree/7f2f69197050967007f6bbd23ab5e52f0384162a)

Example input · [canny.png](canny.png)

```sh
bash tianyi/models/sd_controlnet_canny_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_canny_coco25/canny.png \
  --prompt 'A wooden bench in a sunny park.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model sd_controlnet_canny_coco25
```

Run `M001180-canny25-20261128` evaluated 25 images on one A100. Its mean two-pixel-tolerant Canny edge F1 was **0.7278421000**. The metric measures spatial agreement with the conditioning edges. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
