# lllyasviel/control_v11p_sd15_lineart

The fine Lineart network extracts the white foreground. The original evaluation loads both fine and coarse annotator weights. The SD 1.5 pipeline conditions on the extracted map and original COCO caption with 20 UniPC steps, CFG 7, 512 × 512 output and CUDA noise seeded from the subset index. [ControlNet weights](https://huggingface.co/lllyasviel/control_v11p_sd15_lineart/tree/8a158f547e031c5b8fbca19ead09a74767ff4db0) · [Annotator weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Example input · [drawing.png](drawing.png)

```sh
bash tianyi/models/controlnet_sd15_lineart_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_lineart_coco25/drawing.png \
  --prompt 'A wooden bench in a park in autumn.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_lineart_coco25
```

Run `M001171-lineart25-20261128` evaluated 25 images on one A100. The evaluator applies the same detector to each generated image, thresholds grayscale intensities above 128, then compares the two maps with a two-pixel elliptical tolerance. The mean edge F1 was **0.6335206126**. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
