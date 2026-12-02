# lllyasviel/sd-controlnet-hed

```sh
python3 evaluation/coco_control/evaluate.py --model sd_controlnet_hed_coco25
```

The HED detector extracts the soft edges. The SD 1.5 pipeline conditions on the extracted map and original COCO caption with 20 UniPC steps, CFG 7, 512 × 512 output and CUDA noise seeded from the subset index. [ControlNet weights](https://huggingface.co/lllyasviel/sd-controlnet-hed/tree/04473d9334ab44908daa66107bbfb6f710aa056d) · [Annotator weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Run `M001182-hed25-20261128` evaluated 25 images on one A100. The evaluator applies the same detector to each generated image, thresholds grayscale intensities above 128, then compares the two maps with a two-pixel elliptical tolerance. The mean edge F1 was **0.7802244570**. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
