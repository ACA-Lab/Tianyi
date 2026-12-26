# lllyasviel/sd-controlnet-mlsd

The MLSD detector extracts line segments. The SD 1.5 pipeline conditions on the extracted map and original COCO caption with 20 UniPC steps, CFG 7, 512 × 512 output and CUDA noise seeded from the subset index. [ControlNet weights](https://huggingface.co/lllyasviel/sd-controlnet-mlsd/tree/456fc1af4dc8f7d5fa6c949c5040d3828a24e3ad) · [Annotator weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Example input · [room-lines.png](room-lines.png)

```sh
bash tianyi/models/sd_controlnet_mlsd_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_mlsd_coco25/room-lines.png \
  --prompt 'A sunlit room with a sofa below a window.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model sd_controlnet_mlsd_coco25
```

Run `M001183-mlsd25-20261128` evaluated 25 images on one A100. The evaluator applies the same detector to each generated image, thresholds grayscale intensities above 128, then compares the two maps with a two-pixel elliptical tolerance. The mean edge F1 was **0.4184342436**. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
