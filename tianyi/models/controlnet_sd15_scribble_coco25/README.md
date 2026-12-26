# lllyasviel/control_v11p_sd15_scribble

The HED detector uses its scribble mode for both the source and generated images. The SD 1.5 pipeline conditions on the extracted map and original COCO caption with 20 UniPC steps, CFG 7, 512 × 512 output and CUDA noise seeded from the subset index. [ControlNet weights](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble/tree/3564ec7b87dd706d5fc760d21c9e90bb160d1e9f) · [Annotator weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Example input · [sailboat.png](sailboat.png)

```sh
bash tianyi/models/controlnet_sd15_scribble_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_scribble_coco25/sailboat.png \
  --prompt 'A blue sailboat on a calm sea.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_scribble_coco25
```

Run `M001175-scribble25-20261128` evaluated 25 images on one A100. The evaluator applies the same detector to each generated image, thresholds grayscale intensities above 128, then compares the two maps with a two-pixel elliptical tolerance. The mean edge F1 was **0.6254203280**. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
