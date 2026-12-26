# ControlNet v1.1 MLSD on MLU590

[MLSD ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_mlsd) guides Stable Diffusion 1.5 with straight lines. A line map can preserve the edges of walls, windows and furniture while the prompt changes the room's appearance.

## Inference

Save a line map with white lines on a black background as `outputs/lines.png`. Run from the repository root. The first run downloads the weights.

```bash
bash tianyi/platforms/MLU_590/controlnet_sd15_mlsd_coco25/run.sh \
    --image /outputs/lines.png --prompt "a sunlit room with oak floors" \
    --seed 42 --output /outputs/room.png
```

The model uses 20 UniPC steps, CFG 7 and 512 × 512 output. The MLU sampler follows CUDA's initial noise layout for the same seed.

## Evaluation

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_mlsd_coco25
```

The evaluator downloads 25 COCO val2014 images and extracts their line maps with [MLSD](https://huggingface.co/lllyasviel/Annotators). It generates one image per caption, detects the lines again and reports mean F1 with a two-pixel tolerance in `outputs/controlnet_sd15_mlsd_coco25/coco-control-mlu590/result.json`.
