# SDXL ZoeDepth ControlNet on MLU590

[ZoeDepth ControlNet](https://huggingface.co/diffusers/controlnet-zoe-depth-sdxl-1.0) guides SDXL with a depth map. The caption describes the scene, and the map sets its layout. The [A100 configuration](../../../models/diffusers_zoe_depth_sdxl/config.json) uses 50 DPM-Solver Multistep steps, guidance 7.5 and control strength 0.55 at 768 × 576.

## Inference

The launcher downloads SDXL, ControlNet and the FP16 VAE from Hugging Face. For a new shared cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with the same `HF_HOME` to reproduce the initial noise.

Example input · [room-depth-control.png](../../../models/diffusers_zoe_depth_sdxl/room-depth-control.png)

```sh
bash tianyi/platforms/MLU_590/diffusers_zoe_depth_sdxl/run.sh \
  --image /workspace/tianyi/models/diffusers_zoe_depth_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/cyclist.png
```

## Evaluation

```sh
python3 evaluation/coco_person_control/evaluate_MLU590.py --model diffusers_zoe_depth_sdxl
```

The evaluator downloads 100 COCO validation images and captions and builds depth maps with ZoeDepth NK on the CPU. SDXL and CLIP run on the MLU. The score is the mean CLIP cosine similarity between each caption and its generated image.

The archived mean was **0.258832** on MLU590 and **0.257685** on A100. Both runs kept all 100 cases, including the same 22 images for which ZoeDepth returned a black map. CPU and CUDA preprocessing produced different PNGs for the other 78 cases.
