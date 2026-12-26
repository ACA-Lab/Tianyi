# ControlNet 1.1 SD 1.5 Depth

M001168 runs Stable Diffusion 1.5 with a dedicated ControlNet, the EMA checkpoint and CLIP text encoder. The A100 run used FP16, UniPC, 20 steps, CFG 7 and seeds from the frozen COCO validation subset. [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth/tree/539f99181d33db39cf1af2e517cd8056785f0a87)

Depth Anything V2 Large predicts relative depth on each original photo. Percentile-clipped 512 × 512 grayscale conditions guide generation. The scorer resizes the original, unquantized source and output depth maps directly to 128 × 128, then averages their per-image Spearman correlations. This evaluates relative depth agreement without ground-truth distances. The estimator weights are licensed CC BY-NC 4.0. [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/tree/7581137eff8d4e94f6e796d3baea0e9fa79b22d2)

Example input · [room-depth-control.png](room-depth-control.png)

```sh
bash tianyi/models/controlnet_sd15_depth_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_depth_coco25/room-depth-control.png \
  --prompt 'A sunlit room with oak floors.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_depth_coco25
```

Archived COCO val25 mean Spearman rho of DAv2 relative-depth maps (depth-condition consistency proxy) was **0.9231357155** over 25 images in `M001168-depth-coco-val2014-25-20261128`.
