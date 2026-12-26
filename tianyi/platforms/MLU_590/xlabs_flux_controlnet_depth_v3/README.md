# XLabs FLUX ControlNet Depth v3

This ControlNet guides FLUX.1-dev with a depth map estimated from an RGB
reference. MiDaS estimates depth in FP32 on CPU. The native XLabs sampler
runs in BF16 on MLU590 at 512 × 512, with 12 steps, guidance 4, true
guidance 3 and control weight 0.8. The launcher downloads the pinned
weights and depth estimator on first use.
[ControlNet weights](https://huggingface.co/XLabs-AI/flux-controlnet-depth-v3/tree/d946476a271141641dd66159711a91c154317c70) ·
[MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_depth_v3/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_controlnet_depth_v3/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_depth_v3/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

The GenEval entry uses the same 100 prompts and COCO references as the
A100 run. [Reference photos and coordinates](../../../../evaluation/geneval/coco_val2014.jsonl)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_controlnet_depth_v3
```
