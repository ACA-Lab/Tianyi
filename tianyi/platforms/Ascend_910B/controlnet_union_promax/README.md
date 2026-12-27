# ControlNet Union SDXL ProMax on Ascend 910B

Save a depth map as `outputs/depth.jpg`. The runner downloads [ProMax](https://huggingface.co/brad-twinkl/controlnet-union-sdxl-1.0-promax) and [SDXL Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and generates four images.

```bash
bash tianyi/platforms/Ascend_910B/controlnet_union_promax/run.sh --image /outputs/depth.jpg --prompt "A diver above a reef" --output /outputs/reef
```

Measure pixel RMSE with [DPT-Large](https://huggingface.co/Intel/dpt-large) on the first 50 [MultiGen](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth_eval) validation maps.

```bash
python3 -m evaluation.multigen_depth.evaluate_ascend910b
```
