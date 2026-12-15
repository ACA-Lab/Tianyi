# MultiGen depth evaluation

The [MultiGen-20M depth validation split](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth_eval) supplies 50 prompts and depth maps in validation order. Each prompt produces four images in one batch. The generator starts at seed 42 and advances across batches.

[ControlNet Union ProMax on C500](../../tianyi/platforms/MUXI_C500/controlnet_union_promax/README.md) uses the same [inputs](fixture.json) and [scorer](_score.py) as A100. The scorer runs [DPT-Large](https://huggingface.co/Intel/dpt-large) in FP32, computes the pixel RMSE for each grayscale depth prediction and averages all 200 values. Lower scores indicate closer agreement with the input depth maps.

## MetaX C500

```sh
python3 -m evaluation.multigen_depth.evaluate_MUXIC500
```

The default output directory is `outputs/controlnet_union_promax_muxic500/`. It contains the input maps, generated images, predicted depths and `score.json` with per-row and overall RMSE.
