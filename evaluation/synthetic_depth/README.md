# Synthetic depth evaluation

The benchmark renders 15 scenes from [scene geometry](scenes.json) and [RGB colors](rgb_colors.json). For SDXL ZoeDepth ControlNet, [ZoeDepth N](https://huggingface.co/lllyasviel/Annotators/blob/main/ZoeD_M12_N.pt) converts each scene to a depth map. Both platforms use the same captions and seeds 1775 through 1789.

Run one command from the repository root. Use a separate output directory for each platform when comparing results.

## A100

```bash
python3 -m evaluation.synthetic_depth.evaluate --model sdxl_zoe_depth_controlnet --output-dir outputs/zoe-a100
```

## MetaX C500

```bash
python3 -m evaluation.synthetic_depth.evaluate_MUXIC500
```

The C500 run writes to `outputs/sdxl_zoe_depth_controlnet/synthetic_depth15` by default. Use `--output-dir` to change it.

## Reading the score

[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) estimates depth in each generated image. The evaluator computes the Spearman correlation with the conditioning map over foreground pixels in each scene. The mean of the 15 correlations is `primary_mean` in `metric_summary.json`. Higher values indicate closer agreement.

The reference run scored 0.246808 on A100 and 0.241068 on C500.
