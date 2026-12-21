# ETH3D streaming depth

```sh
python3 evaluation/eth3d_stream_depth/evaluate.py --model streamvggt
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/eth3d_stream_depth/evaluate_MUXIC500.py --model streamvggt
```

The C500 scores are in `outputs/streamvggt/eth3d_stream_depth_muxic500/metrics.json`.

The recorded stream contains three frames per scene, ordered courtyard, electro, kicker, office and relief. Inference runs once across scene boundaries. For scoring, each group of three frames receives a common median depth scale. The primary metric is the mean of 15 per-image AbsRel values. Prediction coverage uses all finite reference pixels as its denominator. [Inputs and scale alignment](../eth3d_scene_depth/README.md)
