# StreamVGGT on MetaX C500

StreamVGGT estimates depth from an ordered sequence of RGB frames and carries state from one frame to the next. The C500 and A100 entry points use the same checkpoint and BF16 autocast. [Checkpoint](https://huggingface.co/lch01/StreamVGGT/tree/f9ba55b1955bc4f34337c51142158a9aa2862c7f) · [Author source](https://github.com/wzzheng/StreamVGGT/tree/05682bcb05683c4c71522e9cb618fc8ca349063c)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights. The output NPZ keeps depth maps in the order of `--images`.

Example inputs · [kitchen-00.jpg](../../../models/streamvggt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/streamvggt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/streamvggt/run.sh \
  --images /workspace/tianyi/models/streamvggt/kitchen-00.jpg \
           /workspace/tianyi/models/streamvggt/kitchen-08.jpg \
  --output /outputs/depth.npz
```

## Evaluation

```sh
python3 evaluation/eth3d_stream_depth/evaluate_MUXIC500.py --model streamvggt
```

The evaluation streams 15 public ETH3D frames in one call. It aligns depth scale separately for each scene and averages the per-image AbsRel. The mean was **0.105002** on C500 and **0.104748** on A100. [Evaluation](../../../../evaluation/eth3d_stream_depth)
