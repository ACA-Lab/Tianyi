# StreamVGGT on Ascend 910B

[StreamVGGT](https://huggingface.co/lch01/StreamVGGT) estimates depth in input order. Pass all views in one call to keep the stream intact.

```bash
bash tianyi/platforms/Ascend_910B/streamvggt/run.sh --images /workspace/tianyi/models/streamvggt/kitchen-{00,08}.jpg --output /outputs/depth.npz
python3 -m evaluation.eth3d_stream_depth.evaluate_ascend910b --model streamvggt
```

The [ETH3D](https://huggingface.co/datasets/Uniiii/eth3d_v2) benchmark streams all 15 views and aligns depth scale separately for each scene.
