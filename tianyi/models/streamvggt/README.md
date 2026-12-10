# StreamVGGT

Estimate depth from an ordered RGB stream on one A100 with BF16 autocast. Each frame contributes to the state used for later views. The NPZ preserves the sequence dimension in the predicted depth tensor. [Checkpoint](https://huggingface.co/lch01/StreamVGGT/tree/f9ba55b1955bc4f34337c51142158a9aa2862c7f) · [Author source and license](https://github.com/wzzheng/StreamVGGT/tree/05682bcb05683c4c71522e9cb618fc8ca349063c)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/streamvggt/run.sh --images /workspace/tianyi/models/streamvggt/kitchen-00.jpg /workspace/tianyi/models/streamvggt/kitchen-08.jpg --output /outputs/depth.npz
python3 evaluation/eth3d_stream_depth/evaluate.py --model streamvggt
```

The historical run streamed all 15 ETH3D views in one call. The scorer aligned scales separately for the five scenes and obtained mean per-image AbsRel **0.10474820733070374**. [Evaluation](../../../evaluation/eth3d_stream_depth/README.md)
