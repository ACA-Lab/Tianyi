# StreamVGGT on MLU590

StreamVGGT reconstructs depth from ordered RGB views using causal attention.
The launcher uses the author's checkpoint with BF16 autocast and writes depth
maps to an NPZ file. The sinusoidal position tables retain the author's FP64
calculation on the CPU. [Checkpoint](https://huggingface.co/lch01/StreamVGGT/tree/f9ba55b1955bc4f34337c51142158a9aa2862c7f) · [Author source](https://github.com/wzzheng/StreamVGGT/tree/05682bcb05683c4c71522e9cb618fc8ca349063c)

## Inference

Supply the views in sequence order.

Example inputs · [kitchen-00.jpg](../../../models/streamvggt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/streamvggt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/streamvggt/run.sh \
  --images /workspace/tianyi/models/streamvggt/kitchen-00.jpg \
           /workspace/tianyi/models/streamvggt/kitchen-08.jpg \
  --output /outputs/depth.npz
```

## Evaluation

```sh
python3 evaluation/eth3d_stream_depth/evaluate_MLU590.py --model streamvggt
```

The evaluator downloads the 15 ETH3D views, processes them in one ordered
sequence and scores the depth with one scale per scene.
[Evaluation](../../../../evaluation/eth3d_stream_depth/README.md)
