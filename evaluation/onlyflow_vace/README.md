# OnlyFlow on VACE

The evaluation uses the ten grayscale video-to-video cases from the official VACE real-source index. It feeds the original English prompts, first-frame references, and RAFT motion conditions to OnlyFlow. Seeds are 42–51.

```bash
GPU_ID=0 python3 -m evaluation.onlyflow_vace.evaluate
```

The scorer compares flow directions on pixels with motion magnitudes above one pixel in both clips. It uses lossless generated frames, averages the valid frame-pair scores within each clip, and weights the ten clips equally. The archived run scored **0.323505** across 374 comparable frame pairs. This measures motion agreement on this subset. Training overlap is unknown.

[VACE Benchmark](https://huggingface.co/datasets/ali-vilab/VACE-Benchmark) · [OnlyFlow weights](https://huggingface.co/obvious-research/onlyflow)

## MetaX C500

Set `MUXI_RENDER_DEVICE` as described in the [OnlyFlow guide](../../tianyi/platforms/MUXI_C500/onlyflow/README.md).
The evaluator downloads the same ten VACE clips, runs inference with seeds
42–51 and writes `outputs/onlyflow_vace_muxic500/scores.json`.

```sh
python3 -m evaluation.onlyflow_vace.evaluate_MUXIC500
```

Source RAFT uses the same convolution rounding as C500 inference. The scorer
uses native RAFT on the generated frames. The ten-clip mean was **0.327798**
on C500 across 372 comparable frame pairs and **0.323505** on A100.
