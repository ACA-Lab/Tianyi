# Pyramid-Flow SD3 on MetaX C500

[Pyramid-Flow SD3](https://github.com/jy0205/Pyramid-Flow) generates a
121-frame video from a prompt at 640 × 384 and 24 fps. The 384p pipeline
loads the [BF16 model](https://huggingface.co/rain1011/pyramid-flow-sd3/tree/a47c8ee2cbeda5813be9bc2bf67bc52ee6698ab3)
from Hugging Face.

## Inference

The first noise draw uses A100 sine and cosine rounding. On an A100, export
the lookup table once for all prompts and seeds.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Copy `a100-trig.npz` to `outputs/` in the C500 checkout. Inference and
evaluation share this file across models. To use a table elsewhere, set
`TIANYI_ASSET_DIR` to its directory. The mounted table takes precedence.

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/pyramid_flow_sd3/run.sh \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/swimmer.mp4
```

The first frame uses 20 steps per stage and guidance 7. The continuation
uses 10 steps per stage, guidance 5 and FP32 masked attention.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md)
scores 15 clips on the CPU. The mean over 16 dimensions was **0.673022**
on C500 and **0.705534** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model pyramid_flow_sd3
```
