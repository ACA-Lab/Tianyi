# Vantage LTX-2 Dev Q4_K_M on MetaX C500

[Vantage LTX-2](https://huggingface.co/vantagewithai/LTX-2-GGUF)
generates a video with synchronized audio from a text prompt.
The [shared loader](../../../models/ltx_gguf_nodes/connectors/__init__.py)
fills the 34 missing audio and video connector tensors from the
[FP8 base checkpoint](https://huggingface.co/Lightricks/LTX-2).
The launcher downloads both checkpoints and the
[Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2).

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/vantage_ltx2_dev_q4/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/vantage.mp4
```

The [A100 workflow](../../../models/vantage_ltx2_dev_q4/workflow.json)
uses 30 Euler ancestral CFG++ steps with guidance 4. Each clip has
33 frames at 576 × 320 and 24 fps. C500 uses low VRAM mode with
synchronous weight transfers.

## Evaluation

The [VBench proxy](../../../../evaluation/vbench_t2v/README.md) scores
the video stream of 15 clips generated from text alone. The mean over
16 dimensions was **0.702567** on C500 and **0.738039** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vantage_ltx2_dev_q4
```
