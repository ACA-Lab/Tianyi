# QuantStack LTX-2 Dev Q8_0 on MetaX C500

This LTX-2 variant generates synchronized audio and video from a text prompt.
It uses the QuantStack Q8_0 transformer, with its 34 audio and video connector
tensors restored from the LTX-2 FP8 checkpoint. C500 and A100 use the same
mixed-FP4 Gemma encoder and generate 33 frames at 576 × 320 and 24 fps with
30 Euler ancestral CFG++ steps and CFG 4.
[Publisher weights](https://huggingface.co/QuantStack/LTX-2-GGUF/tree/5385da77a13d2bcff6bfb3a4c201a4378b6e59f1) ·
[Shared workflow and weight sources](../../../models/quantstack_ltx2_dev_q8/README.md)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The
launcher downloads the three checkpoints from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/quantstack_ltx2_dev_q8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2-q8.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15
prompts and seeds 42–56 as A100. The CPU evaluation scores the video stream
across 16 dimensions. C500 scored 0.66587 and A100 scored 0.67142.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model quantstack_ltx2_dev_q8
```
