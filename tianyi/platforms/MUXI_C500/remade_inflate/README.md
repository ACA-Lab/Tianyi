# Remade Inflate on MetaX C500

Remade Inflate animates a reference image with a visual-effect LoRA on
the scaled FP8 Wan2.1 I2V 14B base. Both platforms apply the LoRA at
strength 1 and generate 33 frames at 480 × 320 and 8 fps with 30 Euler
steps, the simple schedule, guidance 6 and shift 5.
[Adapter weights](https://huggingface.co/Remade-AI/Inflate/tree/18bfff8b5b38af3ebb25d00c2a1b4fdee89eb4e4) ·
[Base weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/remade_inflate/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_inflate/run.sh \
  --image /workspace/tianyi/models/remade_inflate/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/inflate.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) measures ten
dimensions on the same 15 references, prompts and seeds. The paired CPU
scorer gave C500 0.78408 and A100 0.76323.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_inflate
```
