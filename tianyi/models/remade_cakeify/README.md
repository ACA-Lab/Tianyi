# Remade Cakeify

Example input · [mug.png](mug.png)

```sh
tianyi/models/remade_cakeify/run.sh --image /workspace/tianyi/models/remade_cakeify/mug.png \
  --prompt "Make the object look like a decorated cake." --output /outputs/cakeify.mp4
```

The A100 workflow applies the checkpoint's FP32 per-layer scales before loading its FP8 weights as BF16. The graph generates 33 frames at 480 × 480 with 30 DPM++ steps, guidance 6 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Cakeify)

```sh
python3 -m evaluation.vbench_i2v.evaluate --model remade_cakeify
```

Archived run M001693 averaged **0.7786239998** across ten VBench I2V dimensions on the frozen 15 prompts. [Evaluation](../../../evaluation/vbench_i2v/)
