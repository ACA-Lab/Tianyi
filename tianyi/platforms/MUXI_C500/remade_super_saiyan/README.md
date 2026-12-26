# Remade Super Saiyan on MetaX C500

Remade Super Saiyan animates a reference image with the Super Saiyan transformation effect. The C500 launcher shares the A100 Wan2.1 I2V 14B workflow with the scaled FP8 base, 30 Euler steps, the simple schedule, guidance 6, shift 5 and LoRA strength 1. [Published adapter](https://huggingface.co/Remade-AI/Super-Saiyan/tree/7d46ada8aaf5be1ec4a3b59910bfd67545ae8035)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights and writes 33 frames at 480 × 320 and 8 fps.

Example input · [bear.jpg](../../../models/remade_super_saiyan/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_super_saiyan/run.sh \
  --image /workspace/tianyi/models/remade_super_saiyan/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade_super_saiyan.mp4
```

Evaluation uses the 15 frozen VBench-I2V image and prompt pairs. CPU scoring gave C500 0.778359 and A100 0.777938 across ten dimensions. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_super_saiyan
```
