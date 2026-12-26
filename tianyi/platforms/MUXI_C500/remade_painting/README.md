# Remade Painting on MetaX C500

Remade Painting animates the subject of a reference image as a historic painting. The C500 launcher shares the A100 Wan2.1 I2V 14B workflow with the scaled FP8 base, 30 Euler steps, the simple schedule, guidance 6, shift 5 and LoRA strength 1. [Published adapter](https://huggingface.co/Remade-AI/Painting/tree/816525eec7e1681da436378c04cfa1a44e6b24f7)

Use the shared C500 image, set `MUXI_RENDER_DEVICE` and place the reference image in your output directory. The launcher downloads the weights and writes 33 frames at 480 × 320 and 8 fps.

```sh
bash tianyi/platforms/MUXI_C500/remade_painting/run.sh \
  --image /outputs/reference.jpg --prompt 'p41nt1ng painting frame it, a woman transforms into an oil painting' \
  --seed 42 --output /outputs/remade_painting.mp4
```

Evaluation uses the 15 frozen VBench-I2V image and prompt pairs. CPU scoring gave C500 0.802765 and A100 0.803230 across ten dimensions. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_painting
```
