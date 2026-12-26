# Remade Crush on MetaX C500

Remade Crush uses a Wan2.1 I2V 14B LoRA to animate a reference image. The C500 entry reuses the A100 workflow with the same scaled FP8 base, center-cropped CLIP vision input, 30 Euler steps, simple schedule, guidance 6, shift 5 and LoRA strength 1. [Published adapter](https://huggingface.co/Remade-AI/Crush/tree/1fc27c908c3e631664b157454a0a185213c6688e) · [Base weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights on first use and writes a 33-frame H.264 video at 480 × 320 and 8 fps.

Example input · [bear.jpg](../../../models/remade_crush/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_crush/run.sh \
  --image /workspace/tianyi/models/remade_crush/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade-crush.mp4
```

The benchmark uses the original 15 image and prompt pairs without adding the author's `c5us4` trigger. The ten-dimension VBench-I2V means from the same CPU evaluator were 0.761700 for C500 and 0.760879 for A100. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_crush
```
