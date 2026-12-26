# Wan 2.2 Bernini FP8 on MetaX C500

Wan 2.2 Bernini animates a reference image with two scaled FP8 experts. The C500 launcher shares the A100 workflow. The high-noise and low-noise experts each run ten Euler steps with the simple schedule, guidance 5 and shift 5. [Published weights](https://huggingface.co/Abiray/Wan22_Bernini_FP8_Scaled/tree/ef77428bf5797b98f72224f30b511d455e148830)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights and writes 17 frames at 320 × 320 and 8 fps.

Example input · [bear.jpg](../../../models/wan22_bernini_fp8/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_bernini_fp8/run.sh \
  --image /workspace/tianyi/models/wan22_bernini_fp8/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bernini.mp4
```

The benchmark uses the 15 frozen VBench-I2V image and prompt pairs. CPU scoring of the C500 and A100 runs gave 0.781890 and 0.781761 across ten dimensions. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_bernini_fp8
```
