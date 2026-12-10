# Wan2.2 Bernini FP8 on MLU590

Bernini uses two FP8 Wan2.2 experts to animate a reference image. The A100 workflow switches from the high-noise expert to the low-noise expert after ten of the 20 Euler steps. It uses CFG 5 and shift 5 and writes 17 frames at 320 × 320 and 8 fps. Both expert downloads contain bytes after the last tensor. The shared loader removes those bytes and checks the resulting SHA-256. [Bernini weights](https://huggingface.co/Abiray/Wan22_Bernini_FP8_Scaled/tree/ef77428bf5797b98f72224f30b511d455e148830)

Put the reference image in the host output directory, which the runner mounts at `/outputs`.

```sh
bash tianyi/platforms/MLU_590/wan22_bernini_fp8/run.sh --image /outputs/reference.jpg --prompt 'A paper boat floats downstream' --seed 42 --output /outputs/bernini.mp4
```

The shared VBench-I2V evaluator generates the 15 benchmark clips and reports the mean across ten dimensions. The archived means were 0.801310 on MLU590 and 0.781802 on A100. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_bernini_fp8
```
