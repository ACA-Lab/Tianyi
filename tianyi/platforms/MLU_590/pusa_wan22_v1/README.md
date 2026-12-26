# Pusa Wan2.2 V1 on MLU590

Pusa animates a reference image using Wan2.2 T2V A14B and separate high-
and low-noise LoRAs. The preset conditions frame 0 with noise multiplier
0.2 and generates 49 frames at 256 × 256 and 24 fps. It uses 30 steps,
CFG 3, and switches denoisers at 0.875.
[Pusa weights](https://huggingface.co/RaphaelLiu/Pusa-Wan2.2-V1/tree/d66132768e8783a60a53fb05e64938c75e21b2a4) · [Wan2.2 base](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/tree/c8c270b13ee05bfa474194ac9fb07a5868a97cea)

Example input · [bear.jpg](../../../models/pusa_wan22_v1/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/pusa_wan22_v1/run.sh \
  --image /workspace/tianyi/models/pusa_wan22_v1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/pusa.mp4
```

VBench I2V downloads the same 15 reference-image and prompt pairs used
on A100 and reports the ten-dimension macro mean.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model pusa_wan22_v1
```
