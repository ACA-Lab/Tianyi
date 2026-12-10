# Wan 2.2 Bernini FP8

Place a conditioning image in `outputs/` and generate a 17-frame video. The A100 run exposed two 40 GB GPUs. The launcher defaults to devices 0 and 1.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_bernini_fp8/run.sh --image /workspace/tianyi/models/wan22_bernini_fp8/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bernini/bear.mp4
```

The 320 × 320 workflow uses the high-noise expert for the first 10 Euler steps and the low-noise expert for the last 10, with CFG 5 and shift 5. The encoder writes all 17 frames at 8 fps. Both published FP8 files contain extra bytes after the last tensor. The downloader caches the tensor file used by the archived run and checks its digest, omitting 76 trailing bytes from the high-noise expert and 75 from the low-noise expert. [Weights](https://huggingface.co/Abiray/Wan22_Bernini_FP8_Scaled/tree/ef77428bf5797b98f72224f30b511d455e148830) · [Workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_bernini_fp8
```

The 15 archived videos used 15 different conditioning images. All decoded successfully, and the mean across the ten VBench I2V dimensions was **0.781802**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)
