# SeedVR2 1.4B on MLU590

[SeedVR2 1.4B](https://huggingface.co/lvladikov/SeedVR2-1.4B/tree/a47293eab2562560ac4eaba531bd570bdaf29bca) enlarges still images by 4×. The [ComfyUI workflow](../../../models/seedvr2_1p4b/workflow.json) uses the six-block FP16 sharp checkpoint and one Euler step at guidance 1.

## Inference

A 128 × 128 input produces a 512 × 512 image at `outputs/upscaled.png`.

Example input · [input.png](../../../models/seedvr2_1p4b/input.png)

```bash
tianyi/platforms/MLU_590/seedvr2_1p4b/run.sh \
  --image /workspace/tianyi/models/seedvr2_1p4b/input.png --seed 42 \
  --output /outputs/upscaled.png
```

## Evaluation

The evaluator prepares ten [NASA ISS075 photographs](../../../../evaluation/nasa_iss075_sr/README.md). It downsamples each crop to 128 × 128 and compares the restored image with the 512 × 512 reference using RGB PSNR and SSIM.

```bash
python3 evaluation/nasa_iss075_sr/evaluate_MLU590.py --model seedvr2_1p4b
```

Mean PSNR was 24.9839 dB on MLU590 and 24.9786 dB on A100.
