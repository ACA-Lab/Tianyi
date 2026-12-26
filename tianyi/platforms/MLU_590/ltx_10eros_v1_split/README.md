# LTX 2.3 10Eros v1 FP8 Split on MLU590

10Eros animates a reference image and generates a matching audio track.
The workflow renders 33 frames at 576 × 320 and 24 fps with 30 Euler
ancestral CFG++ steps and guidance 4. It uses the same denoiser, text
encoder and VAEs as A100, with E4M3 denoiser weights and BF16 compute.
[Publisher weights](https://huggingface.co/vantagewithai/LTX2.3-10Eros-Split/tree/965b63224a8e2797a51db756a85ea1d48c8f2fa9)

Example input · [bear.jpg](../../../models/ltx_10eros_v1_split/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx_10eros_v1_split/run.sh \
  --image /workspace/tianyi/models/ltx_10eros_v1_split/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sample.mp4
```

VBench I2V scores the video on the fixed 15 image and prompt pairs.
[VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_10eros_v1_split
```
