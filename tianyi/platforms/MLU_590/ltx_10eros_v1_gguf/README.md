# LTX 2.3 10Eros v1 GGUF on MLU590

10Eros animates a reference image and generates audio. This workflow
uses the publisher's Q4_K_M denoiser with BF16 compute and the
separate LTX video and audio VAEs. It renders 33 frames at 576 × 320
and 24 fps with 30 Euler ancestral CFG++ steps and guidance 4.
[Publisher weights](https://huggingface.co/vantagewithai/LTX2.3-10Eros-GGUF/tree/177b526189aedc6710cc5c270bd744ae16a655bd)

Example input · [bear.jpg](../../../models/ltx_10eros_v1_gguf/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx_10eros_v1_gguf/run.sh \
  --image /workspace/tianyi/models/ltx_10eros_v1_gguf/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sample.mp4
```

The evaluation scores 15 fixed image and prompt pairs across the ten
VBench I2V dimensions. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_10eros_v1_gguf
```
