# LTX-2.3 Split Distilled on MLU590

LTX-2.3 Split Distilled generates video and audio from a reference image
and text. The runner downloads the publisher's transformer, text projection,
video and audio VAEs, and the Gemma encoder from pinned Hugging Face revisions.
It runs the same eight-step distilled workflow as A100.
[Publisher weights](https://huggingface.co/vantagewithai/LTX-2.3-Split/tree/19b5cb852323093735bfe1081a037cdf0ccea71e)

Example input · [bear.jpg](../../../models/ltx23_split_distilled/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx23_split_distilled/run.sh \
  --image /workspace/tianyi/models/ltx23_split_distilled/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/clip.mp4
```

VBench I2V scores 33-frame outputs on the same 15 image-and-prompt pairs as A100.
[VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_split_distilled
```
