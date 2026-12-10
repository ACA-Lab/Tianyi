# LTX-2.3 Split Distilled

The publisher’s four split components supply the distilled transformer, video VAE, audio VAE and text projection. Gemma 3 encodes the text. The first-frame conditioning strength is 1.0, with eight Euler ancestral CFG++ steps and CFG 1. [Publisher weights](https://huggingface.co/vantagewithai/LTX-2.3-Split/tree/19b5cb852323093735bfe1081a037cdf0ccea71e) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_split_distilled/run.sh --image /workspace/tianyi/models/ltx23_split_distilled/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/ltx23_split_distilled/sample.mp4
```

Run `M002145-ltx23-split-vbench-i2v15-20261201` scored all 15 videos with 33 frames at 576 × 320 and 24 fps. The mean over 10 VBench dimensions was **0.775311**. [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_split_distilled
```
