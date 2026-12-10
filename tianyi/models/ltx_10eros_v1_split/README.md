# LTX 2.3 10Eros v1 FP8 Split

Generate 33 frames at 576 × 320 and 24 fps on one A100. The workflow uses the publisher’s FP8 denoiser and the 10Eros video and audio VAEs, with 30 Euler ancestral CFG++ steps and guidance 4. [Publisher’s weights](https://huggingface.co/vantagewithai/LTX2.3-10Eros-Split/tree/965b63224a8e2797a51db756a85ea1d48c8f2fa9) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx_10eros_v1_split/run.sh --image /workspace/tianyi/models/ltx_10eros_v1_split/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx_10eros_v1_split/sample.mp4
```

The frozen 15-image evaluation scored **0.748861090092603** across ten VBench I2V dimensions. All clips decoded and included an audio stream. The score covers the video. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_10eros_v1_split
```
