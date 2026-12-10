# LTX 2.3 10Eros v1 GGUF

Generate 33 frames at 576 × 320 and 24 fps on one A100. The workflow uses the Q4_K_M GGUF denoiser and the separate LTX video and audio VAEs, with 30 Euler ancestral CFG++ steps and guidance 4. [Publisher’s weights](https://huggingface.co/vantagewithai/LTX2.3-10Eros-GGUF/tree/177b526189aedc6710cc5c270bd744ae16a655bd) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx_10eros_v1_gguf/run.sh --image /workspace/tianyi/models/ltx_10eros_v1_gguf/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx_10eros_v1_gguf/sample.mp4
```

The frozen 15-image evaluation scored **0.773117645513437** across ten VBench I2V dimensions. All clips decoded and included an audio stream. The score covers the video. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_10eros_v1_gguf
```
