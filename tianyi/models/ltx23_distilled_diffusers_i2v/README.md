# LTX-2.3 Distilled I2V

The first frame is a full-strength image condition. The BF16 pipeline generates 121 frames at 768 × 512 and 24 fps with the eight distilled sigmas, guidance 1 and sequential CPU offload. The evaluation writes the video stream for VBench. [Checkpoint](https://huggingface.co/diffusers/LTX-2.3-Distilled-Diffusers/tree/432e0d3c2d1769aaa4d295f9243f7062bf6b47ee) · [Sampling settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_distilled_diffusers_i2v/run.sh --image /workspace/tianyi/models/ltx23_distilled_diffusers_i2v/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/ltx23_distilled_diffusers_i2v.mp4
```

The one-A100 evaluation scored 15 distinct image/video pairs. The mean of the ten VBench I2V dimensions was **0.8141098574252439**. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_distilled_diffusers_i2v
```
